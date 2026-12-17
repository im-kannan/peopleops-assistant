import asyncio
import os
import sqlite3
import textwrap
import threading
from contextlib import asynccontextmanager
from datetime import date, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

from fastapi import FastAPI
from langchain.agents import create_agent
from langgraph.checkpoint.sqlite import SqliteSaver
from loguru import logger

from app.config import settings
from app.database import get_connection
from app.embeddings import GeminiEmbeddingClient
from app.ingestion import ingest_corpus
from app.ingestion.holiday_calendars import create_holiday_extractor
from app.prompts import SYSTEM_PROMPT
from app.retrieval import ChromaRetriever
from app.services.leave_actions import ensure_pending_leave_actions_table
from app.services.retrieval_router import create_retrieval_router
from app.tools import (
    apply_leave,
    cancel_leave,
    get_leave_balance,
    get_team_leave,
    list_leave_requests,
)
from app.tools.schemas import CustomState


def print_server_details(app: FastAPI) -> None:
    display_host = "localhost" if settings.API_HOST == "0.0.0.0" else settings.API_HOST
    docs_url = f"http://{display_host}:{settings.API_PORT}{app.docs_url or '/docs'}"
    clean_description = textwrap.dedent(app.description or "").strip()

    logger.info("=" * 60)
    logger.info("⚡ Title: {} (v{})", app.title, app.version)
    logger.info("📝 Description:\n{}", clean_description)
    logger.info("🖥️  Host: {}", settings.API_HOST)
    logger.info("🚪 Port: {}", settings.API_PORT)
    logger.info("👷 Workers: {}", settings.API_WORKERS)
    logger.info("📚 Swagger Docs: {}", docs_url)
    logger.info("=" * 60)
    logger.info("✅ Server is ready!")


def ensure_chat_sessions_table(db_path: str) -> None:
    with get_connection(db_path) as conn:
        table_exists = (
            conn.execute(
                """
                SELECT 1
                FROM sqlite_master
                WHERE type = 'table' AND name = 'chat_sessions'
                """
            ).fetchone()
            is not None
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_sessions (
                session_id TEXT PRIMARY KEY,
                employee_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (employee_id) REFERENCES employees(employee_id)
            )
            """
        )

    if table_exists:
        logger.info("SQLite table 'chat_sessions' already exists.")
    else:
        logger.info("Created SQLite table 'chat_sessions'.")


def initialize_services() -> tuple[
    sqlite3.Connection,
    ChromaRetriever,
    Any,
    Any,
]:
    if settings.LLM_PROVIDER != "google":
        raise ValueError("This service is configured to use the Google Gemini provider.")
    try:
        configured_date = date.fromisoformat(settings.APP_TODAY)
    except ValueError as exc:
        raise ValueError("APP_TODAY must use YYYY-MM-DD format.") from exc
    if configured_date.isoformat() != settings.APP_TODAY:
        raise ValueError("APP_TODAY must use YYYY-MM-DD format.")

    for path in (
        Path(settings.DB_PATH).parent,
        Path(settings.CHECKPOINT_DB_PATH).parent,
        Path(settings.CHROMA_DIR),
    ):
        path.mkdir(parents=True, exist_ok=True)

    stage_started = perf_counter()
    ensure_chat_sessions_table(settings.DB_PATH)
    ensure_pending_leave_actions_table(settings.DB_PATH)
    logger.info(
        "Startup stage ensure_chat_and_leave_tables completed in {:.2f}s.",
        perf_counter() - stage_started,
    )

    stage_started = perf_counter()
    embedding_client = GeminiEmbeddingClient(
        api_key=settings.GEMINI_API_KEY,
        model=settings.GEMINI_EMBEDDING_MODEL,
    )
    logger.info(
        "Startup stage embedding_client_init completed in {:.2f}s.",
        perf_counter() - stage_started,
    )

    stage_started = perf_counter()
    checkpoint_conn = sqlite3.connect(
        settings.CHECKPOINT_DB_PATH,
        check_same_thread=False,
    )
    try:
        if settings.GEMINI_API_KEY:
            os.environ["GOOGLE_API_KEY"] = settings.GEMINI_API_KEY
        stage_started = perf_counter()
        holiday_extractor = create_holiday_extractor(
            settings.GEMINI_MODEL_FOR_AGENT
        )
        logger.info(
            "Startup stage holiday_extractor_init completed in {:.2f}s.",
            perf_counter() - stage_started,
        )
        checkpointer = SqliteSaver(checkpoint_conn)
        checkpointer.setup()

        logger.info(
            "Startup stage checkpoint_setup completed in {:.2f}s.",
            perf_counter() - stage_started,
        )

        stage_started = perf_counter()
        ingest_corpus(
            embedding_client,
            holiday_extractor=holiday_extractor,
        )
        logger.info(
            "Startup stage corpus_ingestion completed in {:.2f}s.",
            perf_counter() - stage_started,
        )

        stage_started = perf_counter()
        retriever = ChromaRetriever(
            persist_directory=settings.CHROMA_DIR,
            collection_name=settings.CHROMA_COLLECTION,
            embedding_client=embedding_client,
        )
        logger.info(
            "Startup stage retriever_init completed in {:.2f}s.",
            perf_counter() - stage_started,
        )

        stage_started = perf_counter()
        retrieval_router = create_retrieval_router(
            settings.GEMINI_MODEL_FOR_AGENT
        )
        logger.info(
            "Startup stage retrieval_router_init completed in {:.2f}s.",
            perf_counter() - stage_started,
        )

        stage_started = perf_counter()
        agent = create_agent(
            model=settings.GEMINI_MODEL_FOR_AGENT,
            tools=[
                get_leave_balance,
                list_leave_requests,
                get_team_leave,
                apply_leave,
                cancel_leave,
            ],
            system_prompt=SYSTEM_PROMPT,
            checkpointer=checkpointer,
            state_schema=CustomState,
        )
        logger.info(
            "Startup stage agent_init completed in {:.2f}s.",
            perf_counter() - stage_started,
        )
    except Exception:
        checkpoint_conn.close()
        raise

    return checkpoint_conn, retriever, agent, retrieval_router


async def start_services(app: FastAPI) -> None:
    startup_started_at = datetime.now().astimezone()
    startup_started = perf_counter()
    logger.info(
        "Service startup started at {}.",
        startup_started_at.isoformat(timespec="seconds"),
    )
    try:
        try:
            checkpoint_conn, retriever, agent, retrieval_router = await asyncio.to_thread(
                initialize_services
            )
        except Exception as exc:  # noqa: BLE001 - bootstrap failures keep readiness false.
            app.state.startup_failure = type(exc).__name__
            logger.exception("Service initialization failed; readiness remains false.")
            return

        app.state.checkpoint_conn = checkpoint_conn
        app.state.retriever = retriever
        app.state.agent = agent
        app.state.retrieval_router = retrieval_router
        app.state.agent_lock = threading.RLock()
        app.state.ready = True
        print_server_details(app)
    finally:
        startup_finished_at = datetime.now().astimezone()
        startup_duration_minutes = (perf_counter() - startup_started) / 60
        logger.info(
            "Service startup timing: started_at={} finished_at={} "
            "duration_minutes={:.2f}",
            startup_started_at.isoformat(timespec="seconds"),
            startup_finished_at.isoformat(timespec="seconds"),
            startup_duration_minutes,
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.ready = False
    app.state.startup_failure = None
    app.state.startup_task = asyncio.create_task(start_services(app))

    try:
        yield
    finally:
        await app.state.startup_task
        app.state.ready = False
        checkpoint_conn = getattr(app.state, "checkpoint_conn", None)
        if checkpoint_conn is not None:
            checkpoint_conn.close()
        logger.info("Server shutdown complete.")

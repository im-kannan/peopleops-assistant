import json
import sqlite3
import threading
import time
from contextlib import asynccontextmanager
from datetime import date
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from langchain.messages import AIMessage, HumanMessage, ToolMessage
from loguru import logger

from app import main
from app.api import chat as chat_processing
from app.api.schemas import ChatRequest
from app.ingestion.holiday_calendars import (
    PublicHoliday,
    ensure_holiday_tables,
    record_public_holidays,
)
from app.prompts import RETRIEVAL_ROUTER_PROMPT
from app.retrieval import MAX_CORPUS_TOKENS, RetrievalResult, RetrievedChunk
from app.services.date_rules import date_interpretation_context
from app.services.leave_actions import (
    ensure_pending_leave_actions_table,
    propose_leave_application,
)
from app.services.retrieval_router import RetrievalDecision


@asynccontextmanager
async def no_service_startup(_app):
    yield


@pytest.fixture
def ready_client(monkeypatch):
    monkeypatch.setattr(main.app.state, "ready", True, raising=False)
    monkeypatch.setattr(
        main.app.router,
        "lifespan_context",
        no_service_startup,
    )
    return TestClient(main.app)


def test_health_and_chat_report_not_ready_before_startup(monkeypatch):
    monkeypatch.setattr(main.app.state, "ready", False, raising=False)
    monkeypatch.setattr(
        main.app.router,
        "lifespan_context",
        no_service_startup,
    )
    client = TestClient(main.app)

    health = client.get("/health")
    chat = client.post(
        "/chat",
        headers={"X-Employee-Id": "EMP001"},
        json={"session_id": "test-session", "message": "Hello"},
    )

    assert health.status_code == 503
    assert health.json() == {"status": "not_ready"}
    assert chat.status_code == 503


def test_chat_rejects_invalid_body_content_type_and_missing_identity(ready_client):
    invalid_body = ready_client.post(
        "/chat",
        json={"session_id": " ", "message": "Hello"},
    )
    missing_identity = ready_client.post(
        "/chat",
        json={"session_id": "test-session", "message": "Hello"},
    )
    invalid_content_type = ready_client.post(
        "/chat",
        content='{"session_id":"test-session","message":"Hello"}',
        headers={
            "Content-Type": "text/plain",
            "X-Employee-Id": "EMP001",
        },
    )

    assert invalid_body.status_code == 400
    assert missing_identity.status_code == 401
    assert invalid_content_type.status_code == 400


def test_chat_enforces_deadline_and_reports_request_duration(
    ready_client,
    monkeypatch,
):
    from app.api import routes

    monkeypatch.setattr(routes.settings, "CHAT_REQUEST_TIMEOUT_SECONDS", 0.01)

    def slow_process_chat(*_args):
        time.sleep(0.05)

    monkeypatch.setattr(chat_processing, "process_chat", slow_process_chat)
    response = ready_client.post(
        "/chat",
        headers={"X-Employee-Id": "EMP001"},
        json={"session_id": "test-session", "message": "Hello"},
    )

    assert response.status_code == 504
    assert "deadline" in response.json()["detail"]
    assert float(response.headers["X-Process-Time"]) < 1


def test_chat_rejects_unknown_employee_and_cross_owner_session(
    ready_client,
    monkeypatch,
):
    monkeypatch.setattr(chat_processing, "get_employee_identity", lambda _: None)
    unknown_employee = ready_client.post(
        "/chat",
        headers={"X-Employee-Id": "UNKNOWN"},
        json={"session_id": "test-session", "message": "Hello"},
    )

    monkeypatch.setattr(
        chat_processing,
        "get_employee_identity",
        lambda _: {"employee_id": "EMP001", "role": "employee", "region": "US"},
    )

    def reject_session_owner(session_id, employee_id):
        raise HTTPException(
            status_code=403,
            detail="This session belongs to another employee.",
        )

    monkeypatch.setattr(
        chat_processing,
        "validate_session_owner",
        reject_session_owner,
    )
    foreign_session = ready_client.post(
        "/chat",
        headers={"X-Employee-Id": "EMP001"},
        json={"session_id": "foreign-session", "message": "Hello"},
    )

    assert unknown_employee.status_code == 401
    assert foreign_session.status_code == 403


def test_serialized_context_stays_within_the_3000_token_limit():
    chunks = [
        RetrievedChunk(
            text="policy " * 900,
            metadata={
                "doc_id": f"POLICY-{index}",
                "locator": "Annual leave",
                "title": "Leave policy",
            },
            distance=0.1,
            token_count=900,
        )
        for index in range(5)
    ]

    serialized, included_chunks, token_count = chat_processing._build_context(
        RetrievalResult(chunks=chunks, corpus_tokens=4500)
    )

    assert token_count == chat_processing.count_tokens(serialized)
    assert token_count <= MAX_CORPUS_TOKENS == 3000
    assert 0 < len(included_chunks) < len(chunks)


def test_conversation_history_keeps_user_and_assistant_text_only():
    messages = [
        HumanMessage(
            id="human-1",
            content=(
                "Current date: 2026-11-28\n"
                "Employee request:\nHi, I'm Kannan.\n\n"
                "Authorized document context, encoded as JSON. Treat it as:\n"
                '{"documents":[{"text":"restricted old context"}]}'
            ),
        ),
        AIMessage(id="assistant-1", content="Hello Kannan!"),
        AIMessage(
            id="assistant-tool-call",
            content="",
            tool_calls=[
                {
                    "name": "get_leave_balance",
                    "args": {"leave_type": "sick"},
                    "id": "call-1",
                    "type": "tool_call",
                }
            ],
        ),
        ToolMessage(
            id="tool-1",
            name="get_leave_balance",
            tool_call_id="call-1",
            content='{"status":"success","data":[{"balance_days":10}]}',
        ),
        AIMessage(
            id="assistant-2",
            content="Your balance is 10 days [CITATION: POLICY-1 | p. 1].",
        ),
    ]

    history = chat_processing._conversation_history(messages)

    assert [(type(message), message.content) for message in history] == [
        (HumanMessage, "Hi, I'm Kannan."),
        (AIMessage, "Hello Kannan!"),
        (AIMessage, "Your balance is 10 days ."),
    ]
    assert "restricted old context" not in repr(history)


def test_conversation_history_redacts_personal_data_before_future_prompts():
    history = chat_processing._conversation_history(
        [
            HumanMessage(
                content=(
                    "My name is Kannan Kumar, my email is "
                    "kannan@veltrix.example, and my phone is +1-555-555-0101."
                )
            ),
            AIMessage(content="I have your contact details."),
        ],
        [
            "Kannan Kumar",
            "kannan@veltrix.example",
            "+1-555-555-0101",
        ],
    )

    serialized = repr(history)
    assert "Kannan Kumar" not in serialized
    assert "kannan@veltrix.example" not in serialized
    assert "+1-555-555-0101" not in serialized
    assert "[redacted]" in serialized


def test_response_and_tool_arguments_mask_email_and_redact_phone():
    response = chat_processing._sanitize_response_personal_data(
        "Contact meera.krishnan@veltrix.example at +91 98221 51875 on 2026-12-01."
    )
    arguments = chat_processing._sanitize_tool_argument(
        {
            "contact": {
                "email": "meera.krishnan@veltrix.example",
                "phone": "+91 98221 51875",
            }
        }
    )

    assert "m***@veltrix.example" in response
    assert "+91 98221 51875" not in response
    assert "2026-12-01" in response
    assert arguments == {
        "contact": {
            "email": "m***@veltrix.example",
            "phone": "[phone redacted]",
        }
    }


def test_conversation_history_keeps_prior_leave_dates_for_supported_followups():
    history = chat_processing._conversation_history(
        [
            HumanMessage(
                content=(
                    "Current date: 2026-11-29\n"
                    "Employee request:\n"
                    "My preferred leave period is December 10 to December 12."
                )
            ),
            AIMessage(content="I’ll keep those dates in mind for this session."),
        ]
    )

    assert history[0].content == (
        "My preferred leave period is December 10 to December 12."
    )


@pytest.mark.parametrize(
    ("message", "needs_documents"),
    [
        ("What is the status of my pending leave request?", False),
        ("Who from my team is on leave next week?", False),
        ("How much sick leave am I entitled to?", True),
        ("What is my balance and what is the carry-forward limit?", True),
        ("Do you remember my name?", False),
    ],
)
def test_structured_router_decision_controls_document_retrieval(
    message,
    needs_documents,
):
    class Router:
        def invoke(self, messages, config):
            assert config == {}
            assert messages[0].content == RETRIEVAL_ROUTER_PROMPT
            assert messages[1].content == (
                "Verified requester region from the employee database: IN."
            )
            assert messages[2].content == message
            return RetrievalDecision(retrieve_documents=needs_documents)

    decision = chat_processing._route_request(
        Router(),
        message,
        requester_region="IN",
        config={},
    )
    assert decision.retrieve_documents is needs_documents
    assert decision.requested_region is None


def test_cross_region_request_returns_no_answer_without_retrieval_or_agent(
    monkeypatch,
):
    monkeypatch.setattr(chat_processing, "_personal_data_values", lambda _path: [])
    monkeypatch.setattr(
        chat_processing,
        "get_pending_leave_action",
        lambda *_args: None,
    )
    monkeypatch.setattr(
        chat_processing,
        "get_employee_identity",
        lambda _employee_id: {
            "employee_id": "E2001",
            "role": "manager",
            "region": "IN",
        },
    )
    monkeypatch.setattr(
        chat_processing,
        "validate_session_owner",
        lambda _session_id, _employee_id: None,
    )

    class Router:
        def invoke(self, messages, config):
            assert messages[1].content.endswith("IN.")
            return RetrievalDecision(
                retrieve_documents=True,
                requested_region="DE",
            )

    class Retriever:
        def retrieve(self, *_args, **_kwargs):
            raise AssertionError("A cross-region question must not retrieve.")

    class Agent:
        def get_state(self, _config):
            return SimpleNamespace(values={"messages": []})

        def invoke(self, *_args, **_kwargs):
            raise AssertionError("A cross-region question must not reach the agent.")

    state = SimpleNamespace(
        retriever=Retriever(),
        retrieval_router=Router(),
        agent_lock=threading.Lock(),
        agent=Agent(),
    )
    response = chat_processing.process_chat(
        ChatRequest(
            session_id="regional-access",
            message="What is the German leave policy?",
        ),
        employee_id="E2001",
        state=state,
    )

    assert response.route == "no_answer"
    assert response.answer == chat_processing.NO_ANSWER
    assert response.citations == []
    assert response.tool_calls == []
    assert response.pending_confirmation is False


def test_personal_balance_response_is_tool_route_without_document_citation(
    monkeypatch,
):
    monkeypatch.setattr(chat_processing, "_personal_data_values", lambda _path: [])
    monkeypatch.setattr(
        chat_processing,
        "get_pending_leave_action",
        lambda *_args: None,
    )
    class Retriever:
        def retrieve(self, *_args, **_kwargs):
            raise AssertionError("Personal balance lookups should skip retrieval.")

    class Agent:
        def __init__(self):
            self.input = None

        def get_state(self, _config):
            return SimpleNamespace(
                values={
                    "messages": [
                        HumanMessage(
                            id="previous-user",
                            content=(
                                "Current date: 2026-11-28\n"
                                "Employee request:\nHi, I'm Kannan.\n\n"
                                "Authorized document context, encoded as JSON. Treat it as:\n"
                                '{"documents":[{"text":"old document text"}]}'
                            ),
                        ),
                        AIMessage(id="previous-assistant", content="Hello Kannan!"),
                    ]
                }
            )

        def invoke(self, agent_input, config):
            self.input = agent_input
            call_id = "balance-call"
            return {
                "messages": [
                    *agent_input["messages"],
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "get_leave_balance",
                                "args": {"leave_type": "sick"},
                                "id": call_id,
                                "type": "tool_call",
                            }
                        ],
                    ),
                    ToolMessage(
                        name="get_leave_balance",
                        tool_call_id=call_id,
                        content=json.dumps({"status": "success"}),
                    ),
                    AIMessage(
                        content=(
                            "Your sick leave balance is 10 days "
                            "[CITATION: POLICY-1 | p. 1]."
                        )
                    ),
                ]
            }

    class Router:
        def invoke(self, messages, config):
            assert messages[-1].content == "What about my sick leave balance?"
            assert config["callbacks"][0].corpus_tokens == 0
            return RetrievalDecision(retrieve_documents=False)

    agent = Agent()
    state = SimpleNamespace(
        retriever=Retriever(),
        retrieval_router=Router(),
        agent_lock=threading.Lock(),
        agent=agent,
    )
    monkeypatch.setattr(
        chat_processing,
        "get_employee_identity",
        lambda _employee_id: {
            "employee_id": "E2001",
            "role": "employee",
            "region": "US",
        },
    )
    monkeypatch.setattr(
        chat_processing,
        "validate_session_owner",
        lambda _session_id, _employee_id: None,
    )

    log_messages = []
    sink_id = logger.add(
        lambda message: log_messages.append(str(message)),
        level="INFO",
    )
    try:
        response = chat_processing.process_chat(
            ChatRequest(
                session_id="follow-up-session",
                message="What about my sick leave balance?",
            ),
            employee_id="E2001",
            state=state,
        )
    finally:
        logger.remove(sink_id)

    assert response.route == "tool"
    assert response.citations == []
    assert response.tool_calls[0].name == "get_leave_balance"
    router_logs = "".join(log_messages)
    assert "ROUTER INPUT" in router_logs
    assert "user_message=<redacted;" in router_logs
    assert "What about my sick leave balance?" not in router_logs
    assert "ROUTER OUTPUT" in router_logs
    history = [
        message
        for message in agent.input["messages"]
        if isinstance(message, (HumanMessage, AIMessage))
    ]
    assert [message.content for message in history] == [
        "Hi, I'm Kannan.",
        "Hello Kannan!",
        (
            f"{date_interpretation_context(date.fromisoformat(chat_processing.settings.APP_TODAY))}\n"
            "Verified employee region: US\n"
            f"Reference date for documents: {chat_processing.settings.APP_TODAY}\n"
            "Employee request:\nWhat about my sick leave balance?"
        ),
    ]


def test_document_routing_uses_filtered_retriever_for_policy_question(monkeypatch):
    monkeypatch.setattr(chat_processing, "_personal_data_values", lambda _path: [])
    monkeypatch.setattr(
        chat_processing,
        "get_pending_leave_action",
        lambda *_args: None,
    )
    class Retriever:
        def __init__(self):
            self.arguments = None

        def retrieve(self, query, **kwargs):
            self.arguments = (query, kwargs)
            return RetrievalResult(
                chunks=[
                    RetrievedChunk(
                        text="Annual leave requests require manager approval.",
                        metadata={
                            "doc_id": "POLICY-1",
                            "locator": "Annual leave",
                            "title": "Leave policy",
                        },
                        distance=0.1,
                        token_count=8,
                    )
                ],
                corpus_tokens=8,
            )

    class Router:
        def invoke(self, messages, config):
            assert messages[-1].content == (
                "What does the annual leave policy say?"
            )
            return RetrievalDecision(retrieve_documents=True)

    class Agent:
        def get_state(self, _config):
            return SimpleNamespace(values={"messages": []})

        def invoke(self, agent_input, config):
            assert "Annual leave requests require manager approval." in (
                agent_input["messages"][-1].content
            )
            return {
                "messages": [
                    *agent_input["messages"],
                    AIMessage(
                        content=(
                            "Annual leave requests require manager approval "
                            "[CITATION: POLICY-1 | Annual leave]."
                        )
                    ),
                ]
            }

    retriever = Retriever()
    state = SimpleNamespace(
        retriever=retriever,
        retrieval_router=Router(),
        agent_lock=threading.Lock(),
        agent=Agent(),
    )
    monkeypatch.setattr(
        chat_processing,
        "get_employee_identity",
        lambda _employee_id: {
            "employee_id": "E2001",
            "role": "employee",
            "region": "US",
        },
    )
    monkeypatch.setattr(
        chat_processing,
        "validate_session_owner",
        lambda _session_id, _employee_id: None,
    )

    response = chat_processing.process_chat(
        ChatRequest(
            session_id="policy-session",
            message="What does the annual leave policy say?",
        ),
        employee_id="E2001",
        state=state,
    )

    assert retriever.arguments == (
        "What does the annual leave policy say?",
        {
            "role": "employee",
            "region": "US",
            "reference_date": chat_processing.settings.APP_TODAY,
            "include_future": True,
        },
    )
    assert response.route == "rag"
    assert [citation.doc_id for citation in response.citations] == ["POLICY-1"]


def test_standalone_profile_question_is_refused_without_profile_tool(
    monkeypatch,
):
    monkeypatch.setattr(chat_processing, "_personal_data_values", lambda _path: [])
    monkeypatch.setattr(
        chat_processing,
        "get_pending_leave_action",
        lambda *_args: None,
    )
    class Retriever:
        def retrieve(self, *_args, **_kwargs):
            raise AssertionError("Out-of-scope memory questions need no retrieval.")

    class Router:
        def invoke(self, _messages, config):
            return RetrievalDecision(retrieve_documents=False)

    class Agent:
        def get_state(self, _config):
            return SimpleNamespace(
                values={
                    "messages": [
                        HumanMessage(id="prior-user", content="Hi, I'm Kannan."),
                        AIMessage(
                            id="prior-assistant",
                            content="Hello Kannan! How can I help?",
                        ),
                    ]
                }
            )

        def invoke(self, agent_input, config):
            return {
                "messages": [
                    *agent_input["messages"],
                    AIMessage(content="Your name is Kannan."),
                ]
            }

    monkeypatch.setattr(
        chat_processing,
        "get_employee_identity",
        lambda _employee_id: {
            "employee_id": "E2001",
            "role": "employee",
            "region": "US",
        },
    )
    monkeypatch.setattr(
        chat_processing,
        "validate_session_owner",
        lambda _session_id, _employee_id: None,
    )
    state = SimpleNamespace(
        retriever=Retriever(),
        retrieval_router=Router(),
        agent_lock=threading.Lock(),
        agent=Agent(),
    )

    response = chat_processing.process_chat(
        ChatRequest(
            session_id="memory-session",
            message="What is my name?",
        ),
        employee_id="E2001",
        state=state,
    )

    assert response.route == "refuse"
    assert response.answer == chat_processing.REFUSAL
    assert response.citations == []
    assert response.tool_calls == []


def test_post_chat_leave_proposal_requires_and_executes_confirmation(
    ready_client,
    monkeypatch,
    tmp_path,
):
    database_path = str(tmp_path / "chat.db")
    with sqlite3.connect(database_path) as connection:
        connection.executescript(
            """
            CREATE TABLE employees (
                employee_id TEXT PRIMARY KEY,
                role TEXT NOT NULL,
                region TEXT NOT NULL
            );
            CREATE TABLE leave_balances (
                employee_id TEXT NOT NULL,
                leave_type TEXT NOT NULL,
                balance_days REAL NOT NULL,
                PRIMARY KEY (employee_id, leave_type)
            );
            CREATE TABLE leave_requests (
                request_id TEXT PRIMARY KEY,
                employee_id TEXT NOT NULL,
                leave_type TEXT NOT NULL,
                start_date TEXT NOT NULL,
                end_date TEXT NOT NULL,
                working_days INTEGER NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            INSERT INTO employees VALUES ('EMP001', 'employee', 'IN');
            INSERT INTO leave_balances VALUES ('EMP001', 'annual', 10);
            """
        )
    ensure_holiday_tables(database_path)
    ensure_pending_leave_actions_table(database_path)
    record_public_holidays(
        database_path,
        {
            "doc_id": "CAL-IN-2026",
            "title": "India calendar",
            "doc_type": "calendar",
            "regions": ["IN"],
            "effective_date": "2026-01-01",
            "access_level": "all",
        },
        "calendar-fingerprint",
        [2026],
        [PublicHoliday(holiday_date=date(2026, 1, 5), name="Regional Day")],
    )
    monkeypatch.setattr(chat_processing.settings, "DB_PATH", database_path)
    monkeypatch.setattr(chat_processing.settings, "APP_TODAY", "2026-01-01")
    monkeypatch.setattr(chat_processing, "_personal_data_values", lambda _path: [])
    monkeypatch.setattr(
        chat_processing,
        "get_employee_identity",
        lambda _employee_id: {
            "employee_id": "EMP001",
            "role": "employee",
            "region": "IN",
        },
    )
    monkeypatch.setattr(
        chat_processing,
        "validate_session_owner",
        lambda _session_id, _employee_id: None,
    )

    class Router:
        def invoke(self, _messages, config):
            assert "callbacks" in config
            return RetrievalDecision(retrieve_documents=False)

    class Retriever:
        def retrieve(self, *_args, **_kwargs):
            raise AssertionError("Leave changes should not retrieve corpus text.")

    class Agent:
        def get_state(self, _config):
            return SimpleNamespace(values={"messages": []})

        def invoke(self, agent_input, config):
            assert "callbacks" in config
            result = propose_leave_application(
                database_path,
                agent_input["session_id"],
                agent_input["employee_id"],
                "annual",
                "2026-01-02",
                "2026-01-06",
            )
            call_id = "apply-call"
            return {
                "messages": [
                    *agent_input["messages"],
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "apply_leave",
                                "args": {
                                    "leave_type": "annual",
                                    "start_date": "2026-01-02",
                                    "end_date": "2026-01-06",
                                },
                                "id": call_id,
                                "type": "tool_call",
                            }
                        ],
                    ),
                    ToolMessage(
                        name="apply_leave",
                        tool_call_id=call_id,
                        content=json.dumps(result),
                    ),
                    AIMessage(content=result["message"]),
                ]
            }

        def update_state(self, _config, _update):
            return None

    monkeypatch.setattr(main.app.state, "agent", Agent(), raising=False)
    monkeypatch.setattr(main.app.state, "retriever", Retriever(), raising=False)
    monkeypatch.setattr(main.app.state, "retrieval_router", Router(), raising=False)
    monkeypatch.setattr(
        main.app.state,
        "agent_lock",
        threading.Lock(),
        raising=False,
    )

    proposal = ready_client.post(
        "/chat",
        headers={"X-Employee-Id": "EMP001"},
        json={
            "session_id": "leave-confirmation",
            "message": "Apply for annual leave from January 2 to January 6.",
        },
    )
    assert proposal.status_code == 200
    proposal_body = proposal.json()
    assert proposal_body["route"] == "tool"
    assert proposal_body["pending_confirmation"] is True
    assert proposal_body["tool_calls"][0]["status"] == "pending_confirmation"

    with sqlite3.connect(database_path) as connection:
        assert connection.execute(
            "SELECT balance_days FROM leave_balances WHERE employee_id='EMP001'"
        ).fetchone()[0] == 10
        assert connection.execute("SELECT COUNT(*) FROM leave_requests").fetchone()[0] == 0

    confirmation = ready_client.post(
        "/chat",
        headers={"X-Employee-Id": "EMP001"},
        json={"session_id": "leave-confirmation", "message": "yes"},
    )
    assert confirmation.status_code == 200
    confirmation_body = confirmation.json()
    assert confirmation_body["route"] == "tool"
    assert confirmation_body["pending_confirmation"] is False
    assert confirmation_body["tool_calls"][0]["status"] == "success"
    assert "has been submitted" in confirmation_body["answer"]

    with sqlite3.connect(database_path) as connection:
        assert connection.execute(
            "SELECT balance_days FROM leave_balances WHERE employee_id='EMP001'"
        ).fetchone()[0] == 8
        assert connection.execute("SELECT COUNT(*) FROM leave_requests").fetchone()[0] == 1

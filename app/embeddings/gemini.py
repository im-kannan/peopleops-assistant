import logging
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

import tiktoken
from google import genai

from app.config.settings import MAX_CORPUS_TOKENS, TIKTOKEN_ENCODING

TOKEN_ENCODING = TIKTOKEN_ENCODING
EMBEDDING_WORKERS = 4
EMBEDDING_REQUEST_INTERVAL_SECONDS = 0.8
logger = logging.getLogger(__name__)


class GeminiEmbeddingClient:
    def __init__(self, api_key: str | None, model: str) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY must be set to create embeddings.")
        self._client = genai.Client(api_key=api_key)
        self.model = model
        self._encoding = tiktoken.get_encoding(TOKEN_ENCODING)
        self._request_lock = threading.Lock()
        self._last_request_started: float | None = None

    def _wait_for_request_slot(self) -> None:
        with self._request_lock:
            now = time.monotonic()
            if self._last_request_started is not None:
                wait_seconds = (
                    self._last_request_started
                    + EMBEDDING_REQUEST_INTERVAL_SECONDS
                    - now
                )
                if wait_seconds > 0:
                    time.sleep(wait_seconds)
            self._last_request_started = time.monotonic()

    def _embed_one(self, text: str, *, is_corpus: bool) -> list[float]:
        corpus_tokens = (
            len(self._encoding.encode(text, disallowed_special=()))
            if is_corpus
            else 0
        )
        if corpus_tokens > MAX_CORPUS_TOKENS:
            raise ValueError(
                f"Embedding input contains {corpus_tokens} corpus tokens; "
                f"the maximum is {MAX_CORPUS_TOKENS}."
            )
        logger.info("Gemini embedding call has %d corpus tokens.", corpus_tokens)
        self._wait_for_request_slot()
        response = self._client.models.embed_content(
            model=self.model,
            contents=text,
        )
        if not response.embeddings or not response.embeddings[0].values:
            raise RuntimeError("Gemini returned an empty text embedding.")
        return list(response.embeddings[0].values)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        with ThreadPoolExecutor(max_workers=EMBEDDING_WORKERS) as executor:
            return list(
                executor.map(
                    lambda text: self._embed_one(text, is_corpus=True),
                    texts,
                )
            )

    def embed_query(self, query: str) -> list[float]:
        return self._embed_one(
            f"task: question answering | query: {query}",
            is_corpus=False,
        )

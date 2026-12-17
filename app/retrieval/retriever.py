import logging
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import chromadb
import tiktoken

from app.config.settings import MAX_CORPUS_TOKENS, TIKTOKEN_ENCODING
from app.embeddings import GeminiEmbeddingClient

logger = logging.getLogger(__name__)

HIGH_AUTHORITY_DOCUMENT_TYPES = {
    "policy",
    "addendum",
    "memo",
    "handbook",
    "calendar",
}


@dataclass(frozen=True)
class RetrievedChunk:
    text: str
    metadata: dict[str, Any]
    distance: float
    token_count: int


@dataclass(frozen=True)
class RetrievalResult:
    chunks: list[RetrievedChunk]
    corpus_tokens: int


def _regions_from_metadata(metadata: dict[str, Any]) -> list[str]:
    regions = metadata.get("regions")
    if isinstance(regions, list):
        return [str(region).upper() for region in regions]
    return [
        key.removeprefix("region_").upper()
        for key, value in metadata.items()
        if key.startswith("region_") and value is True
    ]


def document_precedence_key(
    metadata: dict[str, Any],
    region: str,
) -> tuple[int, int, int]:
    regions = _regions_from_metadata(metadata)
    return (
        int(metadata.get("doc_type") in HIGH_AUTHORITY_DOCUMENT_TYPES),
        int(region.upper() in regions),
        int(metadata.get("effective_ordinal", 0)),
    )


def access_filter(
    role: str,
    region: str,
    reference_date: str,
    *,
    future: bool = False,
) -> dict[str, Any]:
    """Build the Chroma filter before any retrieved text is returned to an LLM."""
    role_access = {
        "employee": ["all"],
        "manager": ["all", "managers"],
        "hr": ["all", "managers", "hr"],
    }
    if role not in role_access:
        raise ValueError(f"Unsupported requester role: {role}")
    try:
        parsed_date = date.fromisoformat(reference_date)
    except ValueError as exc:
        raise ValueError("reference_date must use YYYY-MM-DD format.") from exc
    if parsed_date.isoformat() != reference_date:
        raise ValueError("reference_date must use YYYY-MM-DD format.")
    effective_ordinal = parsed_date.toordinal()

    effective_filter = (
        {"effective_ordinal": {"$gt": effective_ordinal}}
        if future
        else {"effective_ordinal": {"$lte": effective_ordinal}}
    )
    return {
        "$and": [
            effective_filter,
            {"access_level": {"$in": role_access[role]}},
            {
                "$or": [
                    {f"region_{region.casefold()}": True},
                    {"region_global": True},
                ]
            },
        ]
    }


class ChromaRetriever:
    """Read-only query access to the persisted Chroma collection."""

    def __init__(
        self,
        persist_directory: str | Path,
        collection_name: str,
        embedding_client: GeminiEmbeddingClient,
    ) -> None:
        self._client = chromadb.PersistentClient(path=str(persist_directory))
        self.collection_name = collection_name
        self.embedding_client = embedding_client
        self._encoding = tiktoken.get_encoding(TIKTOKEN_ENCODING)

    def retrieve(
        self,
        query: str,
        *,
        role: str,
        region: str,
        reference_date: str,
        top_k: int = 20,
        token_budget: int = MAX_CORPUS_TOKENS,
        include_future: bool = False,
    ) -> RetrievalResult:
        if not 0 < token_budget <= MAX_CORPUS_TOKENS:
            raise ValueError(f"token_budget must be between 1 and {MAX_CORPUS_TOKENS}.")
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        collection = self._client.get_collection(self.collection_name)
        query_embedding = self.embedding_client.embed_query(query)
        filters = [access_filter(role, region, reference_date)]
        if include_future:
            filters.append(
                access_filter(role, region, reference_date, future=True)
            )

        candidates: list[RetrievedChunk] = []
        seen_chunks: set[tuple[str, str, str]] = set()
        for where in filters:
            result = collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=where,
                include=["documents", "metadatas", "distances"],
            )
            for text, metadata, distance in zip(
                result["documents"][0],
                result["metadatas"][0],
                result["distances"][0],
            ):
                dedupe_key = (
                    str(metadata.get("doc_id", "")),
                    str(metadata.get("locator", "")),
                    text,
                )
                if dedupe_key in seen_chunks:
                    continue
                seen_chunks.add(dedupe_key)
                corpus_text = " ".join(
                    value
                    for value in (metadata.get("title"), metadata.get("locator"), text)
                    if value
                )
                chunk_tokens = len(
                    self._encoding.encode(corpus_text, disallowed_special=())
                )
                candidates.append(
                    RetrievedChunk(
                        text=text,
                        metadata=metadata,
                        distance=float(distance),
                        token_count=chunk_tokens,
                    )
                )

        reference_ordinal = date.fromisoformat(reference_date).toordinal()

        def retrieval_order(chunk: RetrievedChunk) -> tuple[int, int, int, int, float]:
            authority, regional_scope, effective_ordinal = document_precedence_key(
                chunk.metadata,
                region,
            )
            future = int(
                int(chunk.metadata.get("effective_ordinal", 0)) > reference_ordinal
            )
            return (
                future,
                -authority,
                -regional_scope,
                -effective_ordinal,
                chunk.distance,
            )

        candidates.sort(key=retrieval_order)

        selected: list[RetrievedChunk] = []
        token_total = 0
        for chunk in candidates:
            if token_total + chunk.token_count > token_budget:
                continue
            selected.append(chunk)
            token_total += chunk.token_count

        logger.info("Retrieved context with %d corpus tokens.", token_total)
        return RetrievalResult(chunks=selected, corpus_tokens=token_total)

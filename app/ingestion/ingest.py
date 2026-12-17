import hashlib
import json
import logging
from typing import Any

from tqdm import tqdm

from app.config.settings import (
    CHROMA_COLLECTION,
    CHROMA_DIR,
    CORPUS_DIR,
    DB_PATH,
    GEMINI_API_KEY,
    GEMINI_EMBEDDING_MODEL,
    MANIFEST_PATH,
)
from app.embeddings import GeminiEmbeddingClient
from app.ingestion.holiday_calendars import (
    delete_holiday_source,
    ensure_holiday_tables,
    extract_public_holidays,
    get_holiday_fingerprints,
    holiday_fingerprint,
    record_public_holidays,
    remove_holiday_sources_not_in,
)
from app.ingestion.indexer import ChromaIndexer
from app.ingestion.state import (
    ensure_ingestion_state_table,
    get_indexed_documents,
    record_indexed_document,
    remove_stale_indexed_documents,
)
from app.loader.document_loader import (
    PIPELINE_VERSION,
    load_document_chunks,
    load_source_documents,
)
from app.loader.models import SourceDocument

logger = logging.getLogger(__name__)

CHUNKING_CONFIG = {
    "max_characters": 1400,
    "new_after_n_chars": 1000,
    "combine_text_under_n_chars": 200,
}


def _source_fingerprint(source: SourceDocument, embedding_model: str) -> str:
    fingerprint_data = {
        "content_sha256": source.content_sha256,
        "metadata": source.metadata,
        "embedding_model": embedding_model,
        "pipeline_version": PIPELINE_VERSION,
        "chunking": CHUNKING_CONFIG,
    }
    canonical = json.dumps(
        fingerprint_data,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def ingest_corpus(
    embedding_client: GeminiEmbeddingClient,
    *,
    db_path: str = DB_PATH,
    holiday_extractor: Any | None = None,
) -> None:
    sources = load_source_documents(CORPUS_DIR, MANIFEST_PATH)
    ensure_ingestion_state_table(db_path)
    ensure_holiday_tables(db_path)
    indexed_documents = get_indexed_documents(db_path)
    holiday_fingerprints = get_holiday_fingerprints(db_path)
    indexer = ChromaIndexer(
        persist_directory=CHROMA_DIR,
        collection_name=CHROMA_COLLECTION,
        embedding_client=embedding_client,
    )
    active_doc_ids = {source.metadata["doc_id"] for source in sources}
    active_calendar_ids = {
        source.metadata["doc_id"]
        for source in sources
        if source.metadata["doc_type"] == "calendar"
    }
    changed_count = 0
    skipped_count = 0
    extracted_calendar_count = 0

    for source in tqdm(sources, desc="Checking documents", unit="doc"):
        doc_id = source.metadata["doc_id"]
        fingerprint = _source_fingerprint(source, embedding_client.model)
        previous = indexed_documents.get(doc_id)
        stored_chunk_ids = indexer.document_chunk_ids(doc_id)
        needs_index_update = not (
            previous
            and previous["fingerprint"] == fingerprint
            and len(stored_chunk_ids) == previous["chunk_count"]
        )
        is_calendar = source.metadata["doc_type"] == "calendar"
        calendar_fingerprint = (
            holiday_fingerprint(source.content_sha256, source.metadata)
            if is_calendar
            else None
        )
        needs_calendar_extraction = (
            is_calendar
            and holiday_fingerprints.get(doc_id) != calendar_fingerprint
        )

        if not is_calendar and doc_id in holiday_fingerprints:
            delete_holiday_source(db_path, doc_id)
        if not needs_index_update and not needs_calendar_extraction:
            skipped_count += 1
            continue
        if is_calendar and needs_calendar_extraction and holiday_extractor is None:
            raise RuntimeError(
                f"Calendar document {doc_id} needs extraction, but no "
                "holiday extractor was configured."
            )

        chunks = load_document_chunks(source, **CHUNKING_CONFIG)
        if needs_index_update:
            indexer.replace_document(chunks)
            record_indexed_document(
                db_path,
                source,
                fingerprint=fingerprint,
                embedding_model=embedding_client.model,
                chunk_count=len(chunks),
            )
            changed_count += 1
        if needs_calendar_extraction:
            if calendar_fingerprint is None:
                raise RuntimeError(f"Missing fingerprint for calendar {doc_id}.")
            calendar_years, holidays = extract_public_holidays(
                chunks,
                source.metadata,
                holiday_extractor,
            )
            record_public_holidays(
                db_path,
                source.metadata,
                calendar_fingerprint,
                calendar_years,
                holidays,
            )
            extracted_calendar_count += 1

    removed_chunk_count = indexer.remove_documents_not_in(active_doc_ids)
    remove_stale_indexed_documents(db_path, active_doc_ids)
    remove_holiday_sources_not_in(db_path, active_calendar_ids)
    logger.info(
        "Corpus sync complete: %s indexed/updated, %s unchanged, "
        "%s calendar documents extracted, %s stale Chroma chunks removed.",
        changed_count,
        skipped_count,
        extracted_calendar_count,
        removed_chunk_count,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    ingest_corpus(
        GeminiEmbeddingClient(
            api_key=GEMINI_API_KEY,
            model=GEMINI_EMBEDDING_MODEL,
        )
    )

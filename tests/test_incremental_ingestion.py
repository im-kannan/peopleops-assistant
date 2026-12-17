import json
from datetime import date
from typing import ClassVar

import app.ingestion.ingest as ingestion
from app.database import get_connection
from app.ingestion.holiday_calendars import (
    PublicHoliday,
    PublicHolidayExtraction,
)
from app.ingestion.state import get_indexed_documents
from app.loader.models import DocumentChunk


def _entry(doc_id: str, file_name: str) -> dict:
    return {
        "doc_id": doc_id,
        "title": f"Policy {doc_id}",
        "file": file_name,
        "doc_type": "policy",
        "regions": ["US"],
        "effective_date": "2026-01-01",
        "access_level": "all",
    }


def test_ingestion_skips_unchanged_updates_changed_and_removes_deleted(
    monkeypatch,
    tmp_path,
):
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "one.md").write_text("First version", encoding="utf-8")
    (corpus_dir / "two.md").write_text("Second document", encoding="utf-8")
    manifest_path = tmp_path / "manifest.json"
    database_path = str(tmp_path / "service.db")
    entries = [_entry("DOC-1", "one.md"), _entry("DOC-2", "two.md")]
    manifest_path.write_text(json.dumps(entries), encoding="utf-8")

    class FakeEmbeddingClient:
        model = "test-embedding-model"

    class FakeIndexer:
        documents: ClassVar[dict[str, list[DocumentChunk]]] = {}
        replacement_count: ClassVar[int] = 0

        def __init__(self, **_kwargs):
            pass

        def document_chunk_ids(self, doc_id):
            return [chunk.chunk_id for chunk in self.documents.get(doc_id, [])]

        def replace_document(self, chunks):
            doc_id = chunks[0].metadata["doc_id"]
            self.documents[doc_id] = list(chunks)
            type(self).replacement_count += 1

        def remove_documents_not_in(self, active_doc_ids):
            stale_ids = set(self.documents).difference(active_doc_ids)
            for doc_id in stale_ids:
                del self.documents[doc_id]
            return len(stale_ids)

    def fake_load_document_chunks(source, **_kwargs):
        return [
            DocumentChunk(
                chunk_id=f"{source.metadata['doc_id']}:0",
                text=source.path.read_text(encoding="utf-8"),
                metadata={
                    "doc_id": source.metadata["doc_id"],
                    "title": source.metadata["title"],
                },
            )
        ]

    monkeypatch.setattr(ingestion, "CORPUS_DIR", str(corpus_dir))
    monkeypatch.setattr(ingestion, "MANIFEST_PATH", str(manifest_path))
    monkeypatch.setattr(ingestion, "CHROMA_DIR", str(tmp_path / "chroma"))
    monkeypatch.setattr(ingestion, "CHROMA_COLLECTION", "incremental-test")
    monkeypatch.setattr(ingestion, "ChromaIndexer", FakeIndexer)
    monkeypatch.setattr(ingestion, "load_document_chunks", fake_load_document_chunks)
    FakeIndexer.documents = {}
    FakeIndexer.replacement_count = 0

    ingestion.ingest_corpus(FakeEmbeddingClient(), db_path=database_path)
    assert FakeIndexer.replacement_count == 2
    assert set(get_indexed_documents(database_path)) == {"DOC-1", "DOC-2"}

    ingestion.ingest_corpus(FakeEmbeddingClient(), db_path=database_path)
    assert FakeIndexer.replacement_count == 2

    (corpus_dir / "one.md").write_text("Updated first version", encoding="utf-8")
    manifest_path.write_text(
        json.dumps([_entry("DOC-1", "one.md")]),
        encoding="utf-8",
    )
    ingestion.ingest_corpus(FakeEmbeddingClient(), db_path=database_path)

    assert FakeIndexer.replacement_count == 3
    assert set(FakeIndexer.documents) == {"DOC-1"}
    assert set(get_indexed_documents(database_path)) == {"DOC-1"}
    assert FakeIndexer.documents["DOC-1"][0].text == "Updated first version"


def test_calendar_extraction_is_incremental_and_updates_changed_sources(
    monkeypatch,
    tmp_path,
):
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    source_path = corpus_dir / "calendar.md"
    source_path.write_text("Calendar initial", encoding="utf-8")
    manifest_path = tmp_path / "manifest.json"
    database_path = str(tmp_path / "calendar.db")
    entry = _entry("CAL-1", "calendar.md")
    entry["doc_type"] = "calendar"
    manifest_path.write_text(json.dumps([entry]), encoding="utf-8")

    class FakeEmbeddingClient:
        model = "test-embedding-model"

    class FakeIndexer:
        replacements: ClassVar[int] = 0

        def __init__(self, **_kwargs):
            pass

        def document_chunk_ids(self, _doc_id):
            return ["CAL-1:0"] if self.replacements else []

        def replace_document(self, _chunks):
            type(self).replacements += 1

        def remove_documents_not_in(self, _active_doc_ids):
            return 0

    def fake_load_document_chunks(source, **_kwargs):
        return [
            DocumentChunk(
                chunk_id="CAL-1:0",
                text=source.path.read_text(encoding="utf-8"),
                metadata={"doc_id": "CAL-1", "title": "Calendar"},
            )
        ]

    class FakeExtractor:
        calls = 0

        def invoke(self, messages):
            self.calls += 1
            holiday_day = 5 if "initial" in messages[1].content else 6
            return PublicHolidayExtraction(
                calendar_years=[2026],
                holidays=[
                    PublicHoliday(
                        holiday_date=date(2026, 1, holiday_day),
                        name="Test Holiday",
                    )
                ],
            )

    extractor = FakeExtractor()
    monkeypatch.setattr(ingestion, "CORPUS_DIR", str(corpus_dir))
    monkeypatch.setattr(ingestion, "MANIFEST_PATH", str(manifest_path))
    monkeypatch.setattr(ingestion, "CHROMA_DIR", str(tmp_path / "chroma"))
    monkeypatch.setattr(ingestion, "CHROMA_COLLECTION", "holiday-incremental-test")
    monkeypatch.setattr(ingestion, "ChromaIndexer", FakeIndexer)
    monkeypatch.setattr(ingestion, "load_document_chunks", fake_load_document_chunks)
    FakeIndexer.replacements = 0

    ingestion.ingest_corpus(
        FakeEmbeddingClient(),
        db_path=database_path,
        holiday_extractor=extractor,
    )
    ingestion.ingest_corpus(
        FakeEmbeddingClient(),
        db_path=database_path,
        holiday_extractor=extractor,
    )
    assert FakeIndexer.replacements == 1
    assert extractor.calls == 1

    source_path.write_text("Calendar modified", encoding="utf-8")
    ingestion.ingest_corpus(
        FakeEmbeddingClient(),
        db_path=database_path,
        holiday_extractor=extractor,
    )
    assert FakeIndexer.replacements == 2
    assert extractor.calls == 2

    with get_connection(database_path) as connection:
        rows = connection.execute(
            "SELECT holiday_date FROM public_holidays"
        ).fetchall()
    assert [row["holiday_date"] for row in rows] == ["2026-01-06"]

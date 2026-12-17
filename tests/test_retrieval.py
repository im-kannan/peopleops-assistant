from datetime import date
from types import SimpleNamespace

import pytest

from app.ingestion.indexer import ChromaIndexer
from app.retrieval.retriever import (
    ChromaRetriever,
    access_filter,
    document_precedence_key,
)


def test_access_filter_limits_role_region_and_effective_date():
    actual = access_filter("manager", "IN", "2026-09-15")

    assert actual == {
        "$and": [
            {"effective_ordinal": {"$lte": date(2026, 9, 15).toordinal()}},
            {"access_level": {"$in": ["all", "managers"]}},
            {
                "$or": [
                    {"region_in": True},
                    {"region_global": True},
                ]
            },
        ]
    }


def test_future_access_filter_keeps_role_and_region_restrictions():
    actual = access_filter("manager", "IN", "2026-09-15", future=True)

    assert actual["$and"][0] == {
        "effective_ordinal": {"$gt": date(2026, 9, 15).toordinal()}
    }
    assert actual["$and"][1] == {
        "access_level": {"$in": ["all", "managers"]}
    }
    assert actual["$and"][2]["$or"] == [
        {"region_in": True},
        {"region_global": True},
    ]


def test_document_precedence_key_applies_authority_scope_then_recency():
    policy_global = {
        "doc_type": "policy",
        "region_global": True,
        "effective_ordinal": date(2026, 4, 1).toordinal(),
    }
    faq_regional = {
        "doc_type": "faq",
        "region_in": True,
        "effective_ordinal": date(2026, 5, 1).toordinal(),
    }
    addendum_regional = {
        "doc_type": "addendum",
        "region_in": True,
        "effective_ordinal": date(2025, 1, 1).toordinal(),
    }
    later_policy_global = {
        "doc_type": "policy",
        "region_global": True,
        "effective_ordinal": date(2026, 6, 1).toordinal(),
    }

    assert document_precedence_key(policy_global, "IN") > document_precedence_key(
        faq_regional,
        "IN",
    )
    assert document_precedence_key(addendum_regional, "IN") > document_precedence_key(
        policy_global,
        "IN",
    )
    assert document_precedence_key(
        later_policy_global,
        "IN",
    ) > document_precedence_key(policy_global, "IN")


def test_retrieve_applies_access_filter_and_obeys_corpus_token_budget(
    monkeypatch, tmp_path
):
    class FakeCollection:
        def query(self, **kwargs):
            self.where = kwargs["where"]
            return {
                "documents": [["one two", "three four five"]],
                "metadatas": [[{"doc_id": "public"}, {"doc_id": "private"}]],
                "distances": [[0.1, 0.2]],
            }

    class FakeClient:
        def __init__(self):
            self.collection = FakeCollection()

        def get_collection(self, name):
            return self.collection

    class FakeEmbeddings:
        def embed_query(self, query):
            return [0.1, 0.2]

    client = FakeClient()
    monkeypatch.setattr(
        "app.retrieval.retriever.chromadb.PersistentClient",
        lambda path: client,
    )
    retriever = ChromaRetriever(tmp_path, "test", FakeEmbeddings())

    result = retriever.retrieve(
        "leave policy",
        role="employee",
        region="US",
        reference_date="2026-09-15",
        token_budget=2,
    )

    assert len(result.chunks) == 1
    assert result.chunks[0].metadata["doc_id"] == "public"
    assert result.corpus_tokens == 2
    assert client.collection.where == access_filter("employee", "US", "2026-09-15")


def test_retrieve_includes_authorized_future_chunks_after_effective_chunks(
    monkeypatch,
    tmp_path,
):
    class FakeCollection:
        def __init__(self):
            self.filters = []

        def query(self, **kwargs):
            where = kwargs["where"]
            self.filters.append(where)
            future = "$gt" in where["$and"][0]["effective_ordinal"]
            doc_id = "future" if future else "current"
            effective_date = "2027-01-01" if future else "2026-01-01"
            return {
                "documents": [[f"Text for {doc_id}."]],
                "metadatas": [[
                    {
                        "doc_id": doc_id,
                        "title": doc_id,
                        "locator": "Section",
                        "doc_type": "policy",
                        "region_in": True,
                        "effective_date": effective_date,
                        "effective_ordinal": date.fromisoformat(
                            effective_date
                        ).toordinal(),
                    }
                ]],
                "distances": [[0.1]],
            }

    class FakeClient:
        def __init__(self):
            self.collection = FakeCollection()

        def get_collection(self, _name):
            return self.collection

    class FakeEmbeddings:
        def embed_query(self, _query):
            return [0.1]

    client = FakeClient()
    monkeypatch.setattr(
        "app.retrieval.retriever.chromadb.PersistentClient",
        lambda path: client,
    )
    retriever = ChromaRetriever(tmp_path, "future-test", FakeEmbeddings())

    result = retriever.retrieve(
        "leave policy",
        role="employee",
        region="IN",
        reference_date="2026-09-15",
        include_future=True,
    )

    assert [chunk.metadata["doc_id"] for chunk in result.chunks] == [
        "current",
        "future",
    ]
    assert len(client.collection.filters) == 2
    assert client.collection.filters[0] == access_filter(
        "employee",
        "IN",
        "2026-09-15",
    )
    assert client.collection.filters[1] == access_filter(
        "employee",
        "IN",
        "2026-09-15",
        future=True,
    )


def test_access_filter_rejects_unknown_role_and_invalid_date():
    try:
        access_filter("contractor", "IN", "2026-09-15")
    except ValueError as error:
        assert "role" in str(error)
    else:
        raise AssertionError("Unknown roles must not receive document access.")

    try:
        access_filter("employee", "IN", "not-a-date")
    except ValueError as error:
        assert "YYYY-MM-DD" in str(error)
    else:
        raise AssertionError("Invalid reference dates must be rejected.")


def test_chroma_filters_restricted_documents_before_retrieval(tmp_path):
    class FakeEmbeddings:
        def embed_documents(self, texts):
            return [[0.1, 0.2] for _ in texts]

        def embed_query(self, query):
            return [0.1, 0.2]

    def chunk(doc_id, access_level, region, effective_date):
        metadata = {
            "doc_id": doc_id,
            "title": doc_id,
            "locator": "Section",
            "effective_ordinal": date.fromisoformat(effective_date).toordinal(),
            "access_level": access_level,
            f"region_{region.casefold()}": True,
        }
        return SimpleNamespace(
            chunk_id=doc_id,
            text=f"Text for {doc_id}",
            metadata=metadata,
        )

    embeddings = FakeEmbeddings()
    indexer = ChromaIndexer(tmp_path, "authorization-test", embeddings)
    indexer.ingest(
        [
            chunk("public-in", "all", "IN", "2026-01-01"),
            chunk("manager-in", "managers", "IN", "2026-01-01"),
            chunk("hr-in", "hr", "IN", "2026-01-01"),
            chunk("future-in", "all", "IN", "2027-01-01"),
            chunk("public-us", "all", "US", "2026-01-01"),
        ]
    )
    retriever = ChromaRetriever(tmp_path, "authorization-test", embeddings)

    employee_results = retriever.retrieve(
        "leave policy",
        role="employee",
        region="IN",
        reference_date="2026-09-15",
    )
    hr_results = retriever.retrieve(
        "leave policy",
        role="hr",
        region="IN",
        reference_date="2026-09-15",
    )
    manager_results = retriever.retrieve(
        "leave policy",
        role="manager",
        region="IN",
        reference_date="2026-09-15",
    )

    assert {item.metadata["doc_id"] for item in employee_results.chunks} == {
        "public-in"
    }
    assert {item.metadata["doc_id"] for item in manager_results.chunks} == {
        "public-in",
        "manager-in",
    }
    assert {item.metadata["doc_id"] for item in hr_results.chunks} == {
        "public-in",
        "manager-in",
        "hr-in",
    }


def test_ingest_preserves_existing_index_when_embedding_fails(tmp_path):
    class FakeEmbeddings:
        fail = False

        def embed_documents(self, texts):
            if self.fail:
                raise RuntimeError("Embedding request failed.")
            return [[0.1, 0.2] for _ in texts]

        def embed_query(self, query):
            return [0.1, 0.2]

    def chunk(doc_id):
        return SimpleNamespace(
            chunk_id=doc_id,
            text=f"Text for {doc_id}",
            metadata={
                "doc_id": doc_id,
                "title": doc_id,
                "locator": "Section",
                "effective_ordinal": date(2026, 1, 1).toordinal(),
                "access_level": "all",
                "region_in": True,
            },
        )

    embeddings = FakeEmbeddings()
    indexer = ChromaIndexer(tmp_path, "replacement-test", embeddings)
    indexer.ingest([chunk("old-index")])
    embeddings.fail = True

    with pytest.raises(RuntimeError, match="Embedding request failed"):
        indexer.ingest([chunk("new-index")])

    embeddings.fail = False
    retriever = ChromaRetriever(tmp_path, "replacement-test", embeddings)
    result = retriever.retrieve(
        "leave policy",
        role="employee",
        region="IN",
        reference_date="2026-09-15",
    )
    assert [item.metadata["doc_id"] for item in result.chunks] == ["old-index"]


def test_ingest_replaces_documents_when_the_corpus_changes(tmp_path):
    class FakeEmbeddings:
        def embed_documents(self, texts):
            return [[0.1, 0.2] for _ in texts]

        def embed_query(self, query):
            return [0.1, 0.2]

    def chunk(text):
        return SimpleNamespace(
            chunk_id="policy:0",
            text=text,
            metadata={
                "doc_id": "policy",
                "title": "Leave policy",
                "locator": "Annual leave",
                "effective_ordinal": date(2026, 1, 1).toordinal(),
                "access_level": "all",
                "region_in": True,
            },
        )

    embeddings = FakeEmbeddings()
    indexer = ChromaIndexer(tmp_path, "modified-corpus-test", embeddings)
    indexer.ingest([chunk("The annual leave balance is 18 days.")])
    indexer.ingest([chunk("The annual leave balance is 21 days.")])

    retriever = ChromaRetriever(tmp_path, "modified-corpus-test", embeddings)
    result = retriever.retrieve(
        "annual leave balance",
        role="employee",
        region="IN",
        reference_date="2026-09-15",
    )

    assert [item.text for item in result.chunks] == [
        "The annual leave balance is 21 days."
    ]

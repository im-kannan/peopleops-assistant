import logging
from collections.abc import Sequence
from pathlib import Path

import chromadb
from tqdm import tqdm

from app.embeddings import GeminiEmbeddingClient
from app.loader.models import DocumentChunk

logger = logging.getLogger(__name__)


class ChromaIndexer:
    def __init__(
        self,
        persist_directory: str | Path,
        collection_name: str,
        embedding_client: GeminiEmbeddingClient,
    ) -> None:
        self._client = chromadb.PersistentClient(path=str(persist_directory))
        self.collection_name = collection_name
        self.embedding_client = embedding_client

    def _collection(self):
        return self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def document_chunk_ids(self, doc_id: str) -> list[str]:
        return self._collection().get(
            where={"doc_id": doc_id},
            include=[],
        )["ids"]

    def replace_document(self, chunks: Sequence[DocumentChunk]) -> None:
        """Upsert one document's chunks, then remove its obsolete chunk IDs."""
        if not chunks:
            raise ValueError("Cannot index a document with no text chunks.")

        doc_ids = {str(chunk.metadata["doc_id"]) for chunk in chunks}
        if len(doc_ids) != 1:
            raise ValueError("replace_document accepts chunks from one document.")

        batch_size = 16
        embeddings: list[list[float]] = []
        with tqdm(total=len(chunks), desc="Embedding chunks", unit="chunk") as progress:
            for start in range(0, len(chunks), batch_size):
                batch = chunks[start : start + batch_size]
                embeddings.extend(
                    self.embedding_client.embed_documents(
                        [
                            f"title: {chunk.metadata['title']} | text: {chunk.text}"
                            for chunk in batch
                        ]
                    )
                )
                progress.update(len(batch))

        collection = self._collection()
        doc_id = next(iter(doc_ids))
        existing_ids = collection.get(
            where={"doc_id": doc_id},
            include=[],
        )["ids"]
        chunk_ids = [chunk.chunk_id for chunk in chunks]
        collection.upsert(
            ids=chunk_ids,
            documents=[chunk.text for chunk in chunks],
            metadatas=[chunk.metadata for chunk in chunks],
            embeddings=embeddings,
        )
        obsolete_ids = set(existing_ids).difference(chunk_ids)
        if obsolete_ids:
            collection.delete(ids=list(obsolete_ids))
        logger.info(
            "Indexed document %s with %s chunks.",
            doc_id,
            len(chunks),
        )

    def remove_documents_not_in(self, active_doc_ids: set[str]) -> int:
        """Delete indexed chunks whose document IDs are no longer in the manifest."""
        collection = self._collection()
        stale_ids: list[str] = []
        offset = 0
        page_size = 1000
        while True:
            page = collection.get(
                limit=page_size,
                offset=offset,
                include=["metadatas"],
            )
            ids = page["ids"]
            metadatas = page["metadatas"] or []
            stale_ids.extend(
                chunk_id
                for chunk_id, metadata in zip(ids, metadatas)
                if not metadata or metadata.get("doc_id") not in active_doc_ids
            )
            if len(ids) < page_size:
                break
            offset += len(ids)

        if stale_ids:
            collection.delete(ids=stale_ids)
        return len(stale_ids)

    def ingest(self, chunks: Sequence[DocumentChunk]) -> None:
        """Replace the collection after all document embeddings are available."""
        if not chunks:
            raise ValueError("Cannot ingest an empty chunk collection.")

        batch_size = 16
        embeddings: list[list[float]] = []
        with tqdm(total=len(chunks), desc="Embedding chunks", unit="chunk") as progress:
            for start in range(0, len(chunks), batch_size):
                batch = chunks[start : start + batch_size]
                embeddings.extend(
                    self.embedding_client.embed_documents(
                        [
                            f"title: {chunk.metadata['title']} | text: {chunk.text}"
                            for chunk in batch
                        ]
                    )
                )
                progress.update(len(batch))

        collection = self._collection()
        existing_ids = collection.get(include=[])["ids"]
        if existing_ids:
            collection.delete(ids=existing_ids)

        with tqdm(
            total=len(chunks), desc="Writing Chroma index", unit="chunk"
        ) as progress:
            for start in range(0, len(chunks), batch_size):
                batch = chunks[start : start + batch_size]
                collection.add(
                    ids=[chunk.chunk_id for chunk in batch],
                    documents=[chunk.text for chunk in batch],
                    metadatas=[chunk.metadata for chunk in batch],
                    embeddings=embeddings[start : start + len(batch)],
                )
                progress.update(len(batch))
        logger.info(
            "Indexed %d chunks in Chroma collection %s.",
            len(chunks),
            self.collection_name,
        )

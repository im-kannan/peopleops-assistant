import hashlib
import json
from datetime import date
from pathlib import Path
from time import perf_counter
from typing import Any

from loguru import logger
from tqdm import tqdm

from app.loader.chunking import chunk_document
from app.loader.models import DocumentChunk, SourceDocument
from app.loader.parsers import parse_file

PIPELINE_VERSION = "1"  # Bump when parsing or chunking behavior changes.


def _metadata_for_document(entry: dict[str, Any]) -> dict[str, Any]:
    regions = entry.get("regions")
    if not isinstance(regions, list) or not regions:
        raise ValueError(f"Manifest entry {entry.get('doc_id')} has no regions.")

    try:
        effective_ordinal = date.fromisoformat(entry["effective_date"]).toordinal()
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f"Manifest entry {entry.get('doc_id')} has an invalid effective_date."
        ) from exc

    access_level = entry.get("access_level")
    if access_level not in {"all", "managers", "hr"}:
        raise ValueError(
            f"Manifest entry {entry.get('doc_id')} has invalid access_level."
        )

    return {
        "doc_id": str(entry["doc_id"]),
        "title": str(entry["title"]),
        "file": str(entry["file"]),
        "doc_type": str(entry["doc_type"]),
        "regions": [str(region).upper() for region in regions],
        "effective_date": entry["effective_date"],
        "effective_ordinal": effective_ordinal,
        "access_level": access_level,
    }


def load_source_documents(
    corpus_dir: str | Path,
    manifest_path: str | Path,
) -> list[SourceDocument]:
    """Validate manifest entries and fingerprint their source files."""
    corpus_root = Path(corpus_dir).resolve()
    with Path(manifest_path).open(encoding="utf-8") as file:
        manifest = json.load(file)
    if not isinstance(manifest, list):
        raise TypeError("The manifest must contain a JSON array.")

    sources: list[SourceDocument] = []
    seen_doc_ids: set[str] = set()
    seen_files: set[str] = set()

    for entry in manifest:
        if not isinstance(entry, dict):
            raise TypeError("Every manifest entry must be a JSON object.")

        metadata = _metadata_for_document(entry)
        relative_file = Path(metadata["file"])
        source_path = (corpus_root / relative_file).resolve()
        if not source_path.is_relative_to(corpus_root):
            raise ValueError(
                f"Manifest file path escapes the corpus directory: {relative_file}"
            )
        if not source_path.is_file():
            raise FileNotFoundError(
                f"Corpus document listed in manifest was not found: {relative_file}"
            )

        normalized_file = str(relative_file).replace("\\", "/").casefold()
        if metadata["doc_id"] in seen_doc_ids:
            raise ValueError(f"Duplicate doc_id in manifest: {metadata['doc_id']}")
        if normalized_file in seen_files:
            raise ValueError(f"Duplicate file in manifest: {relative_file}")
        seen_doc_ids.add(metadata["doc_id"])
        seen_files.add(normalized_file)

        digest = hashlib.sha256()
        with source_path.open("rb") as source_file:
            for block in iter(lambda: source_file.read(1024 * 1024), b""):
                digest.update(block)
        sources.append(
            SourceDocument(
                path=source_path,
                metadata=metadata,
                content_sha256=digest.hexdigest(),
            )
        )

    if not sources:
        raise ValueError("The manifest does not contain any documents.")
    return sources


def load_document_chunks(
    source: SourceDocument,
    *,
    max_characters: int = 1400,
    new_after_n_chars: int = 1000,
    combine_text_under_n_chars: int = 200,
) -> list[DocumentChunk]:
    """Parse and chunk one validated source document."""
    document_started = perf_counter()
    chunks = chunk_document(
        parse_file(source.path),
        source.metadata,
        max_characters=max_characters,
        new_after_n_chars=new_after_n_chars,
        combine_text_under_n_chars=combine_text_under_n_chars,
    )
    logger.info(
        "Processed corpus document {} (doc_id={}) into {} chunks in {:.2f}s.",
        source.metadata["file"],
        source.metadata["doc_id"],
        len(chunks),
        perf_counter() - document_started,
    )
    return chunks


def load_chunks(
    corpus_dir: str | Path,
    manifest_path: str | Path,
    *,
    max_characters: int = 1400,
    new_after_n_chars: int = 1000,
    combine_text_under_n_chars: int = 200,
) -> list[DocumentChunk]:
    """Load supported corpus files and split them at document headings."""
    chunks: list[DocumentChunk] = []
    sources = load_source_documents(corpus_dir, manifest_path)
    for source in tqdm(sources, desc="Loading documents", unit="doc"):
        chunks.extend(
            load_document_chunks(
                source,
                max_characters=max_characters,
                new_after_n_chars=new_after_n_chars,
                combine_text_under_n_chars=combine_text_under_n_chars,
            )
        )

    if not chunks:
        raise ValueError("No text chunks were produced from the manifest documents.")
    return chunks

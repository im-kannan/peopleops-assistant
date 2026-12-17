from typing import Any

from unstructured.chunking.title import chunk_by_title

from app.loader.models import DocumentChunk


def locator_for(chunk: Any) -> str:
    elements = getattr(chunk.metadata, "orig_elements", None) or [chunk]
    heading = None
    page_number = None

    for element in elements:
        metadata = getattr(element, "metadata", None)
        if metadata is not None and page_number is None:
            page_number = getattr(metadata, "page_number", None)
        if getattr(element, "category", None) == "Title":
            text = getattr(element, "text", "").strip()
            if text:
                heading = text

    if heading:
        return heading
    if page_number:
        return f"p. {page_number}"
    return "Document"


def chunk_document(
    elements: list[Any],
    metadata: dict[str, Any],
    *,
    max_characters: int,
    new_after_n_chars: int,
    combine_text_under_n_chars: int,
) -> list[DocumentChunk]:
    title_chunks = chunk_by_title(
        elements,
        max_characters=max_characters,
        new_after_n_chars=new_after_n_chars,
        combine_text_under_n_chars=combine_text_under_n_chars,
        include_orig_elements=True,
    )

    chunks = []
    base_metadata = {
        key: value for key, value in metadata.items() if key != "regions"
    }
    for index, chunk in enumerate(title_chunks):
        text = chunk.text.strip()
        if not text:
            continue
        chunk_metadata = {
            **base_metadata,
            "locator": locator_for(chunk),
        }
        for region in metadata["regions"]:
            chunk_metadata[f"region_{region.casefold()}"] = True
        chunks.append(
            DocumentChunk(
                chunk_id=f"{metadata['doc_id']}:{index}",
                text=text,
                metadata=chunk_metadata,
            )
        )
    return chunks

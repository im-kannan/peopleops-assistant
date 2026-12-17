# System Design

## Overview

The service separates startup ingestion, retrieval, chat orchestration, and
leave tools so that authorization and data mutation are enforced close to the
resource they protect.

```mermaid
flowchart TB
    Request["POST /chat"] --> API["app/api/routes.py"]
    API --> Chat["app/api/chat.py"]
    Chat --> Session["SQLite session and identity checks"]
    Chat --> Router["Structured retrieval router"]
    Router -->|Need corpus| Retriever["ChromaRetriever"]
    Retriever --> Chroma[("Persistent Chroma")]
    Chat --> Agent["LangChain agent / LangGraph"]
    Retriever --> Agent
    Agent --> Tools["Leave tools"]
    Tools --> LeaveDB[("SQLite")]
    Agent --> Response["Validated response"]

    Startup["Lifespan startup"] --> Ingest["app/ingestion/ingest.py"]
    Ingest --> Loader["Manifest + parsers + chunking"]
    Loader --> Indexer["ChromaIndexer"]
    Indexer --> Chroma
    Ingest --> Holidays["Holiday extractor"]
    Holidays --> LeaveDB
```

## Ingestion and indexing

`app/loader/document_loader.py` validates the manifest, hashes source files,
and rejects paths outside the corpus directory. `app/loader/parsers.py`
extracts text PDFs with PyMuPDF and partitions DOCX, HTML, and Markdown with
Unstructured. Scanned PDF pages are rendered and transcribed by Gemini OCR.
Tables remain in the extracted text; layout reconstruction is intentionally
not treated as a hard guarantee.

`app/loader/chunking.py` splits around titles and headings, with a target of
1,000 characters and a maximum of 1,400 characters. Each chunk retains a
document ID and a heading or page locator for citations. Chunk IDs are
deterministic.

`app/ingestion/ingest.py` creates a source fingerprint from file SHA-256,
manifest metadata, embedding model, pipeline version, and chunking settings.
SQLite's `ingestion_documents` table records the fingerprint and chunk count.
Unchanged documents are skipped; changed documents are embedded and replaced;
removed documents are deleted from Chroma and the ledger.

`app/ingestion/indexer.py` embeds chunks in batches and upserts them to
Chroma. It removes obsolete chunk IDs only after replacement chunks are
available. The vector collection uses cosine similarity.

## Holiday extraction

Calendar documents are parsed through the same chunking pipeline. When their
source or metadata fingerprint changes,
`app/ingestion/holiday_calendars.py` sends the text to a Gemini structured
extractor. The extractor returns coverage years and explicit public-holiday
dates. Its input is capped at 3,000 `cl100k_base` tokens.

The extraction result is stored in `holiday_calendar_sources` and
`public_holidays`. Holiday records are used by leave tools, not injected into
chat context. Calendar source metadata is retained so leave-action validation
can apply role, region, effective-date, and coverage-year rules.

## Retrieval and precedence

`app/services/retrieval_router.py` uses a Gemini structured-output model to
decide whether the request needs corpus context. It receives the verified
employee region but no corpus text. Tool-only requests, such as current
balances or team leave, skip retrieval.

`app/retrieval/retriever.py` applies Chroma filters before returning text.
The filter combines:

1. effective date (`<=` reference date, or future-only for upcoming context);
2. role-compatible `access_level`; and
3. the requester region or `GLOBAL`.

The retriever separately queries current and future documents, then orders
results by future applicability, authority, regional scope, effective date,
and vector distance. Authority is `policy`, `addendum`, `memo`, `handbook`,
and `calendar` above `faq` and `wiki`. Regional scope precedes recency.

The chat layer serializes selected chunks to JSON and enforces the 3,000-token
corpus budget. It validates citation markers against the included chunks,
which prevents citations to excluded documents.

## Orchestration and tools

`app/api/routes.py` owns HTTP behavior. `app/api/chat.py` validates identity and
session ownership, obtains the reference date, retrieves context, builds the
trusted agent input, and validates the final response.

`app/services/startup.py` initializes the embedding client, Gemini router,
LangGraph checkpointer, retriever, and agent. The agent is created with
`create_agent`, uses `CustomState` for trusted `employee_id` and `session_id`,
and persists state through `SqliteSaver`.

The five leave tools are implemented in `app/tools/leave_management.py`.
`app/tools/helper.py` resolves self-references to the trusted runtime employee
ID and enforces role/relationship access. `app/services/leave_actions.py`
calculates working days, validates balances and overlaps, and performs
confirmed writes under `BEGIN IMMEDIATE`.

Write proposals are stored in `pending_leave_actions`. A clear confirmation
in the same employee-owned session executes the proposal. Execution rechecks
all current state, then updates the request and balance atomically. A changed
or unrelated message discards the proposal.

## Access control and personal data

Document access is enforced in Chroma before an LLM sees text. Leave access
is enforced inside tools using database-backed roles and manager relationships.
The API also rejects session reuse by another employee and refuses bulk-data
requests.

Logs contain employee IDs, timings, tool names, statuses, and token counts,
not raw message or response contents. Prior conversation turns are sanitized
of employee names, emails, and phone numbers before reuse. Answer text and
tool arguments mask emails and redact phone numbers. The response guard also
rejects unauthorized employee-data results.

## Failure modes and scaling

Startup failures leave readiness false and are logged. Ingestion failures
prevent a new index state from being recorded, so a later startup can retry.
The chat route returns `504` after 30 seconds, but Python cannot terminate a
provider call already running in a worker thread.

Semantic rule conflict detection remains model-dependent. The precedence
ordering is deterministic, but the model must recognize that two documents
describe the same rule.

At 10,000 documents, full-source hashing, sequential parsing, embedding
throughput, Chroma recall, and in-memory large-file parsing become the first
bottlenecks. The next design steps are bounded streaming parsing, provider-aware
retry and parallel rate-limited embedding, corpus/query benchmarks, and
partitioned or managed vector storage. Authorization filters must remain
before text reaches the LLM.

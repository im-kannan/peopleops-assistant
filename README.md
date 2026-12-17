# PeopleOps Assistant

PeopleOps Assistant is an HTTP service for HR policy questions and
employee leave management. It retrieves authorized policy text from a local
vector index, uses a Gemini-powered agent for answers, and reads or proposes
leave changes through SQLite-backed tools.

## Highlights

- Answers policy and holiday questions with document citations.
- Applies role, region, and effective-date filters before retrieval.
- Uses the same precedence rules for current and upcoming documents.
- Supports balance, request-list, team-leave, apply-leave, and cancel-leave
  workflows.
- Requires explicit confirmation before a leave write.
- Keeps session ownership, document access, leave permissions, and personal-data
  handling at the application boundary.
- Incrementally syncs changed, added, and removed corpus documents.
- Stores extracted public holidays separately from the vector index.

## Architecture

```mermaid
flowchart LR
    Client["HTTP client"] --> API["FastAPI<br/>/health and /chat"]
    API --> Chat["Chat orchestration"]
    Chat --> Identity["SQLite identity<br/>and session ownership"]
    Chat --> Router["Gemini structured<br/>retrieval router"]

    Router -->|Corpus needed| Retrieve["Authorized Chroma retrieval"]
    Retrieve --> Filter["Role + region + date filters"]
    Filter --> Chroma[("Persistent Chroma")]
    Chroma --> Embed["Gemini embeddings"]
    Embed --> Retrieve

    Chat --> Agent["LangChain agent<br/>on LangGraph"]
    Retrieve --> Agent
    Agent --> Tools["Leave tools"]
    Tools --> DB[("SQLite leave data")]
    DB --> Agent
    Agent --> Response["Validated answer,<br/>citations, and tool calls"]

    Startup["Application startup"] --> Ingest["Automatic ingestion"]
    Ingest --> Parse["PyMuPDF / Unstructured"]
    Parse --> Chunk["Heading-aware chunks"]
    Chunk --> Index["Chroma indexer"]
    Index --> Chroma
    Ingest --> Calendar["Structured holiday extraction"]
    Calendar --> DB
```

The startup lifecycle performs ingestion before the service becomes ready.
The LangGraph checkpointer persists conversation state in SQLite. The agent
uses trusted runtime state for the authenticated employee ID and session ID;
tool permissions are checked in tool code, not only in the prompt.

## Tech stack

| Area | Technology |
| --- | --- |
| API | Python 3.10+, FastAPI, Pydantic |
| Agentic orchestration | LangChain agent API, LangGraph, LangGraph SQLite checkpointer |
| LLM and structured output | Google Gemini via LangChain |
| Embeddings | Gemini embedding model |
| Vector store | Persistent Chroma |
| Operational data | SQLite |
| Parsing | PyMuPDF for PDFs, Unstructured for DOCX/HTML/Markdown |
| Token accounting | `tiktoken` with `cl100k_base` |
| Runtime and packaging | Uvicorn, Docker, Docker Compose |
| Logging | Loguru |

The current configuration supports the Google Gemini provider. `LLM_PROVIDER`
is validated as `google`.

## Repository layout

```text
app/
  api/             HTTP routes, request schemas, chat orchestration
  config/          environment-backed settings
  database/        SQLite connection helper
  embeddings/      Gemini embedding client
  ingestion/       incremental ingestion, indexing, holiday extraction
  loader/          manifest validation, parsers, chunking
  prompts/         agent and retrieval-router prompts
  retrieval/       Chroma retrieval and authorization filters
  services/        startup, date rules, leave-action transactions
  tools/           leave read/write tools and permission helpers
data/              runtime corpus, database, Chroma, and checkpoints
tests/             focused unit and integration tests
```

## Data layout

The service expects this runtime data:

```text
data/
  corpus/
  manifest.json
  veltrix.db
```

`manifest.json` is an array of document entries:

```json
{
  "doc_id": "POL-LEAVE-GLOBAL-V2",
  "file": "leave_policy_global_v2.pdf",
  "title": "Global Leave Policy",
  "doc_type": "policy",
  "regions": ["GLOBAL"],
  "effective_date": "2026-04-01",
  "access_level": "all"
}
```

Supported `doc_type` values are `policy`, `addendum`, `memo`, `handbook`,
`calendar`, `faq`, and `wiki`. Supported access levels are `all`, `managers`,
and `hr`. The `regions` array may contain `GLOBAL` or one or more region codes.

The source database must contain the existing `employees`, `leave_balances`,
and `leave_requests` tables. The application adds tables for chat session
ownership, pending leave confirmations, ingestion state, and holiday-calendar
data. Existing tables and columns are not modified.

## Configuration

Copy `.env.example` to `.env` and set a Gemini API key:

```powershell
Copy-Item .env.example .env
```

Use either `GEMINI_API_KEY` or `GOOGLE_API_KEY`.

| Variable | Purpose |
| --- | --- |
| `LLM_PROVIDER` | Provider selector; current value must be `google` |
| `GEMINI_API_KEY` / `GOOGLE_API_KEY` | Gemini API credential |
| `GEMINI_MODEL` | Gemini model used for scanned-page OCR |
| `GEMINI_MODEL_FOR_AGENT` | LangChain model identifier used by the router and agent |
| `GEMINI_EMBEDDING_MODEL` | Gemini embedding model |
| `CORPUS_DIR` | Corpus directory |
| `MANIFEST_PATH` | Manifest JSON path |
| `DB_PATH` | Operational SQLite database |
| `CHECKPOINT_DB_PATH` | LangGraph checkpoint database |
| `CHROMA_DIR` | Persistent Chroma directory |
| `CHROMA_COLLECTION` | Chroma collection name |
| `APP_TODAY` | Optional `YYYY-MM-DD` date override |

When `APP_TODAY` is blank, the application uses the system date. Leave
application and cancellation are restricted to 2026.

## Running locally

The repository has a `requirements.txt` production dependency list. A local
setup on Windows is:

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install pytest
Copy-Item .env.example .env
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Place the corpus, manifest, and SQLite database under `data/` before startup.
The first startup parses and indexes the corpus. Later starts compare source
hashes, manifest metadata, embedding model, and pipeline version, then only
reindex changed documents.

`GET /health` returns `200 {"status":"ok"}` after startup completes. It returns
`503` while ingestion or initialization is in progress.

### Docker Compose

The repository includes a Dockerfile and Compose configuration that install
the locked dependencies from `pyproject.toml` and `uv.lock`. To build and run
the application in Docker:

```powershell
Copy-Item .env.example .env
docker compose up --build
```

The service is available on port 8000. `docker compose up` also starts the
application when the image has already been built:

```powershell
docker compose up
```

Place the corpus, manifest, and SQLite database under `data/` before starting
the container. Compose mounts `./data` at `/app/data` and passes the runtime
paths and Gemini settings from `.env`.

## HTTP API

### `POST /chat`

The request requires `X-Employee-Id` and `Content-Type: application/json`.

```json
{
  "session_id": "demo-session",
  "message": "What is the annual leave policy?"
}
```

The response contains:

```json
{
  "request_id": "uuid",
  "answer": "The annual leave policy...",
  "route": "rag",
  "citations": [
    {
      "doc_id": "POL-LEAVE-GLOBAL-V2",
      "locator": "Annual leave"
    }
  ],
  "tool_calls": [],
  "pending_confirmation": false
}
```

Routes are `rag`, `tool`, `hybrid`, `clarify`, `no_answer`, and `refuse`.
Tool-call statuses are `pending_confirmation`, `success`, or `error`.

The API returns:

- `400` for an invalid body or content type.
- `401` for a missing or unknown employee ID.
- `403` when a session belongs to a different employee.
- `503` before startup is ready.
- `504` when chat processing exceeds the 30-second deadline.

Every response includes an `X-Process-Time` header.

## Leave workflows

The five tools are:

- `get_leave_balance`
- `list_leave_requests`
- `get_team_leave`
- `apply_leave`
- `cancel_leave`

Read permissions are enforced inside the tools:

- Employees can read their own leave data.
- Managers can read their own data and direct-report data.
- HR can read one employee's data at a time.
- Only managers can use `get_team_leave`, and only for direct reports.

Write tools always target the authenticated employee. `apply_leave` and
`cancel_leave` validate data, create a session-scoped proposal, and make no
database change until the next message clearly confirms it. Confirmation
revalidates current state and executes the write in a SQLite transaction.

Working days count Monday-Friday and exclude applicable regional public
holidays. Holiday dates are extracted automatically during ingestion and
stored in SQLite.

## Privacy and security behavior

- The employee ID header is resolved to database-backed identity, role, and
  region.
- Session ownership is checked before processing.
- Chroma filters are applied before text is returned to the agent.
- Tool authorization uses trusted runtime state rather than model-selected
  identity.
- Prior conversation text is sanitized before it is sent to the model again.
- Logs avoid raw message and response content.
- Answer text and tool arguments mask email addresses and redact phone numbers.
- The assistant refuses bulk-data requests and identity manipulation attempts.

## Tests

Run the focused test suite from the repository root:

```powershell
python -m pytest tests
```

The tests cover working-day calculations, leave validation and transactions,
retrieval filters and precedence, ingestion synchronization, tool permissions,
privacy guards, and chat API behavior.

## Assumptions

- The configured LLM, router, OCR, and embedding provider is Google Gemini.
- The runtime database uses the documented employee and leave tables.
- Leave dates are restricted to 2026.
- `APP_TODAY` is an optional repeatable-date override; otherwise the system
  date is used.
- The corpus contains `.pdf`, `.docx`, `.html`, or `.md` files.
- The data folder is runtime input and is not part of the source repository.

## Known limitations

- Semantic conflict recognition and final wording depend on the language model.
- A 30-second HTTP timeout cannot terminate a provider call already running in
  a synchronous worker thread.
- Large corpora will eventually stress full-source hashing, embedding
  throughput, Chroma recall, and in-memory parsing.
- The current implementation is designed for a single API worker.

import os
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.getenv("DATA_DIR", str(PROJECT_ROOT / "data"))).resolve()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "google").casefold()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_MODEL_FOR_AGENT = os.getenv(
    "GEMINI_MODEL_FOR_AGENT",
    "google_genai:gemini-3.5-flash-lite",
)
GEMINI_EMBEDDING_MODEL = os.getenv(
    "GEMINI_EMBEDDING_MODEL",
    "gemini-embedding-2",
)
CORPUS_DIR = os.getenv("CORPUS_DIR", str(DATA_DIR / "corpus"))
MANIFEST_PATH = os.getenv("MANIFEST_PATH", str(DATA_DIR / "manifest.json"))
CHROMA_DIR = os.getenv("CHROMA_DIR", str(DATA_DIR / "chroma_db"))
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "veltrix_hr_documents")
DB_PATH = os.getenv("DB_PATH", str(DATA_DIR / "veltrix.db"))
CHECKPOINT_DB_PATH = os.getenv(
    "CHECKPOINT_DB_PATH",
    str(DATA_DIR / "checkpoints.db"),
)
APP_TODAY = os.getenv("APP_TODAY") or date.today().isoformat()
TIKTOKEN_ENCODING = "cl100k_base"
MAX_CORPUS_TOKENS = 3000
CHAT_REQUEST_TIMEOUT_SECONDS = 30
API_PORT = 8000
API_HOST = "0.0.0.0"
API_WORKERS = 1

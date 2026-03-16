import os
from dotenv import load_dotenv
load_dotenv()

def _open_end_points():
    default = ["/auth/token", "/auth/register", "/docs", "/openapi.json", "/redoc", "/health", "/news"]
    raw = os.getenv("OPEN_END_POINTS")
    if raw is None:
        return default
    if isinstance(raw, str):
        return [p.strip() for p in raw.split(",") if p.strip()]
    return raw if isinstance(raw, list) else default


OPEN_END_POINTS = _open_end_points()


def normalized_path(path: str) -> str:
    """Path without trailing slash (or '/' if path was '/'). For matching OPEN_END_POINTS."""
    return path.rstrip("/") or "/"


OPEN_END_POINTS_NORMALIZED = {normalized_path(p) for p in OPEN_END_POINTS}


def _cors_origins():
    raw = os.getenv("CORS_ORIGINS")
    if raw is None:
        return [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "*"
        ]
    return [o.strip() for o in raw.split(",") if o.strip()]


CORS_ORIGINS = _cors_origins()


JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", "12345_54321")
JWT_ALGORITHM = "HS256"
JWT_REFRESH_SECRET_KEY = os.getenv(
    "JWT_REFRESH_SECRET_KEY", "Refresh12345_54321Refresh")
DB_USER = os.getenv("DB_USER", "root")
USE_CLOUD_SQL = os.getenv("USE_CLOUD_SQL", "false")
DB_PASS = os.getenv("DB_PASS", "")
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = int(os.getenv("DB_PORT", 3306))
DB = os.getenv("DB_NAME", "rag")
ECHO_DB_LOGS = os.getenv("ECHO_DB_LOGS", "false")

# ---------------------------------------------------------------------------
# RAG provider configuration
# ---------------------------------------------------------------------------

# Embedding: huggingface (default, local) | gemini | openai
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "huggingface")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# LLM: huggingface (default, local) | gemini | openai | anthropic
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "huggingface")
LLM_MODEL = os.getenv("LLM_MODEL", "")

# Vector store: qdrant (default)
VECTOR_STORE_PROVIDER = os.getenv("VECTOR_STORE_PROVIDER", "qdrant")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "rag_documents")

# Reranker
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

# API keys for optional providers
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")

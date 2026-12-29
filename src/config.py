"""
Central configuration. Every tunable knob for the agent lives here so the
rest of the codebase never hardcodes a model name, weight, or path.

Values come from environment variables (optionally loaded from `.env`) with
safe defaults. Malformed values never crash the import: they are recorded in
`CONFIG_ERRORS` and fall back to the default, and `validate_config()` (called
at startup by app.py / ingest.py / compare_retrieval.py) raises one clear
error listing every problem.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Project root (this file lives in src/, so the root is one level up).
_BASE_DIR = Path(__file__).resolve().parent.parent

# Problems found while parsing the environment; reported by validate_config().
CONFIG_ERRORS: list = []


def _path_from_env(name: str, default: str) -> str:
    """
    Read a path from the environment and return it as an absolute path.
    Relative values (from .env or the default) are resolved against the
    project root, so they no longer depend on the folder you launch from.
    """
    p = Path(os.getenv(name, default)).expanduser()
    if not p.is_absolute():
        p = _BASE_DIR / p
    return str(p.resolve())


def _env_int(name: str, default: int, minimum: int = None, maximum: int = None) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except ValueError:
        CONFIG_ERRORS.append(f"{name}={raw!r} is not an integer")
        return default
    if (minimum is not None and value < minimum) or (maximum is not None and value > maximum):
        CONFIG_ERRORS.append(f"{name}={value} must be between {minimum} and {maximum}")
        return default
    return value


def _env_float(name: str, default: float, minimum: float = None, maximum: float = None) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw)
    except ValueError:
        CONFIG_ERRORS.append(f"{name}={raw!r} is not a number")
        return default
    if (minimum is not None and value < minimum) or (maximum is not None and value > maximum):
        CONFIG_ERRORS.append(f"{name}={value} must be between {minimum} and {maximum}")
        return default
    return value


_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    value = raw.strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    CONFIG_ERRORS.append(f"{name}={raw!r} is not a boolean (use true/false)")
    return default


# --------------------------------------------------------------------- LLMs
GRADING_LLM_PROVIDER = os.getenv("GRADING_LLM_PROVIDER", "groq").strip().lower()
GRADING_LLM_MODEL = os.getenv("GRADING_LLM_MODEL", "openai/gpt-oss-20b")

GENERATION_LLM_PROVIDER = os.getenv("GENERATION_LLM_PROVIDER", "google").strip().lower()
GENERATION_LLM_MODEL = os.getenv("GENERATION_LLM_MODEL", "gemini-flash-latest")

LLM_TEMPERATURE = 0.0
# Per-request timeout and client-side retries for every LLM call, so a slow
# or failing provider can't hang a request indefinitely.
LLM_TIMEOUT_SECONDS = _env_float("LLM_TIMEOUT_SECONDS", 30.0, 1.0, 300.0)
LLM_MAX_RETRIES = _env_int("LLM_MAX_RETRIES", 2, 0, 5)

SUPPORTED_LLM_PROVIDERS = ("groq", "google")

# --------------------------------------------------------- embeddings/rerank
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
HF_TOKEN = os.getenv("HF_TOKEN")

RERANKER_MODEL = os.getenv("RERANKER_MODEL", "ms-marco-MiniLM-L-12-v2")
RERANKER_CACHE_DIR = _path_from_env("RERANKER_CACHE_DIR", ".cache/flashrank")

# ----------------------------------------------------------------- chunking
CHUNK_SIZE = _env_int("CHUNK_SIZE", 500, 100, 8000)
CHUNK_OVERLAP = _env_int("CHUNK_OVERLAP", 50, 0, 2000)

# ---------------------------------------------------------------- retrieval
DENSE_K = _env_int("DENSE_K", 6, 1, 100)
SPARSE_K = _env_int("SPARSE_K", 6, 1, 100)
DENSE_WEIGHT = _env_float("DENSE_WEIGHT", 0.5, 0.0, 1.0)
SPARSE_WEIGHT = _env_float("SPARSE_WEIGHT", 0.5, 0.0, 1.0)
RERANK_TOP_N = _env_int("RERANK_TOP_N", 4, 1, 50)
# Reranking can be switched off (e.g. on very small machines); retrieval then
# returns the top RERANK_TOP_N hybrid results directly.
RERANK_ENABLED = _env_bool("RERANK_ENABLED", True)

# --------------------------------------------------------------- web search
# Off by default: a private knowledge base should never leak questions to an
# external search API unless the operator opts in. When enabled, results are
# labelled as external everywhere (prompt, answer note, UI).
WEB_SEARCH_ENABLED = _env_bool("WEB_SEARCH_ENABLED", False)
WEB_SEARCH_K = _env_int("WEB_SEARCH_K", 3, 1, 10)

# ------------------------------------------------------------ agent control
MAX_RETRIES = _env_int("MAX_RETRIES", 2, 0, 5)
# Hard ceiling on graph steps (LangGraph recursion_limit), a second guard on
# top of MAX_RETRIES.
GRAPH_RECURSION_LIMIT = _env_int("GRAPH_RECURSION_LIMIT", 25, 10, 100)
# Turns of conversation history used to resolve follow-up questions.
HISTORY_TURNS = _env_int("HISTORY_TURNS", 3, 0, 10)

# ------------------------------------------------------ input / demo limits
MAX_QUESTION_CHARS = _env_int("MAX_QUESTION_CHARS", 1000, 20, 10000)
REQUEST_TIMEOUT_SECONDS = _env_float("REQUEST_TIMEOUT_SECONDS", 90.0, 5.0, 600.0)
RATE_LIMIT_PER_MINUTE = _env_int("RATE_LIMIT_PER_MINUTE", 8, 1, 1000)
GLOBAL_RATE_LIMIT_PER_MINUTE = _env_int("GLOBAL_RATE_LIMIT_PER_MINUTE", 60, 1, 100000)
# Public demo mode: disables uploads, hides internal error details.
PUBLIC_DEMO = _env_bool("PUBLIC_DEMO", False)
ENABLE_UPLOADS = _env_bool("ENABLE_UPLOADS", not PUBLIC_DEMO)
MAX_UPLOAD_MB = _env_int("MAX_UPLOAD_MB", 10, 1, 200)
MAX_UPLOAD_FILES = _env_int("MAX_UPLOAD_FILES", 10, 1, 100)
# Adding public web pages by URL makes the server fetch an address a user
# chose, so it is opt-in and always off in public demo mode. See
# src/webpages.py for the address checks.
ENABLE_URL_INGEST = _env_bool("ENABLE_URL_INGEST", False) and not PUBLIC_DEMO
CRAWL_MAX_PAGES = _env_int("CRAWL_MAX_PAGES", 10, 1, 25)
WEB_PAGE_MAX_MB = _env_int("WEB_PAGE_MAX_MB", 2, 1, 20)
WEB_FETCH_TIMEOUT_SECONDS = _env_float("WEB_FETCH_TIMEOUT_SECONDS", 60.0, 5.0, 300.0)
# Subfolder of DATA_DIR where fetched pages are saved as Markdown.
WEB_PAGES_FOLDER = "web_pages"
DEBUG = _env_bool("DEBUG", False)
# Build the dense index at app start-up if it is missing or stale (handy for
# container deployments where nobody runs `python ingest.py` by hand).
AUTO_INGEST = _env_bool("AUTO_INGEST", False)

# ----------------------------------------------------------- HTTP API (api.py)
# When set, every endpoint except the health check needs this key. Endpoints
# that change the knowledge base stay disabled until it is set.
API_KEY = os.getenv("DOCANSWER_API_KEY", "").strip()
# Browser origins allowed to call the API, comma-separated. None by default.
API_ALLOWED_ORIGINS = [o.strip() for o in os.getenv("API_ALLOWED_ORIGINS", "").split(",") if o.strip()]

# ------------------------------------------------------------------ logging
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").strip().upper()
LOG_FORMAT = os.getenv("LOG_FORMAT", "text").strip().lower()  # text | json

# -------------------------------------------------------------------- paths
CHROMA_DIR = _path_from_env("CHROMA_DIR", "chroma_db")
COLLECTION_NAME = "agentic_rag_docs"
DATA_DIR = _path_from_env("DATA_DIR", "data/sample_docs")

_PROVIDER_ENV_VAR = {"groq": "GROQ_API_KEY", "google": "GOOGLE_API_KEY"}

# Every variable that holds a credential. Their values are redacted from logs
# (see src/logging_utils.py) and never shown in the UI.
SECRET_ENV_VARS = ("GROQ_API_KEY", "GOOGLE_API_KEY", "TAVILY_API_KEY", "HF_TOKEN", "DOCANSWER_API_KEY")

_PLACEHOLDER_MARKERS = ("your_", "_here", "xxxx", "changeme")


class ConfigError(RuntimeError):
    """Raised by validate_config() / check_required_api_keys()."""


def _looks_like_placeholder(value: str) -> bool:
    v = value.strip().lower()
    return any(m in v for m in _PLACEHOLDER_MARKERS)


def check_required_api_keys():
    """
    Raise one clear, actionable error listing every missing key, instead of
    letting the first LLM call fail with a less friendly client error in the
    middle of a conversation. Called by app.py at startup.
    """
    missing, placeholder = set(), set()
    providers = {GRADING_LLM_PROVIDER, GENERATION_LLM_PROVIDER}
    for p in providers:
        var = _PROVIDER_ENV_VAR.get(p)
        if var is None:
            continue
        value = os.getenv(var, "")
        if not value.strip():
            missing.add(var)
        elif _looks_like_placeholder(value):
            placeholder.add(var)
    if WEB_SEARCH_ENABLED:
        value = os.getenv("TAVILY_API_KEY", "")
        if not value.strip():
            missing.add("TAVILY_API_KEY (required because WEB_SEARCH_ENABLED=true)")
        elif _looks_like_placeholder(value):
            placeholder.add("TAVILY_API_KEY")
    problems = []
    if missing:
        problems.append(f"Missing required API key(s): {', '.join(sorted(missing))}.")
    if placeholder:
        problems.append(
            f"API key(s) still set to the .env.example placeholder: {', '.join(sorted(placeholder))}."
        )
    if problems:
        raise ConfigError(" ".join(problems) + " Copy .env.example to .env and fill them in.")


def validate_config(require_api_keys: bool = False):
    """
    Validate configuration at startup and raise ConfigError listing every
    problem. Never includes secret values in the message.
    """
    problems = list(CONFIG_ERRORS)
    for role, provider in (("GRADING", GRADING_LLM_PROVIDER), ("GENERATION", GENERATION_LLM_PROVIDER)):
        if provider not in SUPPORTED_LLM_PROVIDERS:
            problems.append(
                f"{role}_LLM_PROVIDER={provider!r} is not supported "
                f"(use one of: {', '.join(SUPPORTED_LLM_PROVIDERS)})"
            )
    if CHUNK_OVERLAP >= CHUNK_SIZE:
        problems.append(f"CHUNK_OVERLAP ({CHUNK_OVERLAP}) must be smaller than CHUNK_SIZE ({CHUNK_SIZE})")
    if DENSE_WEIGHT + SPARSE_WEIGHT <= 0:
        problems.append("DENSE_WEIGHT and SPARSE_WEIGHT cannot both be 0")
    if LOG_FORMAT not in ("text", "json"):
        problems.append(f"LOG_FORMAT={LOG_FORMAT!r} must be 'text' or 'json'")
    if LOG_LEVEL not in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
        problems.append(f"LOG_LEVEL={LOG_LEVEL!r} is not a valid level")
    if API_KEY and (len(API_KEY) < 16 or _looks_like_placeholder(API_KEY)):
        problems.append("DOCANSWER_API_KEY must be a random value of at least 16 characters")
    if problems:
        raise ConfigError("Invalid configuration: " + "; ".join(problems))
    if require_api_keys:
        check_required_api_keys()


def public_settings() -> dict:
    """Non-secret settings, safe to log or show in the UI."""
    return {
        "grading": f"{GRADING_LLM_PROVIDER}:{GRADING_LLM_MODEL}",
        "generation": f"{GENERATION_LLM_PROVIDER}:{GENERATION_LLM_MODEL}",
        "embedding_model": EMBEDDING_MODEL,
        "reranker_model": RERANKER_MODEL if RERANK_ENABLED else "disabled",
        "dense_k": DENSE_K,
        "sparse_k": SPARSE_K,
        "weights": [DENSE_WEIGHT, SPARSE_WEIGHT],
        "rerank_top_n": RERANK_TOP_N,
        "web_search_enabled": WEB_SEARCH_ENABLED,
        "max_retries": MAX_RETRIES,
        "public_demo": PUBLIC_DEMO,
    }

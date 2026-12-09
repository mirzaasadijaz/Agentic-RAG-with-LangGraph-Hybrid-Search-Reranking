"""
Tests for src/llm.py's provider switching. Construction only (never
.invoke()), so no real API calls happen - but ChatGroq / ChatGoogleGenerativeAI
both validate their API key at construction time, so tests set dummy keys
via monkeypatch rather than needing real ones.
"""
import pytest

from src import config
from src.llm import _build_chat_model, get_generation_llm, get_grading_llm


@pytest.fixture(autouse=True)
def dummy_api_keys(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "dummy_test_key")
    monkeypatch.setenv("GOOGLE_API_KEY", "dummy_test_key")


def test_build_chat_model_groq():
    llm = _build_chat_model("groq", "llama-3.3-70b-versatile", 0.0)
    assert type(llm).__name__ == "ChatGroq"


def test_build_chat_model_google():
    llm = _build_chat_model("google", "gemini-flash-latest", 0.0)
    assert type(llm).__name__ == "ChatGoogleGenerativeAI"


def test_provider_name_is_case_insensitive():
    assert type(_build_chat_model("GROQ", "m", 0.0)).__name__ == "ChatGroq"


def test_build_chat_model_unknown_provider_raises():
    with pytest.raises(ValueError, match="Unknown LLM provider"):
        _build_chat_model("openai", "gpt-4", 0.0)


def test_clients_get_timeout_and_bounded_retries(monkeypatch):
    monkeypatch.setattr(config, "LLM_TIMEOUT_SECONDS", 12.0)
    monkeypatch.setattr(config, "LLM_MAX_RETRIES", 1)
    groq = _build_chat_model("groq", "m", 0.0)
    google = _build_chat_model("google", "gemini-flash-latest", 0.0)
    assert groq.request_timeout == 12.0 and groq.max_retries == 1
    assert google.timeout == 12.0 and google.max_retries == 1


def test_get_grading_llm_uses_configured_provider():
    llm = get_grading_llm()
    assert type(llm).__name__ == {"groq": "ChatGroq", "google": "ChatGoogleGenerativeAI"}[
        config.GRADING_LLM_PROVIDER
    ]


def test_get_generation_llm_uses_configured_provider():
    llm = get_generation_llm()
    assert type(llm).__name__ == {"groq": "ChatGroq", "google": "ChatGoogleGenerativeAI"}[
        config.GENERATION_LLM_PROVIDER
    ]


def test_structured_output_chain_builds_for_both_providers():
    """Exercises the exact pattern chains.py uses for every grader/router."""
    from src.chains import _structured
    from src.schemas import GradeDocuments

    for provider, model in [("groq", "openai/gpt-oss-20b"), ("google", "gemini-flash-latest")]:
        chain = _structured(_build_chat_model(provider, model, 0.0), GradeDocuments)
        assert chain is not None

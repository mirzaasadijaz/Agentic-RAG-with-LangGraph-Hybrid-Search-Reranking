"""
Shared fixtures. Unit tests never touch the network or a paid API: every
LLM, embedding model, reranker model and web-search call is faked or
patched. Tests that need real providers live in tests/integration/ and are
skipped unless credentials (or RUN_MODEL_TESTS=1) are present.
"""
import pytest

from src import config, retrieval, tools


@pytest.fixture(autouse=True)
def isolated_state(tmp_path, monkeypatch):
    """Fresh caches and a throwaway index directory for every test."""
    monkeypatch.setattr(config, "CHROMA_DIR", str(tmp_path / "chroma"))
    monkeypatch.setattr(config, "WEB_SEARCH_ENABLED", False)
    retrieval.get_retriever.cache_clear()
    tools._web_search_tool = None
    yield
    retrieval.get_retriever.cache_clear()
    tools._web_search_tool = None


@pytest.fixture(scope="session")
def sample_chunks():
    return retrieval.load_and_split_documents(config.DATA_DIR)

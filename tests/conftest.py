"""
Shared fixtures. Unit tests never touch the network or a paid API: every
LLM, embedding model, reranker model and web-search call is faked or
patched. Tests that need real providers live in tests/integration/ and are
skipped unless credentials (or RUN_MODEL_TESTS=1) are present.
"""
import pytest
from langchain_core.embeddings import Embeddings

from src import config, ingestion, retrieval, tools


@pytest.fixture(autouse=True)
def isolated_state(tmp_path, monkeypatch):
    """Fresh caches and a throwaway index directory for every test."""
    monkeypatch.setattr(config, "CHROMA_DIR", str(tmp_path / "chroma"))
    monkeypatch.setattr(config, "WEB_SEARCH_ENABLED", False)
    retrieval.get_retriever.cache_clear()
    ingestion.list_sources.cache_clear()
    tools._web_search_tool = None
    yield
    retrieval.get_retriever.cache_clear()
    ingestion.list_sources.cache_clear()
    tools._web_search_tool = None


@pytest.fixture(scope="session")
def sample_chunks():
    return retrieval.load_and_split_documents(config.DATA_DIR)


class FakeEmbeddings(Embeddings):
    """Offline stand-in for the HuggingFace model, so index tests need no download."""

    def embed_documents(self, texts):
        return [[float(len(t) % 7) + 1, float(len(t) % 5) + 1, 1.0] for t in texts]

    def embed_query(self, text):
        return self.embed_documents([text])[0]


@pytest.fixture
def knowledge_base(tmp_path, monkeypatch):
    """A throwaway DATA_DIR with one document, and a real Chroma index with fake embeddings."""
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "pricing.md").write_text("# Pricing\n\nThe Business plan costs $15.\n", encoding="utf-8")
    monkeypatch.setattr(config, "DATA_DIR", str(folder))
    monkeypatch.setattr(config, "ENABLE_UPLOADS", True)
    monkeypatch.setattr(retrieval, "get_embeddings", FakeEmbeddings)
    monkeypatch.setattr(retrieval, "build_kb_description", lambda chunks: "test kb")
    ingestion.rebuild_index()
    return folder

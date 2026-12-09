"""
Tests for the hybrid retrieval layer, recovered from the original suite and
updated for the LumenVault sample knowledge base. They exercise the real
functions in src/retrieval.py. Chunking and BM25 (sparse) retrieval are
pure-local and need no network access. The dense/embedding half and the
reranker model are replaced with lightweight fakes so this suite runs
offline; the real models are exercised by tests/integration/ (marker
`models`) and by `python compare_retrieval.py --benchmark`.
"""
from pathlib import Path
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever

from src import config, retrieval
from src.retrieval import (
    build_pipeline,
    build_vectorstore,
    dedupe_documents,
    get_hybrid_retriever,
    get_reranker,
    get_sparse_retriever,
    index_status,
    load_and_split_documents,
)

EXPECTED_SOURCES = {
    "company_overview.md", "company_policies.pdf", "faq.md",
    "pricing_plans.md", "product_guide.md", "support_procedures.md",
}


# ------------------------------------------------------------- loading


def test_every_sample_file_contributes_chunks(sample_chunks):
    assert {c.metadata["source"] for c in sample_chunks} == EXPECTED_SOURCES
    assert all(len(c.page_content) <= config.CHUNK_SIZE + 50 for c in sample_chunks)


def test_sample_knowledge_base_is_labelled_fictional():
    for path in Path(config.DATA_DIR).iterdir():
        if path.suffix == ".md":
            assert "FICTIONAL SAMPLE DATA" in path.read_text(encoding="utf-8"), path.name


def test_chunk_metadata_is_consistent_and_citable(sample_chunks):
    ids = [c.metadata["chunk_id"] for c in sample_chunks]
    assert len(ids) == len(set(ids)), "chunk ids must be unique"
    for c in sample_chunks:
        m = c.metadata
        assert m["origin"] == "internal"
        assert set(m) <= set(retrieval._KEEP_KEYS)
        assert all(v is not None for v in m.values())  # Chroma rejects None
        if m["file_type"] == "pdf" and not m.get("is_metadata"):
            assert isinstance(m["page"], int) and m["page"] >= 1  # 1-based pages
        if m["file_type"] == "md":
            assert m["section"]


def test_chunk_ids_are_stable_across_loads(sample_chunks):
    again = load_and_split_documents(config.DATA_DIR)
    assert [c.metadata["chunk_id"] for c in again] == [c.metadata["chunk_id"] for c in sample_chunks]


def test_markdown_chunks_keep_heading_context(sample_chunks):
    chunk = next(c for c in sample_chunks if c.metadata.get("section") == "Business Plan")
    assert chunk.page_content.startswith("LumenVault Pricing Plans > Business Plan")


def test_pdf_ligatures_are_normalized(sample_chunks):
    text = " ".join(c.page_content for c in sample_chunks if c.metadata["source"].endswith(".pdf"))
    assert "remote-first" in text and "ﬁ" not in text


def test_pdf_metadata_chunk_is_indexed(sample_chunks):
    meta = [c for c in sample_chunks if c.metadata.get("is_metadata")]
    assert any("Company Policies Handbook" in c.page_content for c in meta)


def test_empty_data_dir_raises_clear_error(tmp_path):
    import pytest

    with pytest.raises(FileNotFoundError, match="No readable documents"):
        load_and_split_documents(str(tmp_path))


def test_unreadable_file_is_skipped_not_fatal(tmp_path):
    (tmp_path / "good.txt").write_text("LumenVault test content about quotas.", encoding="utf-8")
    (tmp_path / "broken.pdf").write_bytes(b"not a pdf")
    chunks = load_and_split_documents(str(tmp_path))
    assert {c.metadata["source"] for c in chunks} == {"good.txt"}


# ------------------------------------------------------------- BM25


def test_bm25_tokenizer_handles_case_punctuation_codes_and_stopwords():
    assert retrieval.bm25_tokenize("What does ERR_507_QUOTA_EXCEEDED mean?") == [
        "err_507_quota_exceeded", "mean"]


def test_sparse_retriever_finds_exact_error_code(sample_chunks):
    """BM25 should nail an exact keyword/error-code match."""
    results = get_sparse_retriever(sample_chunks).invoke("ERR_507_QUOTA_EXCEEDED")
    assert "ERR_507_QUOTA_EXCEEDED" in results[0].page_content


def test_sparse_retriever_is_case_and_punctuation_insensitive(sample_chunks):
    r = get_sparse_retriever(sample_chunks, k=1)
    assert "lumenvault-diagnostics.zip" in r.invoke("which file does EXPORT DIAGNOSTIC LOGS produce?")[0].page_content


# ------------------------------------------------------------- hybrid


class _FakeDenseRetriever(BaseRetriever):
    """Stands in for the Chroma+embeddings retriever so this test needs no network."""

    docs: list

    def _get_relevant_documents(self, query, *, run_manager=None):
        return self.docs


def test_hybrid_retriever_fuses_dense_and_sparse(sample_chunks):
    """
    Exercises the real get_hybrid_retriever() code path, with only the
    dense half faked out, and checks the EnsembleRetriever fusion actually
    returns documents found by BOTH sub-retrievers, not just one.
    """
    dense_only_doc = Document(page_content="A completely dense-only fake result.",
                              metadata={"chunk_id": "fake#0", "source": "fake.md"})
    hybrid = get_hybrid_retriever(sample_chunks, _FakeDenseRetriever(docs=[dense_only_doc]))
    results = hybrid.invoke("What is the storage quota error code?")
    assert any(d.page_content == dense_only_doc.page_content for d in results)
    assert any(d.page_content != dense_only_doc.page_content for d in results)


def test_hybrid_retriever_deduplicates_the_same_chunk_from_both_retrievers(sample_chunks):
    bm25_top = get_sparse_retriever(sample_chunks).invoke("ERR_507_QUOTA_EXCEEDED")[0]
    # Dense returns a copy of the same chunk (as Chroma would, a new object).
    copy = Document(page_content=bm25_top.page_content, metadata=dict(bm25_top.metadata))
    results = get_hybrid_retriever(sample_chunks, _FakeDenseRetriever(docs=[copy])).invoke(
        "ERR_507_QUOTA_EXCEEDED")
    ids = [d.metadata["chunk_id"] for d in results]
    assert len(ids) == len(set(ids))
    assert ids[0] == bm25_top.metadata["chunk_id"]  # found by both -> ranked first


def test_dedupe_catches_identical_text_with_different_ids_and_respects_k():
    docs = [
        Document(page_content="Same   text", metadata={"chunk_id": "a"}),
        Document(page_content="same text", metadata={"chunk_id": "b"}),
        Document(page_content="Other", metadata={"chunk_id": "c"}),
        Document(page_content="Third", metadata={"chunk_id": "d"}),
    ]
    assert [d.metadata["chunk_id"] for d in dedupe_documents(docs)] == ["a", "c", "d"]
    assert len(dedupe_documents(docs, k=2)) == 2


def test_weights_and_top_k_come_from_config(sample_chunks, monkeypatch):
    monkeypatch.setattr(config, "DENSE_WEIGHT", 0.3)
    monkeypatch.setattr(config, "SPARSE_WEIGHT", 0.7)
    monkeypatch.setattr(config, "SPARSE_K", 2)
    hybrid = get_hybrid_retriever(sample_chunks, _FakeDenseRetriever(docs=[]))
    assert hybrid.retriever.weights == [0.3, 0.7]
    assert hybrid.retriever.retrievers[1].k == 2


def test_pipeline_without_reranking_returns_top_n(sample_chunks, monkeypatch):
    monkeypatch.setattr(config, "RERANK_TOP_N", 3)
    pipeline = build_pipeline(sample_chunks, _FakeDenseRetriever(docs=[]), rerank=False)
    assert len(pipeline.invoke("Business plan price")) == 3


# ------------------------------------------------------------- index


class _FakeEmbeddings(Embeddings):
    """Offline stand-in for the HuggingFace model, so index tests need no download."""

    def embed_documents(self, texts):
        return [[float(len(t) % 7) + 1, float(len(t) % 5) + 1, 1.0] for t in texts]

    def embed_query(self, text):
        return self.embed_documents([text])[0]


def test_rebuilding_the_index_does_not_duplicate_chunks(tmp_path, sample_chunks):
    """Regression: re-running ingest used to append a second copy of every chunk."""
    with patch("src.retrieval.get_embeddings", return_value=_FakeEmbeddings()), \
         patch("src.retrieval.build_kb_description", return_value="test kb"):
        first = build_vectorstore(sample_chunks, persist_directory=str(tmp_path))
        assert len(first.get()["ids"]) == len(sample_chunks)
        second = build_vectorstore(sample_chunks, persist_directory=str(tmp_path))
        assert sorted(second.get()["ids"]) == sorted(c.metadata["chunk_id"] for c in sample_chunks)


def test_index_status_detects_missing_and_stale_index(tmp_path, sample_chunks):
    assert index_status(sample_chunks, str(tmp_path))["state"] == "missing"
    with patch("src.retrieval.get_embeddings", return_value=_FakeEmbeddings()), \
         patch("src.retrieval.build_kb_description", return_value="test kb"):
        build_vectorstore(sample_chunks, persist_directory=str(tmp_path))
    assert index_status(sample_chunks, str(tmp_path))["state"] == "ok"
    changed = sample_chunks[:-1]
    assert index_status(changed, str(tmp_path))["state"] == "stale"


def test_kb_description_falls_back_to_excerpts_when_llm_fails(sample_chunks):
    with patch("src.llm.get_grading_llm", side_effect=RuntimeError("no key")):
        text = retrieval.build_kb_description(sample_chunks)
    assert len(text) <= 2000
    for source in EXPECTED_SOURCES:  # every file must survive the length cap
        assert f"File: {source}" in text


# ------------------------------------------------------------- reranker


def test_reranker_uses_configured_model_and_cache_dir_and_respects_top_n():
    """
    Uses a real flashrank.Ranker subclass with only the model download
    faked, so this exercises the exact FlashrankRerank(client=...) wiring
    that get_reranker() ships with.
    """
    import flashrank

    class _FakeRanker(flashrank.Ranker):
        def __init__(self, model_name, cache_dir, **kwargs):  # skips the real download
            self.seen = {"model_name": model_name, "cache_dir": cache_dir}

        def rerank(self, request):
            ranked = [
                {"id": p["id"], "text": p["text"], "meta": p["meta"], "score": float(len(p["text"]))}
                for p in request.passages
            ]
            return sorted(ranked, key=lambda r: r["score"], reverse=True)

    with patch("flashrank.Ranker", _FakeRanker):
        reranker = get_reranker()

    assert reranker.client.seen == {
        "model_name": config.RERANKER_MODEL,
        "cache_dir": config.RERANKER_CACHE_DIR,
    }

    docs = [Document(page_content="x" * n) for n in range(1, config.RERANK_TOP_N + 4)]
    result = reranker.compress_documents(docs, "any query")
    assert len(result) == config.RERANK_TOP_N
    scores = [d.metadata["relevance_score"] for d in result]
    assert scores == sorted(scores, reverse=True)

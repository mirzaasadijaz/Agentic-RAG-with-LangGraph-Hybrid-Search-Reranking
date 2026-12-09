"""
Real embedding + reranker models on the sample knowledge base. No API keys,
but the first run downloads BAAI/bge-small-en-v1.5 and the FlashRank model
from Hugging Face, so these are opt-in:

    RUN_MODEL_TESTS=1 python -m pytest -m models
"""
import os

import pytest

from src import config, retrieval
from src.evaluation import is_relevant

pytestmark = [
    pytest.mark.models,
    pytest.mark.skipif(os.getenv("RUN_MODEL_TESTS") != "1", reason="set RUN_MODEL_TESTS=1 (downloads models)"),
]


@pytest.fixture(scope="module")
def real_pipeline(tmp_path_factory):
    persist = str(tmp_path_factory.mktemp("chroma"))
    chunks = retrieval.load_and_split_documents(config.DATA_DIR)
    retrieval.build_vectorstore(chunks, persist_directory=persist)
    old = config.CHROMA_DIR
    config.CHROMA_DIR = persist
    try:
        yield chunks, retrieval.build_pipeline(chunks, rerank=True), persist
    finally:
        config.CHROMA_DIR = old


@pytest.mark.parametrize("question,source,phrase", [
    ("What happens when my team runs out of space?", "pricing_plans.md", "uploads are paused"),
    ("Is there a price reduction for charities?", "pricing_plans.md", "Nonprofits"),
    ("ERR_409_SYNC_CONFLICT", "product_guide.md", "ERR_409_SYNC_CONFLICT"),
    ("How many days of paid vacation do full-time employees get?", "company_policies.pdf", "25 days"),
])
def test_hybrid_rerank_finds_the_evidence(real_pipeline, question, source, phrase):
    _, pipeline, _ = real_pipeline
    docs = pipeline.invoke(question)
    assert len(docs) <= config.RERANK_TOP_N
    assert any(is_relevant(d, [{"source": source, "contains": phrase}]) for d in docs)
    assert all("relevance_score" in d.metadata for d in docs)


def test_index_manifest_is_ok_after_build(real_pipeline):
    # Pass the directory explicitly: the autouse fixture in conftest.py points
    # config.CHROMA_DIR at a fresh temp dir for every test function.
    chunks, _, persist = real_pipeline
    assert retrieval.index_status(chunks, persist)["state"] == "ok"

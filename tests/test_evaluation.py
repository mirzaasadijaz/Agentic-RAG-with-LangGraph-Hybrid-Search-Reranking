"""Benchmark dataset integrity and metric correctness."""
from pathlib import Path

import pytest
from langchain_core.documents import Document

from src.evaluation import (
    answer_is_correct,
    citation_scores,
    load_dataset,
    matches_evidence,
    normalize,
    percentile,
    score_ranking,
    summarize,
)

DATASET = Path(__file__).resolve().parent.parent / "benchmark" / "eval_dataset.jsonl"


def _doc(text, source="a.md"):
    return Document(page_content=text, metadata={"source": source})


@pytest.fixture(scope="module")
def dataset():
    return load_dataset(DATASET)


def test_dataset_has_required_size_and_categories(dataset):
    assert len(dataset) >= 30
    cats = {q["category"] for q in dataset}
    assert cats == {"factual", "paraphrase", "keyword", "multi_passage", "unanswerable"}
    assert sum(not q["answerable"] for q in dataset) >= 5
    for q in dataset:
        if q["answerable"]:
            assert q["reference_answer"] and q["answer_must_include"], q["id"]


def test_every_evidence_phrase_exists_in_the_knowledge_base(dataset, sample_chunks):
    """Guards against the dataset drifting from the documents (or vice versa)."""
    for q in dataset:
        for e in q["evidence"]:
            assert any(matches_evidence(c, e) for c in sample_chunks), (q["id"], e)


def test_unanswerable_questions_have_no_matching_evidence(dataset):
    for q in dataset:
        if not q["answerable"]:
            assert q["evidence"] == [] and q["reference_answer"] is None


def test_normalize_ignores_markdown_case_and_whitespace():
    assert normalize("| **ERR_507**  |\n Quota ") == "err_507 quota"


def test_score_ranking_perfect_and_miss():
    ev = [{"source": "a.md", "contains": "needle"}]
    perfect = score_ranking([_doc("the needle"), _doc("x"), _doc("y"), _doc("z")], ev, 4)
    assert perfect == {"recall": 1.0, "precision": 0.25, "hit": 1.0, "rr": 1.0, "first_relevant_rank": 1}
    miss = score_ranking([_doc("x")] * 4, ev, 4)
    assert miss["recall"] == 0 and miss["rr"] == 0 and miss["first_relevant_rank"] is None


def test_score_ranking_requires_matching_source():
    ev = [{"source": "a.md", "contains": "needle"}]
    assert score_ranking([_doc("needle", source="b.md")], ev, 1)["hit"] == 0


def test_score_ranking_rank_and_groups():
    ev = [{"source": "a.md", "contains": "fact one", "group": "f1"},
          {"source": "b.md", "contains": "fact one", "group": "f1"},
          {"source": "a.md", "contains": "fact two"}]
    docs = [_doc("noise"), _doc("fact one", "b.md"), _doc("noise 2"), _doc("noise 3")]
    s = score_ranking(docs, ev, 4)
    assert s["recall"] == 0.5  # two required facts, one found (via its alternative)
    assert s["rr"] == 0.5 and s["first_relevant_rank"] == 2


def test_score_ranking_only_counts_top_k():
    ev = [{"source": "a.md", "contains": "needle"}]
    assert score_ranking([_doc("x"), _doc("needle")], ev, 1)["hit"] == 0


def test_summarize_and_percentile():
    rows = [{"recall": 1, "precision": .5, "hit": 1, "rr": 1}, {"recall": 0, "precision": 0, "hit": 0, "rr": 0}]
    s = summarize(rows, [10, 20, 30, 40])
    assert s["recall_at_k"] == 0.5 and s["mrr"] == 0.5 and s["latency_ms_mean"] == 25
    assert percentile([1, 2, 3, 4, 5], 50) == 3 and percentile([], 95) == 0


def test_answer_and_citation_scoring():
    assert answer_is_correct("It costs **$15** per user.", ["$15"])
    assert not answer_is_correct("It costs $20.", ["$15"])
    assert not answer_is_correct("anything", [])
    ev = [{"source": "pricing_plans.md", "contains": "x"}]
    cites = [{"source": "pricing_plans.md", "explicit": True}, {"source": "faq.md", "explicit": True}]
    assert citation_scores(cites, ev) == {"has_citation": 1.0, "citation_precision": 0.5}
    assert citation_scores([{"source": "faq.md", "explicit": False}], ev)["has_citation"] == 0.0


def test_answer_benchmark_scoring_and_aggregation():
    from evaluate_answers import aggregate, score_answer

    q_ok = {"id": "a", "category": "factual", "answerable": True, "answer_must_include": ["$15"],
            "evidence": [{"source": "pricing_plans.md", "contains": "$15"}]}
    q_no = {"id": "b", "category": "unanswerable", "answerable": False, "answer_must_include": [], "evidence": []}
    rows = [
        score_answer(q_ok, {"answer_type": "answer", "generation": "It is $15 [S1].",
                            "citations": [{"source": "pricing_plans.md", "explicit": True}]}),
        score_answer(q_no, {"answer_type": "answer", "generation": "The ticker is LMV."}),
    ]
    s = aggregate(rows)
    assert s["answer_correctness"] == 1.0
    assert s["hallucination_on_unanswerable"] == 1.0
    assert s["abstention_accuracy"] == 0.5
    assert s["citation_rate"] == 1.0 and s["citation_precision"] == 1.0

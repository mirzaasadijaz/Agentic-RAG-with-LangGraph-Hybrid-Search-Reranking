"""
Evaluation helpers shared by compare_retrieval.py (retrieval benchmark) and
evaluate_answers.py (answer-generation benchmark), kept free of model code
so they can be unit-tested offline.

Relevance is judged at passage level, independent of chunking: a retrieved
chunk is relevant to a question if it comes from an evidence `source` and
contains that evidence's `contains` phrase (after light normalisation).

Evidence items that share a `group` are alternative locations of the same
fact (e.g. the SLA is stated in both the pricing page and the FAQ); items
without a group are separate required facts.

Retrieval metrics (per question, then averaged over answerable questions):
    recall@k     fraction of the question's required facts (evidence groups)
                 found in the top k
    precision@k  fraction of the top k chunks that match any evidence item
    hit@k        1 if any evidence item is found in the top k, else 0
    rr           1 / rank of the first relevant chunk (0 if none) -> MRR

Answer metrics (evaluate_answers.py) are computed separately and never
mixed into retrieval numbers.
"""
import json
import re
import statistics
import unicodedata
from pathlib import Path

_MD_NOISE = re.compile(r"[*|`>#]")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "").lower()
    text = _MD_NOISE.sub(" ", text)
    return " ".join(text.split())


def load_dataset(path) -> list:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            for key in ("id", "category", "question", "evidence"):
                if key not in row:
                    raise ValueError(f"{path}:{line_no} is missing {key!r}")
            row["answerable"] = bool(row["evidence"])
            rows.append(row)
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path} has duplicate question ids")
    return rows


def _source_name(doc) -> str:
    meta = getattr(doc, "metadata", None) or {}
    return Path(str(meta.get("source", ""))).name


def matches_evidence(doc, item: dict) -> bool:
    return _source_name(doc) == item["source"] and normalize(item["contains"]) in normalize(doc.page_content)


def is_relevant(doc, evidence: list) -> bool:
    return any(matches_evidence(doc, e) for e in evidence)


def score_ranking(docs: list, evidence: list, k: int) -> dict:
    """Retrieval metrics for one question's ranked results."""
    top = list(docs)[:k]
    if not evidence:
        raise ValueError("score_ranking needs at least one evidence item")
    groups = {}
    for i, e in enumerate(evidence):
        groups.setdefault(e.get("group", f"_{i}"), []).append(e)
    found = sum(1 for items in groups.values()
                if any(matches_evidence(d, e) for d in top for e in items))
    relevant_flags = [is_relevant(d, evidence) for d in top]
    first = next((i for i, flag in enumerate(relevant_flags, 1) if flag), None)
    return {
        "recall": found / len(groups),
        "precision": sum(relevant_flags) / k,
        "hit": 1.0 if first else 0.0,
        "rr": 1.0 / first if first else 0.0,
        "first_relevant_rank": first,
    }


def percentile(values, pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round(pct / 100 * (len(ordered) - 1))))
    return ordered[idx]


def summarize(rows: list, latencies_ms: list) -> dict:
    """Average per-question metrics; latency stats over every query."""
    def mean(key):
        return round(statistics.fmean(r[key] for r in rows), 4) if rows else 0.0

    return {
        "questions": len(rows),
        "recall_at_k": mean("recall"),
        "precision_at_k": mean("precision"),
        "hit_rate_at_k": mean("hit"),
        "mrr": mean("rr"),
        "latency_ms_mean": round(statistics.fmean(latencies_ms), 2) if latencies_ms else 0.0,
        "latency_ms_p50": round(percentile(latencies_ms, 50), 2),
        "latency_ms_p95": round(percentile(latencies_ms, 95), 2),
    }


# ------------------------------------------------------------ answer metrics


def answer_is_correct(answer: str, must_include: list) -> bool:
    """Deterministic check: every required key fact appears in the answer."""
    if not must_include:
        return False
    a = normalize(answer)
    return all(normalize(x) in a for x in must_include)


def citation_scores(citations: list, evidence: list) -> dict:
    """
    citation_precision: share of explicit citations pointing at an evidence
    source. has_citation: the answer cited at least one passage.
    """
    explicit = [c for c in citations if c.get("explicit")]
    sources = {e["source"] for e in evidence}
    if not explicit:
        return {"has_citation": 0.0, "citation_precision": 0.0}
    good = sum(1 for c in explicit if Path(str(c.get("source", ""))).name in sources)
    return {"has_citation": 1.0, "citation_precision": good / len(explicit)}

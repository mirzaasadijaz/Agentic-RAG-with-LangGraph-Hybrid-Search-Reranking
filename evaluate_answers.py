"""
Answer-generation benchmark: runs every question in
benchmark/eval_dataset.jsonl through the full agent (routing, retrieval,
grading, generation) and scores the final answers. Kept separate from the
retrieval benchmark (compare_retrieval.py) on purpose.

Needs real LLM API keys (it makes several calls per question) and a built
index (`python ingest.py`). Web search is forced off so every answer must
come from the documents.

Metrics:
    answer_correctness   answerable questions whose answer contains every
                         `answer_must_include` fact (deterministic string check)
    abstention_accuracy  share of questions where the agent abstained exactly
                         when it should (unanswerable -> abstain, answerable -> answer)
    false_abstention     answerable questions the agent refused to answer
    hallucination_on_unanswerable  unanswerable questions it answered anyway
    citation_rate        answered questions with at least one explicit citation
    citation_precision   share of explicit citations that point at an evidence source

Usage:
    python evaluate_answers.py [--limit N] [--delay 2.0]
"""
import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from src import config
from src.evaluation import answer_is_correct, citation_scores, load_dataset

ROOT = Path(__file__).resolve().parent


def score_answer(q: dict, final: dict) -> dict:
    answered = final.get("answer_type") == "answer"
    row = {
        "id": q["id"],
        "category": q["category"],
        "answerable": q["answerable"],
        "answer_type": final.get("answer_type"),
        "answer": final.get("generation", ""),
        "retries": final.get("retry_count", 0),
        "abstention_correct": answered == q["answerable"],
    }
    if q["answerable"]:
        row["correct"] = answered and answer_is_correct(final.get("generation", ""), q["answer_must_include"])
        if answered:
            row.update(citation_scores(final.get("citations", []), q["evidence"]))
    return row


def aggregate(rows: list) -> dict:
    ans = [r for r in rows if r["answerable"]]
    unans = [r for r in rows if not r["answerable"]]
    answered = [r for r in ans if r["answer_type"] == "answer"]

    def rate(items, pred):
        return round(sum(1 for r in items if pred(r)) / len(items), 4) if items else None

    return {
        "questions": len(rows),
        "answer_correctness": rate(ans, lambda r: r.get("correct")),
        "abstention_accuracy": rate(rows, lambda r: r["abstention_correct"]),
        "false_abstention": rate(ans, lambda r: r["answer_type"] != "answer"),
        "hallucination_on_unanswerable": rate(unans, lambda r: r["answer_type"] == "answer"),
        "citation_rate": rate(answered, lambda r: r.get("has_citation") == 1.0),
        "citation_precision": (round(sum(r["citation_precision"] for r in answered) / len(answered), 4)
                               if answered else None),
        "errors": sum(1 for r in rows if r["answer_type"] == "error"),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=ROOT / "benchmark" / "eval_dataset.jsonl")
    parser.add_argument("--out", type=Path, default=ROOT / "benchmark" / "results")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--delay", type=float, default=1.0, help="seconds between questions (rate limits)")
    args = parser.parse_args(argv)

    config.WEB_SEARCH_ENABLED = False
    config.validate_config(require_api_keys=True)
    from src.graph import ask, build_graph

    dataset = load_dataset(args.dataset)[: args.limit]
    graph = build_graph()
    rows = []
    for i, q in enumerate(dataset, 1):
        t = time.perf_counter()
        final = ask(graph, q["question"])
        row = score_answer(q, final)
        row["latency_s"] = round(time.perf_counter() - t, 2)
        rows.append(row)
        print(f"[{i}/{len(dataset)}] {q['id']} {row['answer_type']:<8} correct={row.get('correct')}")
        time.sleep(args.delay)

    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "settings": config.public_settings(),
        "summary": aggregate(rows),
        "rows": rows,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "answer_results.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))
    print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""
Retrieval comparison and benchmark.

Single query (unchanged behaviour): prints hybrid (dense+BM25) results BEFORE
reranking, then the same candidate set AFTER cross-encoder reranking.

    python compare_retrieval.py "your question here"

Benchmark: runs every question in benchmark/eval_dataset.jsonl through each
retrieval mode under identical conditions (same chunks, same index, same k)
and writes machine-readable results plus a Markdown report:

    python compare_retrieval.py --benchmark
    python compare_retrieval.py --benchmark --modes bm25,dense,hybrid,hybrid_rerank --k 4

Modes:
    bm25_basic     BM25 with LangChain's default whitespace tokenizer (the
                   original project's setting; ablation baseline, offline)
    bm25           BM25 with the improved tokenizer used in production (offline)
    dense          Chroma + local embeddings only
    hybrid         dense + BM25 fused with weighted RRF, de-duplicated
    hybrid_rerank  hybrid candidates re-scored by the FlashRank cross-encoder

Every mode returns its top k. Run `python ingest.py` first: dense modes need
the Chroma index, and the embedding/reranker models download on first use.
A mode that cannot run (for example, no network to download a model) is
recorded as "not_run" with the reason; no numbers are invented for it.
Answer-generation metrics live in evaluate_answers.py and need API keys.
"""
import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from src import config
from src.evaluation import load_dataset, score_ranking, summarize

ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = ROOT / "benchmark" / "eval_dataset.jsonl"
DEFAULT_OUT = ROOT / "benchmark" / "results"
ALL_MODES = ("bm25_basic", "bm25", "dense", "hybrid", "hybrid_rerank")


# ------------------------------------------------------------ single query


def compare_one(query: str):
    from src.retrieval import get_hybrid_retriever, get_reranker

    print(f"Query: {query!r}\n")
    hybrid_docs = get_hybrid_retriever().invoke(query)
    print(f"--- Hybrid search (dense + BM25 fusion), {len(hybrid_docs)} candidates ---")
    for i, d in enumerate(hybrid_docs):
        print(f"{i + 1}. [{d.metadata.get('chunk_id')}] {d.page_content[:90].strip()}...")

    reranked_docs = get_reranker().compress_documents(hybrid_docs, query)
    print(f"\n--- After cross-encoder reranking, top {len(reranked_docs)} ---")
    for i, d in enumerate(reranked_docs):
        score = d.metadata.get("relevance_score")
        score_str = f" (score={score:.3f})" if score is not None else ""
        print(f"{i + 1}.{score_str} [{d.metadata.get('chunk_id')}] {d.page_content[:90].strip()}...")

    print(
        f"\nNote: hybrid search returns up to {config.DENSE_K + config.SPARSE_K} "
        f"candidates ranked by fused dense/BM25 scores; reranking rescores each "
        f"(query, doc) pair jointly and keeps only the top {config.RERANK_TOP_N}, "
        f"which is what the agent actually reasons over."
    )


# --------------------------------------------------------------- benchmark


def build_mode(mode: str, chunks, k: int):
    """Return a callable query -> ranked docs for one mode."""
    from src import retrieval

    if mode == "bm25_basic":
        from langchain_community.retrievers import BM25Retriever

        r = BM25Retriever.from_documents(chunks)
        r.k = k
        return r.invoke
    if mode == "bm25":
        r = retrieval.get_sparse_retriever(chunks, k=k)
        return r.invoke
    if mode == "dense":
        r = retrieval.get_dense_retriever(k=k)
        return r.invoke
    if mode == "hybrid":
        r = retrieval.get_hybrid_retriever(chunks, k=k)
        return r.invoke
    if mode == "hybrid_rerank":
        r = retrieval.build_pipeline(chunks, rerank=True, top_n=k)
        return r.invoke
    raise ValueError(f"unknown mode {mode!r}")


def _git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, timeout=5)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                               capture_output=True, text=True, timeout=5).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def _versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version

    out = {"python": platform.python_version(), "platform": platform.platform()}
    for pkg in ("langchain-core", "langchain-classic", "langchain-chroma", "chromadb", "rank-bm25",
                "flashrank", "sentence-transformers", "torch"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = None
    return out


def run_benchmark(dataset_path: Path, out_dir: Path, modes, k: int, repeats: int = 1) -> dict:
    from src.retrieval import corpus_fingerprint, index_status, load_and_split_documents

    dataset = load_dataset(dataset_path)
    answerable = [q for q in dataset if q["answerable"]]
    chunks = load_and_split_documents(config.DATA_DIR)
    status = index_status(chunks)

    results = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "dataset": {
            "path": str(dataset_path.relative_to(ROOT)) if dataset_path.is_relative_to(ROOT) else str(dataset_path),
            "sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest()[:16],
            "questions": len(dataset),
            "answerable": len(answerable),
            "categories": sorted({q["category"] for q in dataset}),
        },
        "corpus": {"chunks": len(chunks), "fingerprint": corpus_fingerprint(chunks),
                   "dense_index": status},
        "settings": {"k": k, "repeats": repeats, **config.public_settings(),
                     "chunk_size": config.CHUNK_SIZE, "chunk_overlap": config.CHUNK_OVERLAP},
        "environment": _versions(),
        "modes": {},
    }
    per_question = []

    for mode in modes:
        print(f"\n=== {mode} ===")
        if mode in ("dense", "hybrid", "hybrid_rerank") and status["state"] != "ok":
            reason = f"dense index {status['state']}: {status['message']}"
            print(f"  not run: {reason}")
            results["modes"][mode] = {"status": "not_run", "reason": reason}
            continue
        try:
            t0 = time.perf_counter()
            search = build_mode(mode, chunks, k)
            search(answerable[0]["question"])  # warm-up: loads models, excluded from latency
            setup_s = time.perf_counter() - t0
        except Exception as e:
            reason = f"{type(e).__name__}: {str(e)[:300]}"
            print(f"  not run: {reason}")
            results["modes"][mode] = {"status": "not_run", "reason": reason}
            continue

        rows, latencies, by_cat = [], [], {}
        for q in answerable:
            docs = None
            for _ in range(repeats):
                t = time.perf_counter()
                docs = search(q["question"])
                latencies.append((time.perf_counter() - t) * 1000)
            score = score_ranking(docs, q["evidence"], k)
            rows.append(score)
            by_cat.setdefault(q["category"], []).append(score)
            per_question.append({
                "mode": mode, "id": q["id"], "category": q["category"],
                "recall": round(score["recall"], 4), "precision": round(score["precision"], 4),
                "rr": round(score["rr"], 4), "first_relevant_rank": score["first_relevant_rank"],
                "retrieved": [d.metadata.get("chunk_id") for d in docs[:k]],
            })
        summary = summarize(rows, latencies)
        summary["status"] = "ok"
        summary["setup_seconds"] = round(setup_s, 2)
        summary["by_category"] = {c: {key: v for key, v in summarize(r, []).items()
                                      if not key.startswith("latency")}
                                  for c, r in sorted(by_cat.items())}
        results["modes"][mode] = summary
        print(f"  recall@{k}={summary['recall_at_k']:.3f} precision@{k}={summary['precision_at_k']:.3f} "
              f"MRR={summary['mrr']:.3f} p50={summary['latency_ms_p50']:.1f}ms")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "retrieval_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    with open(out_dir / "retrieval_per_question.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["mode", "id", "category", "recall", "precision", "rr",
                                               "first_relevant_rank", "retrieved"], lineterminator="\n")
        writer.writeheader()
        for row in per_question:
            writer.writerow({**row, "retrieved": " | ".join(str(x) for x in row["retrieved"])})
    (out_dir / "retrieval_report.md").write_text(render_report(results), encoding="utf-8")
    print(f"\nWrote {out_dir / 'retrieval_results.json'}, retrieval_per_question.csv, retrieval_report.md")
    return results


def render_report(results: dict) -> str:
    k = results["settings"]["k"]
    ds = results["dataset"]
    lines = [
        "# Retrieval benchmark results",
        "",
        "_Generated by `python compare_retrieval.py --benchmark`. Do not edit by hand; re-run the script._",
        "",
        f"- Generated: {results['generated_at']} (git `{results['git_commit']}`)",
        f"- Dataset: `{ds['path']}` ({ds['questions']} questions, {ds['answerable']} answerable "
        f"used for retrieval metrics; sha256 `{ds['sha256']}`)",
        f"- Corpus: {results['corpus']['chunks']} chunks (fingerprint `{results['corpus']['fingerprint']}`)",
        f"- k = {k} for every mode; latency measured per query after a warm-up query, "
        f"{results['settings']['repeats']} repeat(s)",
        f"- Embedding model: `{results['settings']['embedding_model']}`; reranker: "
        f"`{results['settings']['reranker_model']}`; fusion weights (dense, sparse): "
        f"{results['settings']['weights']}",
        f"- Environment: Python {results['environment']['python']} on {results['environment']['platform']}",
        "",
        f"| Mode | Recall@{k} | Precision@{k} | Hit rate@{k} | MRR | p50 latency (ms) | p95 latency (ms) |",
        "|---|---|---|---|---|---|---|",
    ]
    not_run = []
    for mode, m in results["modes"].items():
        if m.get("status") != "ok":
            not_run.append(f"- **{mode}**: not run ({m.get('reason')})")
            continue
        lines.append(
            f"| {mode} | {m['recall_at_k']:.3f} | {m['precision_at_k']:.3f} | {m['hit_rate_at_k']:.3f} | "
            f"{m['mrr']:.3f} | {m['latency_ms_p50']:.1f} | {m['latency_ms_p95']:.1f} |"
        )
    if not_run:
        lines += ["", "Modes that could not run in this environment:", *not_run]

    cats = sorted({c for m in results["modes"].values() if m.get("status") == "ok"
                   for c in m.get("by_category", {})})
    if cats:
        lines += ["", f"## Recall@{k} by question category", "",
                  "| Mode | " + " | ".join(cats) + " |", "|---|" + "---|" * len(cats)]
        for mode, m in results["modes"].items():
            if m.get("status") == "ok":
                lines.append(f"| {mode} | " + " | ".join(
                    f"{m['by_category'].get(c, {}).get('recall_at_k', 0):.3f}" for c in cats) + " |")
    lines += [
        "",
        "Precision@k is bounded by how many relevant chunks exist: most questions have one or two "
        f"relevant chunks, so even a perfect ranking scores well below 1.0 at k={k}.",
        "",
    ]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("query", nargs="*", help="a single question to compare (default mode)")
    parser.add_argument("--benchmark", action="store_true", help="run the full retrieval benchmark")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--modes", default=",".join(ALL_MODES))
    parser.add_argument("--k", type=int, default=config.RERANK_TOP_N)
    parser.add_argument("--repeats", type=int, default=3, help="timed runs per question (latency)")
    args = parser.parse_args(argv)

    config.validate_config()
    if args.benchmark:
        modes = [m.strip() for m in args.modes.split(",") if m.strip()]
        bad = [m for m in modes if m not in ALL_MODES]
        if bad:
            parser.error(f"unknown mode(s): {', '.join(bad)}")
        run_benchmark(args.dataset.resolve(), args.out.resolve(), modes, args.k, args.repeats)
        return 0
    compare_one(" ".join(args.query) or "What happens if I go over my storage quota?")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# Benchmark methodology

DocAnswer has two separate benchmarks so retrieval quality is never mixed up
with answer quality.

| Benchmark | Script | Needs | Output |
|---|---|---|---|
| Retrieval | `python compare_retrieval.py --benchmark` | Built index (`python ingest.py`); models download from Hugging Face on first run; **no API keys** | `benchmark/results/retrieval_results.json`, `retrieval_per_question.csv`, `retrieval_report.md` |
| Answers | `python evaluate_answers.py` | LLM API keys + built index | `benchmark/results/answer_results.json` |

## Dataset

[`benchmark/eval_dataset.jsonl`](../benchmark/eval_dataset.jsonl) has 34
questions about the fictional LumenVault knowledge base:

| Category | Count | What it tests |
|---|---|---|
| factual | 10 | Direct look-ups with the documents' own wording |
| paraphrase | 8 | Same facts asked in different words ("charities" vs "nonprofits") |
| keyword | 6 | Exact codes and names (`ERR_409_SYNC_CONFLICT`, `SAML 2.0`) |
| multi_passage | 5 | Answers that combine facts from several passages or files |
| unanswerable | 5 | Questions the documents cannot answer; the right response is to abstain |

Each answerable question has a `reference_answer`, `answer_must_include` key
facts, and `evidence`: `{source, contains}` pairs naming the file and a phrase
that the relevant passage contains. Evidence items sharing a `group` are
alternative locations of the same fact. Matching is by phrase, not chunk id,
so results stay valid if chunking changes. A unit test checks that every
evidence phrase exists in the knowledge base.

## Retrieval metrics

Computed over the 29 answerable questions with the same chunks, the same
index and the same `k` (default 4, the number of passages the agent sees) for
every mode:

- **Recall@k**: share of a question's required facts found in the top k.
- **Precision@k**: share of the top k chunks that contain evidence. Most
  questions have only one or two relevant chunks, so the ceiling is well below 1.
- **Hit rate@k**: questions with at least one relevant chunk in the top k.
- **MRR**: mean of 1 / rank of the first relevant chunk.
- **Latency**: per query, after one warm-up query (model loading excluded),
  repeated 3 times; mean, p50 and p95.

Modes: `bm25_basic` (original whitespace tokenizer), `bm25` (production
tokenizer), `dense`, `hybrid` (dense + BM25 with weighted RRF, de-duplicated)
and `hybrid_rerank` (hybrid candidates reranked by the cross-encoder).

A mode that can't run (for example, the dense index is missing because the
embedding model couldn't be downloaded) is recorded as `not_run` with the
reason. Nothing is estimated.

## Answer metrics

`evaluate_answers.py` runs the full agent with web search forced off and
reports answer correctness (all key facts present, a deterministic string
check), abstention accuracy, false abstentions, answers given to unanswerable
questions, citation rate and citation precision (explicit citations pointing
at an evidence file).

## Status of executed runs

| Run | Status |
|---|---|
| `bm25_basic`, `bm25` | Executed (results in `benchmark/results/`; same numbers in CI) |
| `dense`, `hybrid`, `hybrid_rerank` | Executed in the `retrieval-models` CI job ([run 48303478223](https://github.com/mirzaasadijaz/Agentic-RAG-with-LangGraph-Hybrid-Search-Reranking/actions/runs/48303478223)): Recall@4 0.931 / 1.000 / 1.000, MRR 0.839 / 0.894 / 0.908, p50 latency 14.0 / 14.6 / 184.2 ms. Full output is the run's `retrieval-benchmark` artifact. |
| Answer benchmark | Not yet executed: needs LLM API keys. |

The production tokenizer change alone raised BM25 Recall@4 from 0.776 to
0.862 and MRR from 0.626 to 0.828 on this dataset, mostly because stop words
like "what" and "does" no longer outrank the one rare keyword in a question.
BM25 still misses half of the paraphrased facts; dense retrieval closes most of
that gap and hybrid fusion closes the rest on this dataset.

## Caveats

- 34 questions on a small corpus (61 chunks) is enough to compare modes, not to
  claim production accuracy.
- The dataset was written by the same author as the knowledge base.
- Answer correctness uses key-fact string matching, which can miss correct
  answers phrased differently.

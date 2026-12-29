# DocAnswer — Intelligent Document Assistant

[![CI](https://github.com/mirzaasadijaz/Agentic-RAG-with-LangGraph-Hybrid-Search-Reranking/actions/workflows/ci.yml/badge.svg)](https://github.com/mirzaasadijaz/Agentic-RAG-with-LangGraph-Hybrid-Search-Reranking/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![LangGraph](https://img.shields.io/badge/LangGraph-1.x-purple)
![UI](https://img.shields.io/badge/UI-Streamlit-FF4B4B)

DocAnswer answers questions about a company's documents (policies, product
guides, pricing, support procedures) and shows exactly where each answer came
from. When the documents don't contain the answer, it says so instead of
guessing.

Under the hood it is an **agentic RAG** pipeline built with LangGraph: it
resolves follow-up questions, retrieves with **hybrid search** (dense
embeddings + BM25) and **cross-encoder reranking**, grades what it found,
rewrites the query when retrieval is weak, checks its own answer for
grounding, and abstains when it can't support an answer.

> The bundled knowledge base describes **LumenVault**, a **fictional**
> cloud-storage company invented for this demo. No real company data is used.

## Business problem

Teams keep answers in scattered documents: a pricing page, a support runbook,
an HR handbook, a product guide. Staff and customers waste time searching, and
generic chatbots answer confidently even when they are wrong. A useful
internal assistant has to:

- answer from the organisation's own documents, not from the model's memory;
- cite the file and page or section behind every claim, so answers can be checked;
- say "I couldn't find that" when the documents are silent;
- keep private documents private (no silent calls to external search);
- resist documents or users that try to hijack it with injected instructions.

## Implemented solution

| Need | How DocAnswer handles it |
|---|---|
| Find the right passage for paraphrased *and* exact-keyword questions | Hybrid retrieval: Chroma dense vectors + BM25, fused with weighted Reciprocal Rank Fusion, de-duplicated, then reranked by a local cross-encoder |
| Trustworthy answers | Every answer cites passages as `[S1]`, `[S2]` with file, page (PDF) or section (Markdown); invented citation ids are stripped |
| No guessing | Relevance grading, a hallucination check, bounded query rewriting, and an explicit abstain step that replies *"I couldn't find that in the available documents."* |
| Private by default | Web-search fallback is **off** unless `WEB_SEARCH_ENABLED=true`; when on, web results are labelled `[W1]`, badged "External web" in the UI, and the answer carries a note |
| Prompt-injection risk | Retrieved text is wrapped in delimited `<passage>` elements, tag-like text inside documents is neutralised, every prompt marks passages as untrusted data, and suspicious passages are logged |
| Reliability | Provider timeouts and bounded retries, graceful fallbacks for every LLM call, friendly error messages, a per-request time budget, and a hard step limit on the graph |
| Public demo safety | Per-client and global rate limits, input length limits, uploads disabled in `PUBLIC_DEMO` mode, secrets redacted from logs |

## Demo and screenshots

A live demo link will be added once a deployment has been verified.

<img src="docs/screenshots/landing_mobile.png" alt="DocAnswer start screen on a phone, with example questions" width="320">

*Start screen (mobile layout) with example questions for the fictional
knowledge base. Captured with `PUBLIC_DEMO=true`.*

Screenshots of answered questions need real LLM API keys and are not included
yet. To capture them, run the app with keys (see [Running locally](#running-locally))
and ask one of the example questions.

## Key features

- **Agentic control flow** (LangGraph): contextualise → route → retrieve →
  grade → generate → self-check, with query rewriting and abstention.
- **Hybrid retrieval**: local `BAAI/bge-small-en-v1.5` embeddings in Chroma +
  BM25 with a case-, punctuation- and stop-word-aware tokenizer that keeps
  error codes like `ERR_507_QUOTA_EXCEEDED` intact.
- **Local reranking**: FlashRank `ms-marco-MiniLM-L-12-v2` cross-encoder (ONNX,
  no API key).
- **Citations**: consistent chunk metadata (`source`, `page`, `section`,
  `chunk_id`, `origin`) with stable ids, so citations survive re-indexing.
- **Conversation history**: follow-ups such as *"and on Enterprise?"* are
  rewritten into standalone questions using the last few turns.
- **HTTP API**: the same agent over FastAPI, with an API key, rate limits,
  citations in the response and progress as Server-Sent Events.
- **Web pages as documents** (opt-in): add a public page, or a small same-site
  crawl, and get answers that link back to it.
- **Configurable everything**: top-k, fusion weights, rerank on/off, retries,
  timeouts, limits — all from environment variables, validated at startup.
- **Structured logging**: text or JSON lines with secret redaction.
- **Reproducible benchmark**: 34-question evaluation set, retrieval metrics
  per mode, machine-readable results.
- **Docker-ready**: CPU-only PyTorch, non-root user, health check, secrets
  never baked into the image.

## Architecture diagram

```mermaid
flowchart LR
    U[User] --> UI[Streamlit UI<br/>rate limits, input checks]
    P[Other programs] --> API[FastAPI<br/>API key, rate limits]
    UI --> G[LangGraph agent]
    API --> G
    G --> R[Hybrid retriever]
    R --> D[(Chroma<br/>dense vectors)]
    R --> B[BM25<br/>in-memory]
    R --> X[FlashRank<br/>cross-encoder]
    G --> L1[Grading LLM<br/>Groq by default]
    G --> L2[Generation LLM<br/>Gemini by default]
    G -. optional, off by default .-> W[Tavily web search]
    I[ingest.py] --> D
    K[data/sample_docs<br/>MD + PDF] --> I
    K --> B
```

## Retrieval workflow

```mermaid
flowchart TD
    S([Question]) --> C[contextualize<br/>resolve follow-ups]
    C --> RT{route}
    RT -->|small talk| CH[chitchat] --> E([Answer])
    RT -->|documents| RV[retrieve<br/>hybrid + dedup + rerank]
    RT -->|web, if enabled| WS[web_search]
    RV --> GD[grade_documents]
    GD -->|relevant| GEN[generate<br/>cited answer]
    GD -->|none, retries left| TQ[transform_query] --> RV
    GD -->|none, retries used, web on| WS
    GD -->|none, retries used, web off| AB[abstain]
    WS -->|results| GEN
    WS -->|no results| AB
    GEN -->|grounded and on-topic| E
    GEN -->|ungrounded or off-topic, retries left| TQ
    GEN -->|still ungrounded| AB
    AB --> E
```

Every loop increments `retry_count` and is capped by `MAX_RETRIES`;
LangGraph's `recursion_limit` is a second guard. The rendered graph exported
from the code is in [`graph_diagram.png`](graph_diagram.png).

## Benchmark results

The benchmark ([`benchmark/eval_dataset.jsonl`](benchmark/eval_dataset.jsonl))
has 34 questions: 10 factual, 8 paraphrased, 6 exact-keyword, 5 multi-passage
and 5 unanswerable, each with a reference answer and evidence passages.
Methodology and caveats: [`docs/BENCHMARK.md`](docs/BENCHMARK.md).

Results from the `retrieval-models` GitHub Actions job ([run 48303478223](https://github.com/mirzaasadijaz/Agentic-RAG-with-LangGraph-Hybrid-Search-Reranking/actions/runs/48303478223),
commit `ef4d187`, Python 3.12, CPU runner; k = 4, 29 answerable questions,
same 61 chunks for every mode). The full JSON/CSV/Markdown output is the
run's `retrieval-benchmark` artifact.

| Mode | Recall@4 | Precision@4 | MRR | p50 latency |
|---|---|---|---|---|
| BM25, original whitespace tokenizer | 0.776 | 0.241 | 0.626 | 0.2 ms |
| BM25, improved tokenizer | 0.862 | 0.276 | 0.828 | 0.1 ms |
| Dense only (`bge-small-en-v1.5`) | 0.931 | 0.293 | 0.839 | 14.0 ms |
| Hybrid (dense + BM25, RRF) | 1.000 | 0.302 | 0.894 | 14.6 ms |
| **Hybrid + rerank (production)** | **1.000** | **0.328** | **0.908** | 184.2 ms |

Hybrid retrieval found every required fact in the top 4 for all 29 answerable
questions; reranking then pushed the relevant passage higher (MRR 0.894 →
0.908) at the cost of about 170 ms of CPU time per query. The corpus is small,
so treat these as a comparison between modes rather than a production
accuracy claim (see [`docs/BENCHMARK.md`](docs/BENCHMARK.md)).

Answer-level metrics (correctness, citation precision, abstention) come from
`python evaluate_answers.py`, which needs LLM API keys and has not been run yet.

## Technology stack

| Layer | Choice |
|---|---|
| Orchestration | LangGraph 1.x, LangChain 1.x |
| LLMs | Groq (grading role) and Google Gemini (generation role), swappable via `.env` |
| Embeddings | `sentence-transformers` `BAAI/bge-small-en-v1.5`, run locally |
| Vector store | Chroma (embedded, persisted to disk) |
| Sparse retrieval | `rank_bm25` via LangChain `BM25Retriever` |
| Reranker | FlashRank `ms-marco-MiniLM-L-12-v2` (ONNX) |
| Web fallback | Tavily (optional) |
| UI | Streamlit |
| HTTP API | FastAPI, Uvicorn |
| Web page ingestion | urllib3, Beautiful Soup (optional) |
| Testing / CI | pytest, Streamlit AppTest, GitHub Actions |
| Packaging | Docker, Docker Compose |

## Repository structure

```
├── app.py                     # Streamlit UI (DocAnswer)
├── api.py                     # HTTP API (FastAPI)
├── ingest.py                  # builds the Chroma index (safe to re-run)
├── compare_retrieval.py       # single-query comparison + retrieval benchmark
├── evaluate_answers.py        # answer-level benchmark (needs API keys)
├── visualize_graph.py         # exports graph_diagram.mmd / .png
├── src/
│   ├── config.py              # every setting, env parsing, startup validation
│   ├── state.py               # GraphState + initial_state()
│   ├── graph.py               # wires nodes into the StateGraph
│   ├── nodes.py               # nodes, routing, citations, fallbacks
│   ├── retrieval.py           # loading, chunk metadata, hybrid search, rerank, index status
│   ├── ingestion.py           # adding documents at runtime: checks, rollback, re-index
│   ├── webpages.py            # fetching public web pages safely
│   ├── guardrails.py          # input validation, passage delimiting, injection heuristics
│   ├── prompts.py             # prompt templates
│   ├── chains.py              # LCEL chains
│   ├── schemas.py             # structured-output schemas
│   ├── llm.py                 # provider factory with timeouts/retries
│   ├── tools.py               # Tavily web search (opt-in)
│   ├── evaluation.py          # benchmark metrics
│   ├── logging_utils.py       # structured logging + secret redaction
│   └── ratelimit.py           # sliding-window rate limiter
├── data/
│   ├── sample_docs/           # fictional LumenVault knowledge base (5 MD + 1 PDF)
│   └── pdf_source/            # Markdown source of the sample PDF
├── scripts/build_sample_pdf.py
├── benchmark/
│   ├── eval_dataset.jsonl     # 34 evaluation questions
│   └── results/               # generated results (JSON, CSV, Markdown)
├── tests/                     # unit tests + tests/integration (opt-in)
├── docs/                      # benchmark methodology, deployment guide, screenshots
├── .streamlit/config.toml
├── Dockerfile, docker-compose.yml, .dockerignore
├── .github/workflows/ci.yml
├── requirements.txt, requirements-dev.txt, pytest.ini
└── .env.example
```

## Installation

Requires Python 3.12 (3.13 also works for the test suite).

```bash
git clone https://github.com/mirzaasadijaz/Agentic-RAG-with-LangGraph-Hybrid-Search-Reranking.git
cd Agentic-RAG-with-LangGraph-Hybrid-Search-Reranking
python -m venv .venv && source .venv/bin/activate
# Optional, avoids multi-GB CUDA wheels on Linux:
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
```

## Environment configuration

```bash
cp .env.example .env    # then add your keys
```

| Variable | Required | Purpose |
|---|---|---|
| `GROQ_API_KEY` | Yes (default grading provider) | Routing, grading, rewriting ([console.groq.com](https://console.groq.com)) |
| `GOOGLE_API_KEY` | Yes (default generation provider) | Final answers ([aistudio.google.com](https://aistudio.google.com/apikey)) |
| `WEB_SEARCH_ENABLED` | No, default `false` | Opt in to the external web fallback |
| `TAVILY_API_KEY` | Only if web search is enabled | Web fallback ([tavily.com](https://tavily.com)) |
| `HF_TOKEN` | No | Gated or rate-limited Hugging Face downloads |
| `PUBLIC_DEMO` | No, default `false` | Disables uploads and hides internal errors |
| `DENSE_K`, `SPARSE_K`, `DENSE_WEIGHT`, `SPARSE_WEIGHT`, `RERANK_TOP_N`, `RERANK_ENABLED` | No | Retrieval tuning |
| `MAX_RETRIES`, `LLM_TIMEOUT_SECONDS`, `REQUEST_TIMEOUT_SECONDS` | No | Reliability bounds |
| `RATE_LIMIT_PER_MINUTE`, `GLOBAL_RATE_LIMIT_PER_MINUTE`, `MAX_QUESTION_CHARS` | No | Demo protections |
| `DOCANSWER_API_KEY`, `API_ALLOWED_ORIGINS` | Key needed to add documents over the API | HTTP API access |
| `ENABLE_URL_INGEST`, `CRAWL_MAX_PAGES` | No, default `false` / `10` | Adding public web pages by URL |
| `LOG_LEVEL`, `LOG_FORMAT` (`text`/`json`) | No | Logging |

All variables are listed with defaults in [`.env.example`](.env.example).
Invalid values (for example `DENSE_K=abc` or `CHUNK_OVERLAP` ≥ `CHUNK_SIZE`)
are reported together at startup; missing or placeholder API keys produce a
clear message without echoing any secret.

## Running locally

```bash
python ingest.py          # build the index (downloads the embedding model on first run)
streamlit run app.py      # open http://localhost:8501
```

Other commands:

```bash
python compare_retrieval.py "What happens if I go over my storage quota?"   # hybrid vs reranked
python compare_retrieval.py --benchmark                                     # full retrieval benchmark
python evaluate_answers.py                                                  # answer benchmark (API keys)
python scripts/build_sample_pdf.py                                          # rebuild the sample PDF
```

To use your own documents, point `DATA_DIR` at a folder of `.pdf`, `.md`,
`.txt`, `.docx` or `.csv` files and re-run `python ingest.py`. Keep private
documents outside the repository (`data/private/` is git-ignored).

## HTTP API

```bash
export DOCANSWER_API_KEY=$(python -c "import secrets; print(secrets.token_urlsafe(32))")
uvicorn api:app --port 8000        # interactive docs at http://localhost:8000/docs

curl http://localhost:8000/api/chat -H "X-API-Key: $DOCANSWER_API_KEY" \
  -H "Content-Type: application/json" -d '{"question": "How much does the Business plan cost?"}'
```

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Index state and enabled features (no key needed) |
| GET | `/api/sources` | Indexed documents with chunk counts |
| POST | `/api/chat` | `{question, history}` in; `{answer, answer_type, citations, used_web, retries}` out |
| POST | `/api/chat/stream` | Same input; `step`, `answer` or `error`, and `done` events |
| POST | `/api/ingest/documents` | Multipart `files`; `?overwrite=true` replaces files with the same name |
| POST | `/api/ingest/url` | `{url, crawl, max_pages}`; needs `ENABLE_URL_INGEST=true` |

- The server stores no conversations: send earlier turns as
  `history: [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]`.
- The stream reports agent steps live but sends the answer in one piece, because
  the answer is checked against the sources before anyone sees it.
- Without `DOCANSWER_API_KEY`, chat works without a key and adding documents is
  disabled. Set a key before exposing the port.
- The API and the UI are separate processes. After one of them adds documents,
  restart the other so that it loads the new index.

## Docker instructions

```bash
cp .env.example .env
docker compose build
docker compose run --rm docanswer ingest.py   # build the index once
docker compose up                             # http://localhost:8502
```

- The index and model caches live in named volumes and survive restarts
  (`docker compose down -v` wipes them).
- `./data` is mounted read-only, so in-app uploads are disabled in Compose.
- `AUTO_INGEST=true` builds the index on first start instead of the manual step.
- The image runs as a non-root user and has a health check on `/_stcore/health`.
- `docker compose --profile api up` also starts the HTTP API on
  `http://localhost:8000` (this machine only).
- GPU build: `docker compose build --build-arg TORCH_INDEX_URL=https://pypi.org/simple`.

Public demo deployment options are in [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md).

## Testing

```bash
python -m pytest                       # unit tests: offline, no API keys, about 5 s
RUN_MODEL_TESTS=1 python -m pytest -m models        # real embedding + reranker models
RUN_LIVE_TESTS=1 RUN_MODEL_TESTS=1 python -m pytest -m integration   # real LLM calls (costs credits)
```

Unit tests cover configuration validation, document loading and metadata,
BM25 tokenisation, hybrid fusion and de-duplication, index rebuild and
staleness detection, reranker wiring, prompt-variable wiring (the class of bug
that previously disabled the router and rewriter), every graph path
(answer, rewrite loops, abstention, web fallback labelling, provider failures,
follow-ups), citation parsing, guardrails, rate limiting, log redaction,
benchmark metrics and dataset integrity, the Streamlit UI via `AppTest`, the
HTTP API (access, limits, errors, streaming), upload checks and rollback, and
web page fetching (private addresses, redirects, DNS rebinding, size limits).

GitHub Actions runs three jobs: offline unit tests plus a BM25 benchmark smoke
test; real-model tests plus the full retrieval benchmark (results uploaded as
an artifact); and a Docker build with an import/graph smoke test.

## Limitations

- Answer quality depends on the hosted LLMs; graders are themselves LLM calls
  and can be wrong. If a grader call fails, the hallucination check fails open
  (the answer is kept) and this is logged.
- Prompt-injection defences reduce risk but cannot eliminate it.
- BM25 is rebuilt in memory at every start, which is fine for hundreds of
  documents but not for very large corpora.
- Rate limits are per process; multiple replicas need a shared store (e.g. Redis).
  Behind a reverse proxy, per-client limits may see the proxy's IP.
- Answer-level metrics (correctness, citation precision, abstention) have not
  been executed yet; they need LLM API keys.
- Scanned PDFs need OCR before indexing.
- Adding documents re-indexes the whole collection, and questions asked during
  a rebuild can fail with "temporarily unavailable".
- Web page ingestion reads static HTML only (no JavaScript), connects directly
  rather than through an HTTP proxy, and doesn't read `robots.txt`: add only
  sites you may copy.

## Security considerations

- API keys come only from the environment (`.env` is git- and docker-ignored);
  they are never logged, and log output redacts anything shaped like a key.
- User input is normalised, stripped of control characters and length-limited;
  each request has a time budget and each LLM call has a timeout.
- Retrieved documents are treated as untrusted data (see
  [`src/guardrails.py`](src/guardrails.py)).
- `PUBLIC_DEMO=true` disables uploads (which would otherwise let visitors add
  documents to the shared index) and hides internal error details.
- Uploads are checked for type, size and readable text before anything is
  written, and a failed batch leaves the knowledge base files unchanged.
- Web page ingestion is opt-in. It connects only to public addresses it has
  checked, and checks every redirect again (see [`src/webpages.py`](src/webpages.py)).
- Web search is opt-in, so questions are never sent to a third party by default.
- Chroma runs embedded (no network server). Current `chromadb` advisories
  (CVE-2026-45829, -45830, -45831, -45833) affect the Chroma HTTP server, which
  this project does not run; do not expose a Chroma server publicly.
- PyMuPDF is AGPL-3.0 licensed; check that this suits your distribution model.
- The original sample PDF (a commercial maths textbook) was removed from the
  working tree but remains in Git history.

## Related project

[`advanced-rag-chatbot`](https://github.com/mirzaasadijaz/advanced-rag-chatbot)
is an earlier project by the same author. Its HTTP API, web page ingestion and
source listing were adapted for DocAnswer, which is the maintained successor.

## License

No license file has been added yet, so all rights are reserved by default.
Add a `LICENSE` file (for example MIT) if you want others to reuse the code.

## Author and contact

**Asad Ijaz** — GitHub: [@mirzaasadijaz](https://github.com/mirzaasadijaz)

Available for RAG, LLM application and AI automation projects; reach out
through GitHub.

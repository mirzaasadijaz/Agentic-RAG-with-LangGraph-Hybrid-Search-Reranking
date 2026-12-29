# Deployment guide

## 1. Local development

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # optional on Linux
pip install -r requirements-dev.txt
cp .env.example .env       # add GROQ_API_KEY and GOOGLE_API_KEY
python ingest.py
streamlit run app.py       # http://localhost:8501
python -m pytest           # offline unit tests
```

## 2. Docker

```bash
cp .env.example .env
docker compose build
docker compose run --rm docanswer ingest.py
docker compose up -d       # http://localhost:8502
docker compose logs -f
```

Without Compose:

```bash
docker build -t docanswer .
docker run -d -p 8502:8501 --env-file .env -e AUTO_INGEST=true \
  -v docanswer-db:/app/chroma_db -v docanswer-models:/app/.cache docanswer
```

The container needs about 2 GB of RAM (embedding model + reranker + Python).

### HTTP API

```bash
docker compose run --rm docanswer ingest.py     # the index must exist first
docker compose --profile api up -d              # http://localhost:8000/docs
```

Set `DOCANSWER_API_KEY` in `.env` first. Compose publishes the port on this
machine only; put an HTTPS reverse proxy in front before opening it to others,
because the key travels in a request header. Behind a proxy, start Uvicorn with
`--proxy-headers --forwarded-allow-ips <proxy address>`, so that rate limits
apply per client instead of to the proxy.

## 3. Public demonstration deployment

Use the fictional sample knowledge base only. Recommended `.env` for a public demo:

```env
PUBLIC_DEMO=true            # uploads off, internal errors hidden
WEB_SEARCH_ENABLED=false
AUTO_INGEST=true            # build the index on first start
RATE_LIMIT_PER_MINUTE=5
GLOBAL_RATE_LIMIT_PER_MINUTE=30
MAX_QUESTION_CHARS=500
LOG_FORMAT=json
```

Checklist before sharing a link:

1. Use dedicated API keys for the demo with spending limits set at the provider.
2. Store keys as the host's secrets, never in the image or repository.
3. Keep `DATA_DIR` pointing at `data/sample_docs`; never mount private documents.
4. Persist `/app/chroma_db` and `/app/.cache` (or accept a rebuild on each cold start).
5. Run a single replica (rate limits are in-process) or add a shared limiter.
6. If behind a reverse proxy, also rate-limit at the proxy, because the app may
   only see the proxy's IP address.
7. Open the site, ask the example questions and an unanswerable question, and
   confirm citations and the abstention message before adding the link to the README.

Hosts that run a Dockerfile directly (for example Hugging Face Spaces with the
Docker SDK, Render, Railway, Fly.io or Google Cloud Run) work with this image:
expose port 8501 and set the variables above. Check each host's current free-tier
limits and pricing before deploying; nothing in this repository deploys
automatically.

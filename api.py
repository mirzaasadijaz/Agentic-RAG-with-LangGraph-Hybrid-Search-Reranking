"""
DocAnswer HTTP API: the same agent as the Streamlit UI (app.py), for other
programs and websites. Based on the FastAPI backend of the
`advanced-rag-chatbot` project (same author), adapted to DocAnswer's agent,
citations and limits.

    uvicorn api:app --port 8000        # interactive docs at /docs

GET  /api/health            status, no key needed
GET  /api/sources           indexed documents and chunk counts
POST /api/chat              question in, checked answer with citations out
POST /api/chat/stream       the same, with progress as Server-Sent Events
POST /api/ingest/documents  upload files        (needs DOCANSWER_API_KEY)
POST /api/ingest/url        add public web pages (also needs ENABLE_URL_INGEST)

The server keeps no conversations. A client sends the earlier turns with each
question, so one caller can never read another caller's chat.
"""
import hmac
import json
import time
from contextlib import asynccontextmanager
from typing import List, Literal, Optional

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from src import config
from src.graph import RequestTimeout, build_graph, run_agent
from src.guardrails import InvalidQuestion, clean_question
from src.ingestion import FileExists, IngestError, add_files, add_web_pages, list_sources, prepare_index
from src.logging_utils import get_logger, log_event
from src.ratelimit import SlidingWindowRateLimiter
from src.retrieval import index_status
from src.webpages import WebPageError

logger = get_logger("api")

PUBLIC_PATHS = {"/api/health", "/docs", "/openapi.json"}
UPLOAD_PATH = "/api/ingest/documents"
MAX_JSON_BYTES = 256 * 1024
UNEXPECTED_ERROR = "Something went wrong while answering. Please try again in a moment."


# ------------------------------------------------------------------ schemas


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=10_000)


class ChatRequest(BaseModel):
    question: str
    history: List[Turn] = Field(default=[], max_length=50, description="Earlier turns, oldest first.")


class Citation(BaseModel):
    id: str
    source: str
    page: Optional[int] = None
    section: Optional[str] = None
    origin: str = "internal"
    url: Optional[str] = None
    title: Optional[str] = None
    snippet: str = ""
    explicit: bool = Field(True, description="False when the answer cited nothing and this passage was only consulted.")


class ChatResponse(BaseModel):
    answer: str
    answer_type: Literal["answer", "abstain", "chitchat", "error"]
    citations: List[Citation] = []
    used_web: bool = False
    retries: int = 0


class UrlRequest(BaseModel):
    url: str = Field(max_length=2000)
    crawl: bool = False
    max_pages: Optional[int] = Field(None, ge=1, le=25)


class IngestResponse(BaseModel):
    files: List[str]
    replaced: List[str]
    chunks: int = Field(description="Total chunks in the index afterwards.")


class Source(BaseModel):
    source: str
    url: Optional[str] = None
    chunks: int


class Health(BaseModel):
    status: Literal["ok", "index_missing"]
    index: str
    uploads_enabled: bool
    url_ingest_enabled: bool
    web_search_enabled: bool


# --------------------------------------------------- key and body-size checks


class BodyTooLarge(Exception):
    pass


class ApiGuard:
    """
    Checks the API key and the body size before the body is read. FastAPI
    dependencies run only after an upload has been received in full, which is
    too late for both. Every path needs the key unless listed in PUBLIC_PATHS.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = dict(scope["headers"])
        path = scope["path"]

        if config.API_KEY and path not in PUBLIC_PATHS:
            sent = headers.get(b"x-api-key", b"")
            if not sent and headers.get(b"authorization", b"")[:7].lower() == b"bearer ":
                sent = headers[b"authorization"][7:].strip()
            if not hmac.compare_digest(sent, config.API_KEY.encode()):
                return await JSONResponse({"detail": "Missing or wrong API key."}, 401)(scope, receive, send)

        limit = MAX_JSON_BYTES
        if path == UPLOAD_PATH and config.API_KEY and config.ENABLE_UPLOADS:
            limit = (config.MAX_UPLOAD_MB * config.MAX_UPLOAD_FILES + 1) * 1024 * 1024
        too_large = JSONResponse({"detail": "The request is too large."}, 413)
        length = headers.get(b"content-length", b"0")
        if not length.isdigit() or int(length) > limit:
            return await too_large(scope, receive, send)

        received, started = 0, False

        async def counted_receive():
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > limit:  # sent without a (correct) Content-Length
                raise BodyTooLarge()
            return message

        async def tracked_send(message):
            nonlocal started
            if received > limit and not started:
                return  # FastAPI's own "bad body" reply; the 413 below replaces it
            started = True
            await send(message)

        try:
            await self.app(scope, counted_receive, tracked_send)
        except BodyTooLarge:
            if started:
                raise
        if received > limit and not started:
            await too_large(scope, receive, send)


# ---------------------------------------------------------------------- app


@asynccontextmanager
async def lifespan(app: FastAPI):
    config.validate_config(require_api_keys=True)
    log_event(logger, "api started", **config.public_settings())
    if not config.API_KEY:
        logger.warning("DOCANSWER_API_KEY is not set: chat is open to anyone who can reach this port, "
                       "and adding documents is disabled")
    prepare_index()
    app.state.graph = build_graph()
    app.state.client_limiter = SlidingWindowRateLimiter(config.RATE_LIMIT_PER_MINUTE, 60)
    app.state.global_limiter = SlidingWindowRateLimiter(config.GLOBAL_RATE_LIMIT_PER_MINUTE, 60)
    yield


app = FastAPI(title="DocAnswer API", version="1.0.0", lifespan=lifespan, redoc_url=None)
app.add_middleware(ApiGuard)
if config.API_ALLOWED_ORIGINS:  # added last, so it also answers preflight requests
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.API_ALLOWED_ORIGINS,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-API-Key", "Authorization"],
    )


def rate_limit(request: Request):
    client = request.client.host if request.client else "unknown"
    for limiter, key in ((request.app.state.client_limiter, client), (request.app.state.global_limiter, "global")):
        allowed, wait = limiter.check(key)
        if not allowed:
            raise HTTPException(429, "Too many requests. Please try again shortly.",
                                headers={"Retry-After": str(int(wait) + 1)})


def writes_allowed():
    if not config.ENABLE_UPLOADS:
        raise HTTPException(403, "Adding documents is disabled on this server.")
    if not config.API_KEY:
        raise HTTPException(403, "Set DOCANSWER_API_KEY on the server to allow adding documents.")


def _question(payload: ChatRequest) -> str:
    try:
        return clean_question(payload.question)
    except InvalidQuestion as e:
        raise HTTPException(422, str(e)) from None


def _run(request: Request, payload: ChatRequest, question: str):
    """Yield each node name, then the final ChatResponse."""
    final, start = {}, time.monotonic()
    history = [t.model_dump() for t in payload.history]
    deadline = start + config.REQUEST_TIMEOUT_SECONDS
    for node, update in run_agent(request.app.state.graph, question, history, deadline):
        final.update(update)
        yield node
    log_event(logger, "question answered", answer_type=final.get("answer_type"),
              retries=final.get("retry_count", 0), seconds=round(time.monotonic() - start, 2))
    yield ChatResponse(
        answer=final.get("generation") or "",
        answer_type=final.get("answer_type") or "error",
        citations=final.get("citations") or [],
        used_web=bool(final.get("used_web")),
        retries=final.get("retry_count", 0),
    )


def _failure(e: Exception) -> tuple:
    """(status, message) that never includes internal details."""
    if isinstance(e, RequestTimeout):
        return 504, "That took too long, so it was stopped. Please try a simpler question."
    logger.error("agent run failed: %s", type(e).__name__)
    logger.debug("agent failure detail", exc_info=True)
    return 500, UNEXPECTED_ERROR


# ---------------------------------------------------------------- endpoints


@app.get("/api/health", response_model=Health)
def health():
    state = index_status()["state"]
    return Health(
        status="index_missing" if state == "missing" else "ok",
        index=state,
        uploads_enabled=config.ENABLE_UPLOADS and bool(config.API_KEY),
        url_ingest_enabled=config.ENABLE_URL_INGEST and config.ENABLE_UPLOADS and bool(config.API_KEY),
        web_search_enabled=config.WEB_SEARCH_ENABLED,
    )


@app.get("/api/sources", response_model=List[Source])
def sources():
    return [Source(source=s, url=u, chunks=n) for s, u, n in list_sources()]


@app.post("/api/chat", response_model=ChatResponse, dependencies=[Depends(rate_limit)])
def chat(payload: ChatRequest, request: Request):
    question = _question(payload)
    try:
        *_, result = _run(request, payload, question)
    except Exception as e:
        status, message = _failure(e)
        raise HTTPException(status, message) from None
    if result.answer_type == "error":
        raise HTTPException(503, result.answer or UNEXPECTED_ERROR)
    return result


@app.post("/api/chat/stream", dependencies=[Depends(rate_limit)])
def chat_stream(payload: ChatRequest, request: Request):
    """
    Events: `step` for each finished agent step, then `answer` (same shape as
    /api/chat) or `error`, then `done`. The answer arrives in one piece because
    DocAnswer checks it against the sources first; streaming it word by word
    would show text that the check may still reject.
    """
    question = _question(payload)

    def event(name: str, data: dict) -> str:
        return f"event: {name}\ndata: {json.dumps(data)}\n\n"

    def events():
        try:
            for item in _run(request, payload, question):
                if isinstance(item, str):
                    yield event("step", {"node": item})
                elif item.answer_type == "error":
                    yield event("error", {"message": item.answer or UNEXPECTED_ERROR})
                else:
                    yield event("answer", item.model_dump())
        except Exception as e:
            yield event("error", {"message": _failure(e)[1]})
        yield event("done", {})

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def _ingest(add) -> IngestResponse:
    try:
        result = add()
    except FileExists as e:
        raise HTTPException(409, f"{e} Send overwrite=true to replace.") from None
    except (IngestError, WebPageError) as e:
        raise HTTPException(422, str(e)) from None
    except Exception as e:
        logger.error("indexing failed: %s", type(e).__name__)
        logger.debug("indexing failure detail", exc_info=True)
        raise HTTPException(500, "Indexing failed, so nothing was added. Check the server logs.") from None
    return IngestResponse(**result._asdict())


@app.post(UPLOAD_PATH, response_model=IngestResponse, dependencies=[Depends(rate_limit), Depends(writes_allowed)])
def ingest_documents(files: List[UploadFile] = File(...), overwrite: bool = False):
    return _ingest(lambda: add_files(((f.filename, f.file.read()) for f in files), overwrite=overwrite))


@app.post("/api/ingest/url", response_model=IngestResponse, dependencies=[Depends(rate_limit), Depends(writes_allowed)])
def ingest_url(payload: UrlRequest):
    if not config.ENABLE_URL_INGEST:
        raise HTTPException(403, "Adding web pages is disabled. Set ENABLE_URL_INGEST=true to allow it.")
    return _ingest(lambda: add_web_pages(payload.url, crawl=payload.crawl, max_pages=payload.max_pages))

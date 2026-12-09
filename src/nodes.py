"""
Every node and conditional-edge function in the graph.

Regular nodes (contextualize, retrieve, grade_documents, generate, chitchat,
transform_query, web_search, abstain) take the state and return a partial
state update.

Conditional-edge functions (route_question, decide_to_generate,
decide_after_web_search, grade_generation_v_documents_and_question) take the
state and return a plain string naming the next node - they cannot update
state themselves, which is why `retry_count` is only ever incremented inside
transform_query.

Failure handling, in one place:
- Structured-output calls (router, graders) can fail when a small model
  misbehaves (for example Groq "tool_use_failed"). Those calls go through
  `safe_invoke`, which falls back to a safe default so a single bad response
  never kills the whole run.
- Retrieval or generation failures set `error` and end the run with a clear
  "temporarily unavailable" answer instead of an exception.
- When nothing relevant is found after MAX_RETRIES rewrites (and web search
  is disabled or empty), the `abstain` node answers with prompts.NO_ANSWER
  rather than letting the model guess.
"""
import re
from types import SimpleNamespace

from langchain_core.documents import Document

from . import chains, config, prompts
from .guardrails import assign_passage_ids, format_passages, looks_like_injection, neutralize
from .logging_utils import get_logger, log_event
from .retrieval import get_retriever, load_kb_description
from .state import GraphState
from .tools import get_web_search_tool

logger = get_logger(__name__)

SERVICE_UNAVAILABLE = (
    "Sorry, the assistant is temporarily unavailable. Please try again in a moment."
)
WEB_NOTE = (
    "_Note: this answer uses external web search results, not the internal documents. "
    "Verify it before relying on it._"
)


def format_docs(docs) -> str:
    """Delimited, id-tagged passages (see src/guardrails.py)."""
    return format_passages(docs)


def safe_invoke(chain, inputs: dict, default, label: str = "llm call"):
    """Run a chain; return `default` if the model call fails or misbehaves."""
    try:
        result = chain.invoke(inputs)
        if result is None:
            raise ValueError("model returned no parseable output")
        return result
    except Exception as e:
        logger.warning("%s failed, using default: %s", label, type(e).__name__)
        logger.debug("%s failure detail: %s", label, e)
        return default


def is_abstention(text: str) -> bool:
    t = " ".join((text or "").lower().split())
    return prompts.NO_ANSWER.lower().rstrip(".") in t or t.startswith("i couldn't find")


# Fallback results, shaped like the structured outputs the chains return.
_NOT_RELEVANT = SimpleNamespace(binary_score="no")
_GROUNDED = SimpleNamespace(binary_score="yes")   # fail open, but logged
_ANSWERS = SimpleNamespace(binary_score="yes")
_DEFAULT_ROUTE = SimpleNamespace(datasource="vectorstore")

_CITATION_RE = re.compile(r"\[((?:[SW]\d+)(?:\s*,\s*[SW]\d+)*)\]")


def _history_text(history) -> str:
    turns = history[-config.HISTORY_TURNS * 2:] if config.HISTORY_TURNS else []
    lines = []
    for t in turns:
        role = "User" if t.get("role") == "user" else "Assistant"
        content = " ".join(str(t.get("content", "")).split())[:500]
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


def _citation(pid: str, doc: Document, explicit: bool) -> dict:
    meta = doc.metadata or {}
    text = " ".join(doc.page_content.split())
    return {
        "id": pid,
        "source": meta.get("source", "unknown"),
        "page": meta.get("page"),
        "section": meta.get("section"),
        "origin": meta.get("origin", "internal"),
        "url": meta.get("url"),
        "title": meta.get("title"),
        "snippet": text[:400] + ("…" if len(text) > 400 else ""),
        "explicit": explicit,
    }


def extract_citations(answer: str, docs) -> tuple:
    """
    Parse [S1]/[W2] markers. Returns (cleaned_answer, citations). Markers that
    point at no passage are removed from the answer (a model inventing a
    citation must not look like a real source). If the answer cites nothing,
    every passage it was given is listed as consulted (explicit=False).
    """
    by_id = dict(assign_passage_ids(docs))
    cited = []

    def _fix(match):
        ids = [i.strip() for i in match.group(1).split(",")]
        valid = [i for i in ids if i in by_id]
        for i in valid:
            if i not in cited:
                cited.append(i)
        return f"[{', '.join(valid)}]" if valid else ""

    cleaned = _CITATION_RE.sub(_fix, answer or "")
    cleaned = re.sub(r"[ \t]+([.,;:])", r"\1", cleaned).strip()
    if cited:
        return cleaned, [_citation(i, by_id[i], True) for i in cited]
    return cleaned, [_citation(i, d, False) for i, d in by_id.items()]


# --------------------------------------------------------------------------- nodes


def contextualize(state: GraphState) -> dict:
    """Resolve follow-ups against chat history; a no-op without history."""
    question = state["original_question"]
    history = state.get("chat_history") or []
    if not history or config.HISTORY_TURNS == 0:
        return {"standalone_question": question, "question": question}
    standalone = safe_invoke(
        chains.build_contextualizer(),
        {"history": _history_text(history), "question": question},
        default=question,
        label="contextualizer",
    )
    standalone = " ".join(str(standalone).split())[: config.MAX_QUESTION_CHARS] or question
    log_event(logger, "contextualized question", changed=standalone != question)
    return {"standalone_question": standalone, "question": standalone}


def retrieve(state: GraphState) -> dict:
    try:
        documents = get_retriever().invoke(state["question"])
    except Exception as e:
        logger.error("retrieval failed: %s", type(e).__name__)
        logger.debug("retrieval failure detail: %s", e)
        return {"documents": [], "error": "retrieval_unavailable"}
    for d in documents:
        if looks_like_injection(d.page_content):
            logger.warning("instruction-like text in retrieved chunk %s", d.metadata.get("chunk_id"))
    log_event(logger, "retrieved", count=len(documents), retry=state.get("retry_count", 0))
    return {"documents": documents}


def grade_documents(state: GraphState) -> dict:
    documents = state.get("documents") or []
    if not documents:
        return {"documents": [], "web_search": "Yes"}
    grader = chains.build_retrieval_grader()
    question = state.get("standalone_question") or state["question"]
    inputs = [{"question": question, "document": neutralize(d.page_content)} for d in documents]
    try:
        results = grader.batch(inputs, return_exceptions=True)
    except Exception as e:  # batch itself failed: grade one by one
        logger.warning("batch grading failed (%s); grading sequentially", type(e).__name__)
        results = [safe_invoke(grader, i, _NOT_RELEVANT, "retrieval grader") for i in inputs]
    filtered = []
    for doc, result in zip(documents, results, strict=True):
        if isinstance(result, Exception) or result is None:
            logger.warning("retrieval grader failed for one chunk, treating as not relevant")
            result = _NOT_RELEVANT
        if result.binary_score == "yes":
            filtered.append(doc)
    log_event(logger, "graded documents", relevant=len(filtered), total=len(documents))
    return {"documents": filtered, "web_search": "Yes" if not filtered else "No"}


def generate(state: GraphState) -> dict:
    documents = state.get("documents") or []
    if not documents:
        return {"generation": prompts.NO_ANSWER, "answer_type": "abstain", "citations": []}
    question = state.get("standalone_question") or state["original_question"]
    try:
        raw = chains.build_rag_chain().invoke({"context": format_docs(documents), "question": question})
    except Exception as e:
        logger.error("generation failed: %s", type(e).__name__)
        logger.debug("generation failure detail: %s", e)
        return {"generation": SERVICE_UNAVAILABLE, "answer_type": "error",
                "error": "generation_unavailable", "citations": []}

    if is_abstention(raw):
        return {"generation": prompts.NO_ANSWER, "answer_type": "abstain", "citations": []}

    answer, citations = extract_citations(str(raw), documents)
    used_web = any(c["origin"] == "web" for c in citations)
    if used_web and WEB_NOTE not in answer:
        answer = f"{answer}\n\n{WEB_NOTE}"
    log_event(logger, "generated answer", citations=len(citations), used_web=used_web)
    return {"generation": answer, "answer_type": "answer", "citations": citations, "used_web": used_web}


def chitchat(state: GraphState) -> dict:
    generation = safe_invoke(
        chains.build_chitchat_chain(),
        {"question": state["original_question"]},
        default="Hello! Ask me a question about the documents in the knowledge base.",
        label="chitchat",
    )
    return {"generation": str(generation), "answer_type": "chitchat", "citations": [], "documents": []}


def transform_query(state: GraphState) -> dict:
    original = state.get("standalone_question") or state["original_question"]
    better_question = safe_invoke(
        chains.build_rewriter(),
        {
            "kb_description": load_kb_description(),
            "question": original,
            "previous_query": state["question"],
        },
        default=state["question"],  # keep the current wording if rewriting fails
        label="query rewriter",
    )
    better_question = " ".join(str(better_question).split())[: config.MAX_QUESTION_CHARS] or state["question"]
    retry = state.get("retry_count", 0) + 1
    log_event(logger, "rewrote query", retry=retry)
    return {"question": better_question, "retry_count": retry}


def web_search(state: GraphState) -> dict:
    """External fallback. Results are tagged origin='web' and never mixed up with internal docs."""
    internal = [d for d in (state.get("documents") or []) if (d.metadata or {}).get("origin") != "web"]
    if not config.WEB_SEARCH_ENABLED:
        return {"documents": internal}
    try:
        response = get_web_search_tool().invoke({"query": state.get("standalone_question") or state["question"]})
    except Exception as e:
        logger.warning("web search failed: %s", type(e).__name__)
        response = {}
    results = response.get("results", []) if isinstance(response, dict) else []
    web_docs = []
    for r in results[: config.WEB_SEARCH_K]:
        content = " ".join(str(r.get("content", "")).split())[:1500]
        if not content:
            continue
        web_docs.append(Document(
            page_content=content,
            metadata={"origin": "web", "source": r.get("url") or "web", "url": r.get("url"),
                      "title": r.get("title")},
        ))
    log_event(logger, "web search", results=len(web_docs))
    return {"documents": internal + web_docs}


def abstain(state: GraphState) -> dict:
    """End the run honestly: no relevant sources (or a provider failure)."""
    if state.get("error"):
        return {"generation": SERVICE_UNAVAILABLE, "answer_type": "error", "citations": []}
    log_event(logger, "abstained", retries=state.get("retry_count", 0))
    return {"generation": prompts.NO_ANSWER, "answer_type": "abstain", "citations": []}


# --------------------------------------------------------------- conditional edges


def route_question(state: GraphState) -> str:
    route = safe_invoke(
        chains.build_router_chain(),
        {"kb_description": load_kb_description(), "question": state["question"]},
        default=_DEFAULT_ROUTE,
        label="router",
    )
    destination = getattr(route, "datasource", "vectorstore")
    if destination not in ("vectorstore", "web_search", "chitchat"):
        destination = "vectorstore"
    if destination == "web_search" and not config.WEB_SEARCH_ENABLED:
        # Private knowledge base: search the documents, and abstain if they
        # have nothing, instead of calling an external API.
        destination = "vectorstore"
    log_event(logger, "routed", destination=destination)
    return destination


def decide_to_generate(state: GraphState) -> str:
    if state.get("error"):
        return "abstain"
    if state.get("web_search") == "Yes":
        if state.get("retry_count", 0) >= config.MAX_RETRIES:
            return "web_search" if config.WEB_SEARCH_ENABLED else "abstain"
        return "transform_query"
    return "generate"


def decide_after_web_search(state: GraphState) -> str:
    return "generate" if state.get("documents") else "abstain"


def grade_generation_v_documents_and_question(state: GraphState) -> str:
    answer_type = state.get("answer_type")
    retries_left = state.get("retry_count", 0) < config.MAX_RETRIES
    if answer_type == "error":
        return "end"
    if answer_type == "abstain":
        # The model found nothing usable; a rewritten query may still help.
        return "not useful" if retries_left else "end"

    generation = state["generation"].replace(WEB_NOTE, "").strip()
    hallucination = safe_invoke(
        chains.build_hallucination_grader(),
        {"documents": format_docs(state["documents"]), "generation": generation},
        default=_GROUNDED,
        label="hallucination grader",
    )
    if hallucination.binary_score == "no":
        log_event(logger, "generation not grounded", retries_left=retries_left)
        return "not supported" if retries_left else "abstain"

    answer = safe_invoke(
        chains.build_answer_grader(),
        {"question": state.get("standalone_question") or state["original_question"],
         "generation": generation},
        default=_ANSWERS,
        label="answer grader",
    )
    if answer.binary_score == "yes" or not retries_left:
        return "useful"
    return "not useful"

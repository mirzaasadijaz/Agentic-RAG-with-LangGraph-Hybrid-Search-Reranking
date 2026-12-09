"""
DocAnswer: Streamlit UI for the agentic RAG system.

Ask questions about the knowledge base and get answers with numbered source
citations (file, page or section), or a clear "I couldn't find that" when the
documents don't contain the answer. Each agent node appears live in a
timeline while it runs; afterwards the answer keeps its sources, steps and raw
markdown. Follow-up questions use the recent conversation.

Public-demo protections (see src/config.py): per-client and global rate
limits, input length limits, a per-request time budget, uploads disabled when
PUBLIC_DEMO=true, and internal error details hidden from users.

Usage:
    streamlit run app.py
"""
import html
import re
import time
import traceback
import uuid
from pathlib import Path

import streamlit as st

from src import config
from src.graph import build_graph, run_config
from src.guardrails import InvalidQuestion, clean_question
from src.logging_utils import get_logger, log_event
from src.ratelimit import SlidingWindowRateLimiter
from src.retrieval import (
    SUPPORTED_EXTENSIONS,
    build_vectorstore,
    get_retriever,
    index_status,
    load_and_split_documents,
)
from src.state import initial_state

logger = get_logger("app")

# Shown on the empty screen. They match the fictional LumenVault sample
# knowledge base in data/sample_docs; edit them if you index other documents.
EXAMPLES = [
    "How much does the Business plan cost?",
    "What happens when my team runs out of storage?",
    "What does ERR_409_SYNC_CONFLICT mean?",
    "How many vacation days do employees get?",
]

LANG_ALIASES = {
    "py": "python", "js": "javascript", "ts": "typescript", "sh": "bash",
    "shell": "bash", "zsh": "bash", "yml": "yaml", "c++": "cpp",
}

# System fonts only: the page makes no third-party font requests.
CSS = """<style>
:root {
  --serif: Georgia, 'Times New Roman', serif;
  --sans: 'Source Sans', 'Source Sans Pro', 'Source Sans 3', system-ui, sans-serif;
  --line: rgba(128, 128, 128, .30);
  --soft: rgba(128, 128, 128, .10);
  --ink: #4f7cac;
}
.block-container, [data-testid="stMainBlockContainer"] { max-width: 820px !important; padding-top: 4rem; }
footer { visibility: hidden; }
.stButton > button, .stDownloadButton > button { width: 100%; }

.x-title { font: 600 2rem/1.2 var(--serif); letter-spacing: -.01em; }
.x-lede { margin: .3rem 0 1.5rem; font: 1rem/1.5 var(--sans); opacity: .65; }

/* Conversation: questions sit in a soft block, answers read as open prose */
[data-testid="stChatMessage"] { padding: .6rem 0 !important; background: transparent !important; }
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] { font: 1.06rem/1.68 var(--serif); }
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] :is(p, li) { max-width: 72ch; }
[data-testid="stChatMessage"] :is(summary, [data-baseweb="tab"], button) [data-testid="stMarkdownContainer"] { font: .92rem/1.4 var(--sans); }
[data-testid="stChatMessage"] :is(h1, h2, h3, h4) { font-family: var(--serif); font-weight: 600; letter-spacing: 0; padding: .6rem 0 .1rem; }
[data-testid="stChatMessage"] h1 { font-size: 1.5rem; }
[data-testid="stChatMessage"] h2 { font-size: 1.28rem; }
[data-testid="stChatMessage"] h3 { font-size: 1.12rem; }
[data-testid="stChatMessage"] h4 { font-size: 1rem; }
@supports selector(:has(*)) {
  [data-testid="stChatMessage"] :is([data-testid^="stChatMessageAvatar"], [data-testid^="chatAvatarIcon"]) { display: none; }
  [data-testid="stChatMessage"]:has(:is([data-testid="stChatMessageAvatarUser"], [data-testid="chatAvatarIcon-user"])) { padding: .7rem 1rem !important; background: var(--soft) !important; border-radius: 12px; }
  [data-testid="stChatMessage"]:has(:is([data-testid="stChatMessageAvatarUser"], [data-testid="chatAvatarIcon-user"])) [data-testid="stMarkdownContainer"] { font: 1rem/1.5 var(--sans); }
}

/* Tables, quotes, inline code, code boxes, equations */
[data-testid="stMarkdownContainer"] table { display: block; max-width: 100%; overflow-x: auto; border-collapse: collapse; font-size: .95em; font-variant-numeric: tabular-nums; }
[data-testid="stMarkdownContainer"] :is(th, td) { padding: .4rem .8rem; border: 1px solid var(--line); }
[data-testid="stMarkdownContainer"] th { background: var(--soft); text-align: left; font-weight: 600; }
[data-testid="stMarkdownContainer"] blockquote { margin-left: 0; padding: .05rem 1rem; border-left: 3px solid var(--ink); }
[data-testid="stMarkdownContainer"] :not(pre) > code { padding: .1em .35em; border-radius: 4px; background: var(--soft); color: inherit; }
[data-testid="stCode"] { border: 1px solid var(--line); border-radius: 8px; overflow: hidden; }
.katex-display { overflow-x: auto; overflow-y: hidden; padding: .25rem 0; }

/* Answer footer: timing line, agent timeline, numbered sources */
.x-meta { margin-top: .4rem; font: .84rem/1.4 var(--sans); opacity: .6; }
.x-tl { margin: .2rem 0 .2rem .35rem; padding-left: 1.1rem; border-left: 1px solid var(--line); font: .9rem/1.4 var(--sans); }
.x-tl .s { position: relative; display: flex; flex-wrap: wrap; gap: .2rem .7rem; align-items: baseline; padding: .3rem 0; }
.x-tl .s::before { content: ""; position: absolute; left: -1.35rem; top: .75rem; width: .5rem; height: .5rem; border-radius: 50%; background: var(--ink); }
.x-tl .s span { font-size: .84rem; opacity: .62; }
.x-src { margin: .6rem 0 1rem; padding-left: .85rem; border-left: 2px solid var(--line); }
.x-src .h { font: 600 .88rem/1.4 var(--sans); }
.x-src .h i { font-style: normal; font-weight: 400; opacity: .55; }
.x-src .t { margin-top: .15rem; font: .92rem/1.55 var(--serif); opacity: .78; }
.x-files div { padding: .3rem 0; border-bottom: 1px solid var(--line); font-size: .86rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.x-badge { display: inline-block; margin-left: .4rem; padding: 0 .45rem; border-radius: 999px; font: 600 .72rem/1.5 var(--sans); vertical-align: middle; }
.x-badge.internal { background: rgba(79, 124, 172, .15); color: var(--ink); }
.x-badge.web { background: rgba(214, 137, 16, .18); color: #a86400; }
.x-banner { margin: -.6rem 0 1.2rem; padding: .5rem .8rem; border-radius: 8px; background: var(--soft); font: .86rem/1.45 var(--sans); }
@media (max-width: 640px) {
  .block-container, [data-testid="stMainBlockContainer"] { padding-top: 2.5rem; padding-left: 1rem; padding-right: 1rem; }
  .x-title { font-size: 1.6rem; }
}
</style>"""

_CODE_OR_MATH = re.compile(r"(```[^\n]*\n.*?```|\$\$.+?\$\$)", re.S)
_CODE_SPANS = re.compile(r"(```.*?```|`[^`\n]+`)", re.S)


# ---------------------------------------------------------------- backend glue
@st.cache_resource(show_spinner="Starting DocAnswer...")
def get_graph():
    config.validate_config(require_api_keys=True)
    log_event(logger, "app started", **config.public_settings())
    if config.AUTO_INGEST:
        chunks = load_and_split_documents(config.DATA_DIR)
        if index_status(chunks)["state"] != "ok":
            logger.info("AUTO_INGEST: building the dense index")
            build_vectorstore(chunks, persist_directory=config.CHROMA_DIR)
            get_retriever.cache_clear()
    return build_graph()


@st.cache_resource
def get_rate_limiters():
    """Shared across all sessions in this server process."""
    return (
        SlidingWindowRateLimiter(config.RATE_LIMIT_PER_MINUTE, 60),
        SlidingWindowRateLimiter(config.GLOBAL_RATE_LIMIT_PER_MINUTE, 60),
    )


def client_key() -> str:
    """Client IP when Streamlit exposes it, otherwise a per-session id."""
    ip = None
    try:
        ip = st.context.ip_address
    except Exception:
        pass
    if not isinstance(ip, str) or not ip:
        ip = st.session_state.setdefault("client_id", uuid.uuid4().hex)
    return ip


def check_rate_limit():
    """Return None if allowed, else a user-facing message."""
    per_client, global_limit = get_rate_limiters()
    ok, wait = per_client.check(client_key())
    if not ok:
        return f"You're sending questions too quickly. Please wait {int(wait) + 1} seconds and try again."
    ok, wait = global_limit.check("global")
    if not ok:
        return "The demo is busy right now. Please try again in a minute."
    return None


@st.cache_data(show_spinner=False)
def get_graph_png():
    """Render the graph diagram (needs internet for mermaid.ink). None on failure."""
    try:
        return get_graph().get_graph().draw_mermaid_png()
    except Exception:
        return None


def chat_history_for_agent():
    """Recent successful turns, used only to resolve follow-up questions."""
    turns = [m for m in st.session_state.messages if not m.get("failed")]
    return [{"role": m["role"], "content": m["content"]} for m in turns[-config.HISTORY_TURNS * 2:]] \
        if config.HISTORY_TURNS else []


class RequestTimeout(Exception):
    pass


def run_agent(graph, question: str, history=None, deadline: float = None):
    """Yield (node_name, update_dict) for every node that runs."""
    state = initial_state(question, history)
    for step in graph.stream(state, stream_mode="updates", config=run_config()):
        for node_name, update in step.items():
            yield node_name, (update or {})
        if deadline and time.monotonic() > deadline:
            raise RequestTimeout()


def list_indexed_files():
    data_dir = Path(config.DATA_DIR)
    if not data_dir.exists():
        return []
    return sorted(
        p.name for p in data_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


# ------------------------------------------------------------ answer rendering
def normalize_math(text):
    """Rewrite \\( \\) and \\[ \\] math (what most LLMs emit) as $ and $$, skipping code."""
    def fix(chunk):
        chunk = re.sub(r"(?<!\\)\\\[(.+?)\\\]", lambda m: f"\n\n$${m.group(1).strip()}$$\n\n", chunk, flags=re.S)
        return re.sub(r"(?<!\\)\\\((.+?)\\\)", lambda m: f"${m.group(1).strip()}$", chunk, flags=re.S)

    return "".join(p if i % 2 else fix(p) for i, p in enumerate(_CODE_SPANS.split(text)))


def show_code(code, lang=None):
    try:
        st.code(code, language=lang, line_numbers=code.count("\n") >= 8)
    except TypeError:  # older Streamlit without line_numbers
        st.code(code, language=lang)


def render_answer(text):
    """Markdown, with display equations as st.latex and code fences as st.code boxes."""
    for i, part in enumerate(_CODE_OR_MATH.split(normalize_math(text))):
        if i % 2 == 0:
            if part.strip():
                st.markdown(part)
        elif part.startswith("```"):
            head, _, body = part[3:].partition("\n")
            lang = (head.split() or [""])[0].lower()
            show_code(body.rsplit("```", 1)[0].rstrip("\n"), LANG_ALIASES.get(lang, lang) or None)
        else:
            st.latex(part.strip("$").strip())


# ----------------------------------------------------- steps, sources, details
def plural(n, word):
    return f"{n} {word}" + ("" if n == 1 else "s")


def describe_step(node, update, question):
    """Turn one node update into a label plus a short plain-language detail."""
    bits = []
    if "documents" in update:
        bits.append(plural(len(update["documents"] or []), "document"))
    if "web_search" in update:
        needed = str(update["web_search"]).lower() == "yes"
        bits.append("web search needed" if needed else "web search not needed")
    if update.get("retry_count"):
        bits.append(f"retry {update['retry_count']}")
    if update.get("question") and update["question"] != question:
        bits.append(f"rewrote question as “{update['question']}”")
    if update.get("generation"):
        bits.append(plural(len(str(update["generation"]).split()), "word"))
    return {"label": node.replace("_", " ").capitalize(), "detail": ", ".join(bits)}


def timeline_html(trace):
    rows = "".join(
        f'<div class="s"><b>{html.escape(s["label"])}</b>'
        + (f'<span>{html.escape(s["detail"])}</span>' if s["detail"] else "")
        + "</div>"
        for s in trace
    )
    return f'<div class="x-tl">{rows}</div>'


def to_source(citation: dict):
    """Reduce a citation dict (see src/nodes.py) to what the UI shows."""
    name = str(citation.get("url") or citation.get("source") or "Untitled source")
    return {
        "id": citation.get("id", ""),
        "name": name if name.startswith(("http://", "https://")) else Path(name).name,
        "title": citation.get("title"),
        "page": citation.get("page"),
        "section": citation.get("section"),
        "origin": citation.get("origin", "internal"),
        "explicit": citation.get("explicit", True),
        "text": citation.get("snippet", ""),
    }


def source_html(s):
    name = html.escape(s["name"])
    if s["name"].startswith(("http://", "https://")):
        name = f'<a href="{name}" target="_blank" rel="noopener noreferrer">{html.escape(s.get("title") or s["name"])}</a>'
    where = []
    if s.get("page"):
        where.append(f"page {s['page']}")
    if s.get("section"):
        where.append(html.escape(str(s["section"])))
    loc = f' <i>{" · ".join(where)}</i>' if where else ""
    badge = ('<span class="x-badge web">External web</span>' if s["origin"] == "web"
             else '<span class="x-badge internal">Internal document</span>')
    return (f'<div class="x-src"><div class="h">[{html.escape(s["id"])}] {name}{loc}{badge}</div>'
            f'<div class="t">{html.escape(s["text"])}</div></div>')


def render_extras(msg):
    """Timing line plus one collapsed panel: sources, agent steps, copyable markdown."""
    sources, trace = msg.get("sources", []), msg.get("trace", [])
    if msg.get("failed") or not (sources or trace):
        return
    st.markdown(
        f'<div class="x-meta">Answered in {msg.get("elapsed", 0):.1f} s from '
        f'{plural(len(sources), "source")} in {plural(len(trace), "step")}.</div>',
        unsafe_allow_html=True,
    )
    if sources:
        st.markdown(
            '<div class="x-meta">Sources: ' + ", ".join(
                f'[{html.escape(s["id"])}] {html.escape(s["name"])}'
                + (f' p.{s["page"]}' if s.get("page") else "")
                for s in sources) + "</div>",
            unsafe_allow_html=True,
        )
    with st.expander("Sources and steps"):
        tab_src, tab_steps, tab_raw = st.tabs(
            [f"Sources ({len(sources)})", f"Steps ({len(trace)})", "Copy as markdown"]
        )
        with tab_src:
            if sources:
                if not any(s.get("explicit") for s in sources):
                    st.caption("The answer did not cite specific passages; these were provided to the model.")
                st.markdown("".join(source_html(s) for s in sources), unsafe_allow_html=True)
            else:
                st.caption("No documents were used for this answer.")
        with tab_steps:
            st.markdown(timeline_html(trace), unsafe_allow_html=True)
        with tab_raw:
            show_code(msg["content"], "markdown")


def show_message(msg):
    with st.chat_message(msg["role"]):
        render_answer(msg["content"])
        if msg["role"] == "assistant":
            render_extras(msg)


def chat_markdown():
    return "\n\n---\n\n".join(
        f"**{'You' if m['role'] == 'user' else 'DocAnswer'}**\n\n{m['content']}"
        for m in st.session_state.messages
    )


# --------------------------------------------------------------------- layout
def upload_sidebar():
    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0

    with st.sidebar:
        st.subheader("Documents")
        if config.ENABLE_UPLOADS:
            upload_widget()
        else:
            st.caption("Uploads are disabled in this demo. Answers come from the sample knowledge base below.")
        sidebar_rest()


def upload_widget():
    # Message saved before st.rerun() so it survives the rerun
    if "upload_msg" in st.session_state:
        st.success(st.session_state.pop("upload_msg"))

    files = st.file_uploader(
        "Upload files",
        type=sorted(ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS),
        accept_multiple_files=True,
        key=f"uploader_{st.session_state.uploader_key}",
    )

    if st.button("Add to knowledge base", disabled=not files, type="primary"):
        data_dir = Path(config.DATA_DIR)
        data_dir.mkdir(parents=True, exist_ok=True)

        too_big = [f.name for f in files if f.size > config.MAX_UPLOAD_MB * 1024 * 1024]
        if too_big:
            st.error(f"Files over {config.MAX_UPLOAD_MB} MB were rejected: {', '.join(too_big)}")
            return
        for f in files:
            # Path(...).name strips any directory parts from the filename
            name = Path(f.name).name
            if Path(name).suffix.lower() not in SUPPORTED_EXTENSIONS or name.startswith("."):
                st.error(f"Unsupported file: {name}")
                return
            (data_dir / name).write_bytes(f.getbuffer())

        try:
            with st.spinner("Indexing documents..."):
                chunks = load_and_split_documents(config.DATA_DIR)
                build_vectorstore(chunks, persist_directory=config.CHROMA_DIR)
        except Exception as e:
            logger.error("indexing failed: %s", type(e).__name__)
            st.error("Indexing failed. Check that the files contain extractable text."
                     + (f" ({type(e).__name__}: {e})" if config.DEBUG else ""))
        else:
            get_retriever.cache_clear()  # drop the stale BM25 index
            get_graph.clear()            # rebuild the graph with the new retriever
            get_graph_png.clear()
            index_status_cached.clear()
            st.session_state.upload_msg = (
                f"Indexed {len(chunks)} chunks from {len(files)} new file(s)."
            )
            st.session_state.uploader_key += 1  # reset the uploader
            st.rerun()


def sidebar_rest():
    indexed = list_indexed_files()
    if indexed:
        st.caption(f"Indexed files ({len(indexed)})")
        st.markdown(
            '<div class="x-files">' + "".join(f"<div>{html.escape(n)}</div>" for n in indexed) + "</div>",
            unsafe_allow_html=True,
        )
    else:
        st.caption("No documents yet." + (" Upload some above." if config.ENABLE_UPLOADS else ""))
    status = index_status_cached()
    if status["state"] != "ok":
        st.warning(f"Search index: {status['message']}")
    st.caption("Web search: " + ("on (external results are labelled)" if config.WEB_SEARCH_ENABLED
                                 else "off (answers come only from these documents)"))

    st.divider()
    st.download_button(
        "Export chat as Markdown", chat_markdown(), "chat.md", "text/markdown",
        disabled=not st.session_state.messages,
    )
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

    with st.expander("Agent graph"):
        # Rendered on demand: the PNG comes from mermaid.ink over the network
        if st.button("Show diagram"):
            png = get_graph_png()
            if png:
                st.image(png)
            else:
                st.caption("Diagram unavailable (needs internet access or a working graph).")


@st.cache_data(ttl=60, show_spinner=False)
def index_status_cached():
    try:
        return index_status(load_and_split_documents(config.DATA_DIR))
    except FileNotFoundError:
        return {"state": "missing", "message": "No documents found."}


def empty_state():
    cols = st.columns(2)
    for i, text in enumerate(EXAMPLES):
        if cols[i % 2].button(text, key=f"example_{i}"):
            st.session_state.pending = text
            st.rerun()


def friendly_error(e: Exception) -> str:
    if isinstance(e, RequestTimeout):
        return "That took too long, so I stopped. Please try again or ask a simpler question."
    if isinstance(e, config.ConfigError):
        return f"DocAnswer is not configured correctly: {e}"
    if type(e).__name__ == "GraphRecursionError":
        return "The agent hit its step limit without a confident answer. Please rephrase the question."
    return "Something went wrong while answering. Please try again in a moment."


def main():
    st.set_page_config(page_title="DocAnswer", page_icon="📄", layout="centered")
    st.markdown(CSS, unsafe_allow_html=True)
    st.session_state.setdefault("messages", [])

    # Sidebar first, so you can upload documents even if setup fails
    # (for example, on the first launch when DATA_DIR is still empty).
    upload_sidebar()

    st.markdown(
        '<div class="x-title">DocAnswer</div>'
        '<div class="x-lede">Ask about the company documents. Answers cite their sources, '
        'and DocAnswer says so when the documents don\'t have the answer.</div>',
        unsafe_allow_html=True,
    )
    if Path(config.DATA_DIR).resolve() == (Path(__file__).resolve().parent / "data" / "sample_docs").resolve():
        st.markdown(
            '<div class="x-banner">Demo knowledge base: <b>LumenVault</b>, a fictional cloud-storage '
            'company. All company details are invented.</div>',
            unsafe_allow_html=True,
        )

    try:
        graph = get_graph()
    except Exception as e:
        logger.error("setup failed: %s", type(e).__name__)
        st.error(friendly_error(e) if isinstance(e, config.ConfigError) else
                 "Setup failed. Check the server logs." + (f" ({type(e).__name__}: {e})" if config.DEBUG else ""))
        if config.ENABLE_UPLOADS:
            st.info("If no documents are indexed yet, upload some in the sidebar.")
        st.stop()

    raw_question = st.chat_input(
        f"Ask a question (max {config.MAX_QUESTION_CHARS} characters)",
        max_chars=config.MAX_QUESTION_CHARS,
    ) or st.session_state.pop("pending", None)

    if not st.session_state.messages and not raw_question:
        empty_state()
    for msg in st.session_state.messages:
        show_message(msg)

    if not raw_question:
        return

    try:
        question = clean_question(raw_question)
    except InvalidQuestion as e:
        st.warning(str(e))
        return

    limited = check_rate_limit()
    if limited:
        st.warning(limited)
        return

    history = chat_history_for_agent()
    user_msg = {"role": "user", "content": question}
    st.session_state.messages.append(user_msg)
    show_message(user_msg)

    with st.chat_message("assistant"):
        final, trace = {}, []
        err = err_trace = None
        t0 = time.perf_counter()
        deadline = time.monotonic() + config.REQUEST_TIMEOUT_SECONDS
        with st.status("Searching the documents...", expanded=True) as status:
            timeline = st.empty()
            try:
                for node_name, update in run_agent(graph, question, history, deadline):
                    trace.append(describe_step(node_name, update, question))
                    timeline.markdown(timeline_html(trace), unsafe_allow_html=True)
                    final.update(update)
                status.update(
                    label=f"Finished in {time.perf_counter() - t0:.1f} s",
                    state="complete", expanded=False,
                )
            except Exception as e:
                err = e
                err_trace = traceback.format_exc()
                logger.error("agent run failed: %s", type(e).__name__)
                logger.debug("agent failure detail", exc_info=True)
                status.update(label="Error", state="error", expanded=False)

        elapsed = time.perf_counter() - t0
        msg = {"role": "assistant", "trace": trace, "elapsed": elapsed}
        if err is not None:
            text = friendly_error(err)
            st.error(text)
            if config.DEBUG and not config.PUBLIC_DEMO:
                with st.expander("Technical details"):
                    st.code(err_trace)
            msg.update(content=f"⚠️ {text}", sources=[], failed=True)
        else:
            answer = final.get("generation") or "(no answer generated)"
            failed = final.get("answer_type") == "error"
            msg.update(content=answer, sources=[to_source(c) for c in final.get("citations") or []],
                       failed=failed)
            if failed:
                st.error(answer)
            else:
                render_answer(answer)
                render_extras(msg)
            log_event(logger, "question answered", answer_type=final.get("answer_type"),
                      retries=final.get("retry_count", 0), seconds=round(elapsed, 2),
                      citations=len(final.get("citations") or []))

    st.session_state.messages.append(msg)


if __name__ == "__main__":
    main()
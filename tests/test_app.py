"""
Headless tests of the Streamlit UI (streamlit.testing.AppTest) with the agent
graph replaced by a fake, so no models or API keys are needed.
"""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from src import config, ingestion, prompts, webpages

APP = str(Path(__file__).resolve().parent.parent / "app.py")


class FakeGraph:
    """Streams node updates like the compiled LangGraph app."""

    def __init__(self, final):
        self.final = final
        self.calls = []

    def stream(self, state, stream_mode="updates", config=None):
        self.calls.append(state)
        yield {"contextualize": {"standalone_question": state["original_question"]}}
        yield {"retrieve": {"documents": []}}
        yield {"generate": self.final}

    def get_graph(self):
        raise RuntimeError("no diagram in tests")


ANSWER = {
    "generation": "The Business plan costs $15 per user per month [S1].",
    "answer_type": "answer",
    "citations": [{"id": "S1", "source": "pricing_plans.md", "page": None, "section": "Business Plan",
                   "origin": "internal", "url": None, "title": None, "snippet": "Business $15", "explicit": True}],
}


@pytest.fixture(autouse=True)
def clear_streamlit_caches():
    """The graph and rate limiters are cached per process; reset per test."""
    st.cache_resource.clear()
    st.cache_data.clear()
    yield
    st.cache_resource.clear()
    st.cache_data.clear()


def _app(timeout=30):
    return AppTest.from_file(APP, default_timeout=timeout)


@pytest.fixture
def fake(monkeypatch):
    graph = FakeGraph(ANSWER)
    monkeypatch.setattr(config, "validate_config", lambda **kw: None)
    with patch("src.graph.build_graph", return_value=graph):
        yield graph


def test_missing_keys_show_friendly_configuration_error(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    at = _app().run()
    assert any("Missing required API key" in e.value for e in at.error)
    assert not at.exception


def test_empty_state_shows_example_questions(fake):
    at = _app().run()
    labels = [b.label for b in at.button]
    assert "How much does the Business plan cost?" in labels
    assert not at.exception


def test_question_renders_answer_and_citation(fake):
    at = _app().run()
    at.chat_input[0].set_value("How much is Business?").run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "$15 per user per month" in text
    assert "pricing_plans.md" in text and "Internal document" in text
    assert fake.calls[0]["original_question"] == "How much is Business?"


def test_follow_up_sends_history(fake):
    at = _app().run()
    at.chat_input[0].set_value("How much is Business?").run()
    at.chat_input[0].set_value("and Enterprise?").run()
    assert fake.calls[1]["chat_history"][0] == {"role": "user", "content": "How much is Business?"}


def test_abstention_is_shown_plainly(monkeypatch):
    graph = FakeGraph({"generation": prompts.NO_ANSWER, "answer_type": "abstain", "citations": []})
    monkeypatch.setattr(config, "validate_config", lambda **kw: None)
    with patch("src.graph.build_graph", return_value=graph):
        at = _app().run()
        at.chat_input[0].set_value("What is the stock ticker?").run()
    assert any(prompts.NO_ANSWER in m.value for m in at.markdown)


def test_agent_exception_shows_generic_error_without_internals(monkeypatch):
    class Boom(FakeGraph):
        def stream(self, *a, **kw):
            raise RuntimeError("secret internal detail gsk_ABCDEFGHIJKLMNOP1234")
            yield  # pragma: no cover

    monkeypatch.setattr(config, "validate_config", lambda **kw: None)
    monkeypatch.setattr(config, "DEBUG", False)
    with patch("src.graph.build_graph", return_value=Boom({})):
        at = _app().run()
        at.chat_input[0].set_value("hello there").run()
    errors = " ".join(e.value for e in at.error)
    assert "Something went wrong" in errors and "secret internal detail" not in errors


def test_rate_limit_blocks_rapid_questions(fake, monkeypatch):
    monkeypatch.setattr(config, "RATE_LIMIT_PER_MINUTE", 1)
    at = _app().run()
    at.chat_input[0].set_value("first question").run()
    at.chat_input[0].set_value("second question").run()
    assert any("too quickly" in w.value for w in at.warning)
    assert len(fake.calls) == 1


def test_uploads_hidden_in_public_demo(fake, monkeypatch):
    monkeypatch.setattr(config, "ENABLE_UPLOADS", False)
    at = _app().run()
    assert not [b for b in at.sidebar.button if b.label == "Add to knowledge base"]
    assert any("Uploads are disabled" in c.value for c in at.sidebar.caption)


def test_web_page_form_is_opt_in(fake, monkeypatch):
    assert not _app().run().sidebar.text_input
    added = []
    result = SimpleNamespace(files=["example-com.md"], replaced=[], chunks=3)
    monkeypatch.setattr(config, "ENABLE_URL_INGEST", True)
    monkeypatch.setattr(ingestion, "add_web_pages", lambda url, crawl: added.append((url, crawl)) or result)
    at = _app().run()
    at.sidebar.text_input[0].set_value("https://example.com/")
    next(b for b in at.sidebar.button if b.label == "Add web page").click().run()
    assert added == [("https://example.com/", False)]
    assert any("Added 1 file" in m.value for m in at.sidebar.success)
    assert not at.exception


def test_refused_web_page_shows_the_reason(fake, monkeypatch):
    def refuse(url, crawl):
        raise webpages.WebPageError("That address is not a public website.")

    monkeypatch.setattr(config, "ENABLE_URL_INGEST", True)
    monkeypatch.setattr(ingestion, "add_web_pages", refuse)
    at = _app().run()
    at.sidebar.text_input[0].set_value("http://localhost/")
    next(b for b in at.sidebar.button if b.label == "Add web page").click().run()
    assert any("not a public website" in e.value for e in at.error)

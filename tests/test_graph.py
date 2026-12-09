"""
Drives the real compiled graph with every LLM/retriever call mocked out, so
this suite needs no API key and runs in well under a second. It verifies
the parts that are easy to get subtly wrong in a graph like this: routing,
the retry loops, abstention, web-search labelling, provider failures, and -
most importantly - that retry_count bounds every loop so the graph is
guaranteed to terminate.
"""
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from src import config, nodes, prompts
from src.graph import build_graph, run_config
from src.state import initial_state

RELEVANT_DOC = Document(
    page_content="The Business plan costs $15 per user per month.",
    metadata={"source": "pricing_plans.md", "section": "Business Plan", "origin": "internal",
              "chunk_id": "pricing_plans.md#Business Plan#0"},
)
PDF_DOC = Document(
    page_content="Full-time employees receive 25 days of paid vacation per year.",
    metadata={"source": "company_policies.pdf", "page": 3, "origin": "internal",
              "chunk_id": "company_policies.pdf#p3#0"},
)
MAX_STEPS = 30  # generous ceiling; a hung/looping graph would blow past this


def _chain(return_value=None, side_effect=None):
    m = MagicMock()
    m.invoke = MagicMock(return_value=return_value, side_effect=side_effect)
    m.batch = MagicMock(side_effect=lambda inputs, **kw: [m.invoke(i) for i in inputs])
    return m


class _Score:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _run_graph(router_dest="vectorstore", doc_relevant=True, hallucination_ok=True,
               answer_ok=True, answer="The Business plan costs $15 per user per month [S1].",
               docs=(RELEVANT_DOC,), retriever_error=None, rag_error=None,
               web_results=({"content": "web fact", "url": "https://example.test/a", "title": "A"},),
               history=None, question="How much is the Business plan?"):
    """Runs the real compiled graph end-to-end with every LLM call mocked."""
    with patch("src.nodes.get_retriever") as mock_retriever, \
         patch("src.nodes.load_kb_description", return_value="pricing and policies"), \
         patch("src.chains.build_contextualizer") as mock_ctx, \
         patch("src.chains.build_router_chain") as mock_router, \
         patch("src.chains.build_retrieval_grader") as mock_grader, \
         patch("src.chains.build_rag_chain") as mock_rag, \
         patch("src.chains.build_chitchat_chain") as mock_chat, \
         patch("src.chains.build_hallucination_grader") as mock_halluc, \
         patch("src.chains.build_answer_grader") as mock_answer, \
         patch("src.chains.build_rewriter") as mock_rewrite, \
         patch("src.nodes.get_web_search_tool") as mock_web:

        retriever = MagicMock()
        retriever.invoke = MagicMock(return_value=list(docs), side_effect=retriever_error)
        mock_retriever.return_value = retriever
        mock_ctx.return_value = _chain("standalone question about Enterprise pricing")
        mock_router.return_value = _chain(_Score(datasource=router_dest))
        mock_grader.return_value = _chain(_Score(binary_score="yes" if doc_relevant else "no"))
        mock_rag.return_value = _chain(answer, side_effect=rag_error)
        mock_chat.return_value = _chain("Hello! Ask me about the documents.")
        mock_halluc.return_value = _chain(_Score(binary_score="yes" if hallucination_ok else "no"))
        mock_answer.return_value = _chain(_Score(binary_score="yes" if answer_ok else "no"))
        mock_rewrite.return_value = _chain("rewritten question")
        mock_web.return_value = _chain({"results": list(web_results)})

        graph = build_graph()
        state = initial_state(question, history)
        steps, final_state, visited = 0, state, []
        for update in graph.stream(state, stream_mode="updates", config=run_config()):
            visited.extend(update.keys())
        for s in graph.stream(state, stream_mode="values", config=run_config()):
            steps += 1
            assert steps <= MAX_STEPS, "graph did not terminate - a loop is unbounded"
            final_state = s
        mocks = {"rag": mock_rag, "rewrite": mock_rewrite, "answer": mock_answer,
                 "router": mock_router, "web": mock_web, "ctx": mock_ctx, "retriever": retriever}
        return final_state, visited, mocks


def test_graph_compiles():
    assert build_graph() is not None


def test_happy_path_returns_cited_answer_without_retries():
    final, visited, _ = _run_graph()
    assert final["answer_type"] == "answer"
    assert final["generation"] == "The Business plan costs $15 per user per month [S1]."
    assert final["retry_count"] == 0
    assert final["citations"] == [{
        "id": "S1", "source": "pricing_plans.md", "page": None, "section": "Business Plan",
        "origin": "internal", "url": None, "title": None,
        "snippet": RELEVANT_DOC.page_content, "explicit": True,
    }]
    assert "web_search" not in visited and "transform_query" not in visited


def test_page_numbers_flow_into_citations():
    final, _, _ = _run_graph(docs=(PDF_DOC,), answer="Employees get 25 days [S1].")
    assert final["citations"][0]["page"] == 3
    assert final["citations"][0]["source"] == "company_policies.pdf"


def test_invented_citation_ids_are_removed():
    final, _, _ = _run_graph(answer="It costs $15 [S1] and has 9 seats [S7].")
    assert "[S7]" not in final["generation"]
    assert [c["id"] for c in final["citations"]] == ["S1"]


def test_no_relevant_docs_abstains_after_bounded_retries_when_web_disabled():
    final, visited, mocks = _run_graph(doc_relevant=False)
    assert final["answer_type"] == "abstain"
    assert final["generation"] == prompts.NO_ANSWER
    assert final["retry_count"] == config.MAX_RETRIES
    assert "web_search" not in visited
    mocks["rag"].return_value.invoke.assert_not_called()  # never asked the LLM to guess
    mocks["web"].assert_not_called()


def test_empty_retrieval_abstains():
    final, _, _ = _run_graph(docs=())
    assert final["answer_type"] == "abstain"


def test_web_fallback_when_enabled_is_labelled_external(monkeypatch):
    monkeypatch.setattr(config, "WEB_SEARCH_ENABLED", True)
    final, visited, _ = _run_graph(doc_relevant=False, answer="According to the web, X [W1].")
    assert "web_search" in visited
    assert final["used_web"] is True
    web_docs = [d for d in final["documents"] if d.metadata.get("origin") == "web"]
    assert web_docs and web_docs[0].metadata["url"] == "https://example.test/a"
    assert final["citations"][0]["origin"] == "web"
    assert nodes.WEB_NOTE in final["generation"]


def test_web_fallback_with_no_results_abstains(monkeypatch):
    monkeypatch.setattr(config, "WEB_SEARCH_ENABLED", True)
    final, _, _ = _run_graph(doc_relevant=False, web_results=())
    assert final["answer_type"] == "abstain"


def test_router_web_route_is_ignored_when_web_search_disabled():
    final, visited, mocks = _run_graph(router_dest="web_search")
    assert "web_search" not in visited and "retrieve" in visited
    mocks["web"].assert_not_called()
    assert final["answer_type"] == "answer"


def test_router_can_send_straight_to_web_search_when_enabled(monkeypatch):
    monkeypatch.setattr(config, "WEB_SEARCH_ENABLED", True)
    final, visited, _ = _run_graph(router_dest="web_search", answer="Web says X [W1].")
    assert visited[1] == "web_search"
    assert any(d.metadata.get("origin") == "web" for d in final["documents"])


def test_hallucinating_generation_is_bounded_and_ends_in_abstention():
    final, visited, _ = _run_graph(hallucination_ok=False)
    assert final["retry_count"] == config.MAX_RETRIES
    assert final["answer_type"] == "abstain"
    assert final["generation"] == prompts.NO_ANSWER  # the unsupported answer is never shown


def test_off_topic_answer_is_retried_then_accepted():
    final, _, _ = _run_graph(answer_ok=False)
    assert final["retry_count"] == config.MAX_RETRIES
    assert final["answer_type"] == "answer"


def test_model_abstention_is_normalised():
    final, _, _ = _run_graph(answer="I couldn't find that in the available documents.")
    assert final["answer_type"] == "abstain" and final["citations"] == []


def test_retrieval_failure_returns_friendly_error_not_exception():
    final, visited, _ = _run_graph(retriever_error=RuntimeError("chroma exploded"))
    assert final["answer_type"] == "error"
    assert final["generation"] == nodes.SERVICE_UNAVAILABLE
    assert "transform_query" not in visited  # don't burn retries on an outage


def test_generation_failure_returns_friendly_error_not_exception():
    final, _, _ = _run_graph(rag_error=TimeoutError("provider timeout"))
    assert final["answer_type"] == "error"
    assert final["generation"] == nodes.SERVICE_UNAVAILABLE


def test_chitchat_skips_retrieval():
    final, visited, mocks = _run_graph(router_dest="chitchat", question="hi")
    assert visited == ["contextualize", "chitchat"]
    assert final["answer_type"] == "chitchat"
    mocks["retriever"].invoke.assert_not_called()


def test_follow_up_question_is_contextualized_with_history():
    history = [{"role": "user", "content": "How much is Business?"},
               {"role": "assistant", "content": "$15 per user per month."}]
    final, _, mocks = _run_graph(history=history, question="and Enterprise?")
    assert final["standalone_question"] == "standalone question about Enterprise pricing"
    assert final["original_question"] == "and Enterprise?"
    mocks["retriever"].invoke.assert_any_call("standalone question about Enterprise pricing")


def test_no_history_skips_contextualizer_call():
    _, _, mocks = _run_graph()
    mocks["ctx"].return_value.invoke.assert_not_called()


def test_answer_grader_and_generation_use_the_user_question_not_the_rewrite():
    _, _, mocks = _run_graph(answer_ok=False)
    for call in mocks["rag"].return_value.invoke.call_args_list:
        assert call.args[0]["question"] == "How much is the Business plan?"
    for call in mocks["answer"].return_value.invoke.call_args_list:
        assert call.args[0]["question"] == "How much is the Business plan?"


def test_rewriter_receives_kb_description_and_previous_query():
    _, _, mocks = _run_graph(doc_relevant=False)
    first, second = mocks["rewrite"].return_value.invoke.call_args_list[:2]
    assert first.args[0] == {"kb_description": "pricing and policies",
                             "question": "How much is the Business plan?",
                             "previous_query": "How much is the Business plan?"}
    assert second.args[0]["previous_query"] == "rewritten question"


def test_recursion_limit_is_applied():
    assert run_config()["recursion_limit"] == config.GRAPH_RECURSION_LIMIT


@pytest.mark.parametrize("max_retries", [0, 1, 3])
def test_retry_bound_holds_for_any_max_retries(monkeypatch, max_retries):
    monkeypatch.setattr(config, "MAX_RETRIES", max_retries)
    final, _, _ = _run_graph(doc_relevant=False)
    assert final["retry_count"] == max_retries
    assert final["answer_type"] == "abstain"

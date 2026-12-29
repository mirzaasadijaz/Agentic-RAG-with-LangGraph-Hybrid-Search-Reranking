"""
Wires the nodes in src/nodes.py into the agentic control flow:

    START -> contextualize -> route_question
        chitchat    -> END
        web_search  -> generate | abstain              (only if WEB_SEARCH_ENABLED)
        retrieve    -> grade_documents
                         -> generate
                         -> transform_query -> retrieve    (no relevant docs, retries left)
                         -> web_search                     (retries used up, web enabled)
                         -> abstain -> END                 (retries used up, web disabled)
        generate    -> grade generation
                         -> END                            (grounded and on-topic)
                         -> transform_query -> retrieve    (ungrounded / off-topic, retries left)
                         -> abstain -> END                 (still ungrounded after retries)

Greetings and small talk take the chitchat route straight to END, skipping
retrieval and grading entirely.

Every loop is bounded by `retry_count` vs. `MAX_RETRIES` (see src/nodes.py),
and LangGraph's recursion_limit (GRAPH_RECURSION_LIMIT) is a second guard, so
the graph always terminates.
"""
import time

from langgraph.graph import END, START, StateGraph

from . import config, nodes
from .state import GraphState, initial_state


def build_graph():
    workflow = StateGraph(GraphState)

    workflow.add_node("contextualize", nodes.contextualize)
    workflow.add_node("retrieve", nodes.retrieve)
    workflow.add_node("grade_documents", nodes.grade_documents)
    workflow.add_node("generate", nodes.generate)
    workflow.add_node("transform_query", nodes.transform_query)
    workflow.add_node("web_search", nodes.web_search)
    workflow.add_node("chitchat", nodes.chitchat)
    workflow.add_node("abstain", nodes.abstain)

    workflow.add_edge(START, "contextualize")
    workflow.add_conditional_edges(
        "contextualize",
        nodes.route_question,
        {
            "web_search": "web_search",
            "vectorstore": "retrieve",
            "chitchat": "chitchat",
        },
    )
    workflow.add_edge("chitchat", END)
    workflow.add_edge("retrieve", "grade_documents")
    workflow.add_conditional_edges(
        "grade_documents",
        nodes.decide_to_generate,
        {
            "transform_query": "transform_query",
            "web_search": "web_search",
            "generate": "generate",
            "abstain": "abstain",
        },
    )
    workflow.add_edge("transform_query", "retrieve")
    workflow.add_conditional_edges(
        "web_search",
        nodes.decide_after_web_search,
        {"generate": "generate", "abstain": "abstain"},
    )
    workflow.add_conditional_edges(
        "generate",
        nodes.grade_generation_v_documents_and_question,
        {
            "useful": END,
            "end": END,
            "not supported": "transform_query",
            "not useful": "transform_query",
            "abstain": "abstain",
        },
    )
    workflow.add_edge("abstain", END)

    return workflow.compile()


def run_config() -> dict:
    """Per-run LangGraph config: a hard ceiling on steps."""
    return {"recursion_limit": config.GRAPH_RECURSION_LIMIT}


class RequestTimeout(Exception):
    """The per-request time budget ran out."""


def run_agent(graph, question: str, history=None, deadline: float = None):
    """Yield (node_name, update_dict) for every node that runs."""
    state = initial_state(question, history)
    for step in graph.stream(state, stream_mode="updates", config=run_config()):
        for node_name, update in step.items():
            yield node_name, (update or {})
        if deadline and time.monotonic() > deadline:
            raise RequestTimeout()


def ask(graph, question: str, chat_history=None) -> dict:
    """Run one question to completion and return the final state."""
    return graph.invoke(initial_state(question, chat_history), config=run_config())

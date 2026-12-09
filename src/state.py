"""
The shared state that flows through every node of the graph. Each node
receives the current state and returns a partial dict of the keys it wants
to update; LangGraph merges that into the running state.
"""
from typing import List, Optional, TypedDict

from langchain_core.documents import Document


class GraphState(TypedDict, total=False):
    """
    Attributes:
        original_question: the message exactly as the user typed it.
        chat_history: earlier turns as [{"role": "user"|"assistant",
            "content": str}], used only to resolve follow-up questions.
        standalone_question: original_question rewritten to stand alone
            using chat_history (equal to it when there is no history). This
            is what the answer and the answer grader address.
        question: the current retrieval query. Starts as standalone_question
            and may be rewritten by transform_query to improve recall.
        generation: the final answer text shown to the user.
        documents: the current working set of retrieved (and reranked) docs.
        citations: sources the answer cites, as dicts (id, source, page,
            section, origin, url, snippet).
        answer_type: "answer", "abstain", "chitchat" or "error".
        used_web: True when external web results were given to the model.
        web_search: "Yes" if document grading found nothing relevant, else "No".
        retry_count: how many times we've looped back through transform_query.
            Bounds every cycle in the graph so it always terminates.
        error: short machine-readable reason when a provider failed.
    """

    original_question: str
    chat_history: List[dict]
    standalone_question: str
    question: str
    generation: str
    documents: List[Document]
    citations: List[dict]
    answer_type: str
    used_web: bool
    web_search: str
    retry_count: int
    error: Optional[str]


def initial_state(question: str, chat_history: Optional[List[dict]] = None) -> GraphState:
    """The state every run starts from."""
    return {
        "original_question": question,
        "standalone_question": question,
        "question": question,
        "chat_history": list(chat_history or []),
        "generation": "",
        "documents": [],
        "citations": [],
        "answer_type": "",
        "used_web": False,
        "web_search": "No",
        "retry_count": 0,
        "error": None,
    }

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from nodes import (
    AgentState,
    decide_after_grading,
    generate,
    grade_documents,
    retrieve,
    rewrite_query,
    web_search,
)


def build_graph() -> StateGraph:
    workflow = StateGraph(AgentState)

    workflow.add_node("retrieve", retrieve)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("rewrite_query", rewrite_query)
    workflow.add_node("web_search", web_search)
    workflow.add_node("generate", generate)

    workflow.add_edge(START, "retrieve")
    workflow.add_edge("retrieve", "grade_documents")
    workflow.add_conditional_edges(
        "grade_documents",
        decide_after_grading,
        {
            "rewrite_query": "rewrite_query",
            "generate": "generate",
        },
    )
    workflow.add_edge("rewrite_query", "web_search")
    workflow.add_edge("web_search", "grade_documents")
    workflow.add_edge("generate", END)

    return workflow


graph = build_graph()

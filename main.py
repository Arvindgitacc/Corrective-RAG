from __future__ import annotations

import sys
from pprint import pprint
from typing import Any

from dotenv import load_dotenv

from graph import graph
from nodes import AgentState
from retriever import load_retriever

load_dotenv()


def _preview_document(document: Any) -> dict[str, Any]:
    metadata = getattr(document, "metadata", {}) or {}
    page_content = getattr(document, "page_content", "")
    return {
        "source": metadata.get("source", "unknown"),
        "title": metadata.get("title"),
        "preview": page_content[:180].replace("\n", " ").strip(),
    }


def _summarize_delta(delta: dict[str, Any]) -> dict[str, Any]:
    summarized = dict(delta)
    documents = summarized.get("documents")
    if documents is not None:
        summarized["documents"] = {
            "count": len(documents),
            "items": [_preview_document(document) for document in documents],
        }
    return summarized


def _read_question() -> str:
    cli_question = " ".join(sys.argv[1:]).strip()
    if cli_question:
        return cli_question

    question = input("Question: ").strip()
    if not question:
        raise ValueError("A non-empty question is required.")
    return question


def main() -> None:
    load_retriever()
    compiled_graph = graph.compile()

    initial_state: AgentState = {
        "question": _read_question(),
        "documents": [],
        "generation": "",
        "web_searched": False,
    }
    final_state: AgentState = initial_state

    for step in compiled_graph.stream(initial_state, stream_mode="updates"):
        for node_name, delta in step.items():
            print(f"\n=== {node_name} ===")
            pprint(_summarize_delta(delta), width=100)
            final_state = {**final_state, **delta}

    print("\n=== FINAL ANSWER ===")
    print(final_state.get("generation", ""))


if __name__ == "__main__":
    main()

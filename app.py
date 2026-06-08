# Run with: streamlit run app.py
from __future__ import annotations

from typing import Any

import streamlit as st
from dotenv import load_dotenv

import ingest
from graph import AgentState, build_graph
from retriever import load_retriever

load_dotenv()

st.set_page_config(page_title="CRAG Agent", layout="wide", page_icon="🔍")


@st.cache_resource
def get_cached_retriever():
    return load_retriever()


@st.cache_resource
def get_cached_graph():
    return build_graph().compile()


def initialize_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "trace" not in st.session_state:
        st.session_state.trace = []
    if "retriever" not in st.session_state:
        st.session_state.retriever = get_cached_retriever()
    if "graph" not in st.session_state:
        st.session_state.graph = get_cached_graph()


def collection_count() -> int:
    return st.session_state.retriever.collection.count()


def parse_urls(raw_urls: str) -> list[str]:
    return [line.strip() for line in raw_urls.splitlines() if line.strip()]


def source_label(document: Any, index: int) -> str:
    metadata = getattr(document, "metadata", {}) or {}
    return str(metadata.get("source") or f"Source {index}")


def render_sources(documents: list[Any]) -> None:
    with st.expander("Sources used"):
        if not documents:
            st.write("No local sources — answer based on web search.")
            return

        for index, document in enumerate(documents, start=1):
            page_content = getattr(document, "page_content", "")
            preview = page_content[:200].replace("\n", " ").strip()
            st.markdown(f"**{index}. {source_label(document, index)}**")
            st.write(preview or "No preview available.")


def trace_level(node_name: str, summary: str) -> str:
    if node_name == "generate":
        return "success"
    if node_name in {"collection", "web_search"}:
        return "warning"
    if node_name == "error":
        return "error"
    if node_name == "grade_documents" and "dropped" in summary:
        dropped_text = summary.split("dropped", maxsplit=1)[0].rsplit(" ", maxsplit=1)[-1]
        if dropped_text.isdigit() and int(dropped_text) > 0:
            return "error"
    return "neutral"


def format_trace_entry(node_name: str, summary: str) -> str:
    return f"**{node_name}** — {summary}"


def parse_trace_entry(entry: str) -> tuple[str, str]:
    if not entry.startswith("**") or "** — " not in entry:
        return "trace", entry
    node_name, summary = entry.removeprefix("**").split("** — ", maxsplit=1)
    return node_name, summary


def summarize_event(
    node_name: str,
    state_delta: dict[str, Any],
    previous_state: AgentState,
) -> str:
    if node_name == "retrieve":
        return f"{len(state_delta.get('documents', []))} docs retrieved"

    if node_name == "grade_documents":
        previous_count = len(previous_state.get("documents", []))
        kept_count = len(state_delta.get("documents", []))
        dropped_count = max(previous_count - kept_count, 0)
        return f"{kept_count} kept, {dropped_count} dropped"

    if node_name == "rewrite_query":
        return state_delta.get("question", "").strip() or "Query rewritten"

    if node_name == "web_search":
        return f"Tavily returned {len(state_delta.get('documents', []))} results"

    if node_name == "generate":
        return "Answer generated"

    return "State updated"


def append_trace(
    node_name: str,
    state_delta: dict[str, Any],
    previous_state: AgentState,
) -> None:
    summary = summarize_event(node_name, state_delta, previous_state)
    st.session_state.trace.append(format_trace_entry(node_name, summary))


def render_trace(container: Any) -> None:
    with container.container():
        if not st.session_state.trace:
            st.caption("Run a question to see each graph node here.")
            return

        for entry in st.session_state.trace:
            node_name, summary = parse_trace_entry(entry)
            level = trace_level(node_name, summary)
            if level == "success":
                st.success(entry)
            elif level == "warning":
                st.warning(entry)
            elif level == "error":
                st.error(entry)
            else:
                st.markdown(entry)
            st.divider()


def run_agent(user_input: str, trace_placeholder: Any) -> AgentState:
    initial_state: AgentState = {
        "question": user_input,
        "documents": [],
        "generation": "",
        "web_searched": False,
    }
    current_state: AgentState = initial_state

    for event in st.session_state.graph.stream(initial_state, stream_mode="updates"):
        for node_name, state_delta in event.items():
            previous_state = current_state
            append_trace(node_name, state_delta, previous_state)
            current_state = {**current_state, **state_delta}
            render_trace(trace_placeholder)

    return current_state


def render_sidebar() -> None:
    st.sidebar.title("Ingest documents")
    raw_urls = st.sidebar.text_area("URLs", placeholder="https://example.com/page")

    if st.sidebar.button("Ingest URLs", type="primary"):
        urls = parse_urls(raw_urls)
        if not urls:
            st.sidebar.warning("Paste at least one URL.")
        else:
            try:
                chunk_count = ingest.ingest_urls(urls)
                load_retriever.cache_clear()
                get_cached_retriever.clear()
                st.session_state.retriever = get_cached_retriever()
                st.sidebar.success(f"Ingested {chunk_count} chunks")
            except Exception as exc:
                st.sidebar.error(f"Ingestion error: {exc}")

    st.sidebar.divider()
    try:
        st.sidebar.metric("ChromaDB documents", collection_count())
    except Exception as exc:
        st.sidebar.error(f"Could not load collection stats: {exc}")


def render_chat_history() -> None:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])


def main() -> None:
    initialize_session_state()
    render_sidebar()

    chat_column, trace_column = st.columns([2, 1])

    with trace_column:
        st.subheader("Execution trace")
        trace_placeholder = st.empty()
        render_trace(trace_placeholder)

    with chat_column:
        render_chat_history()
        user_input = st.chat_input("Ask something...")

        if not user_input:
            return

        st.session_state.messages.append({"role": "user", "content": user_input})
        st.session_state.trace = []

        with st.chat_message("user"):
            st.markdown(user_input)

        if collection_count() == 0:
            warning = "No documents ingested yet. Add URLs in the sidebar first."
            st.warning(warning)
            st.session_state.trace.append(
                format_trace_entry("collection", "No documents ingested")
            )
            render_trace(trace_placeholder)
            return

        try:
            final_state = run_agent(user_input, trace_placeholder)
            assistant_reply = final_state.get("generation", "")
            documents = final_state.get("documents", [])

            st.session_state.messages.append(
                {"role": "assistant", "content": assistant_reply}
            )

            with st.chat_message("assistant"):
                st.markdown(assistant_reply)
                if final_state.get("web_searched"):
                    st.info("Web search fallback was triggered.")
                render_sources(documents)
        except Exception as exc:
            error_message = f"Agent error: {exc}"
            st.error(error_message)
            st.session_state.trace.append(format_trace_entry("error", str(exc)))
            render_trace(trace_placeholder)


if __name__ == "__main__":
    main()

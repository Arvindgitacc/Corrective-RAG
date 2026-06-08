from __future__ import annotations

import os
from functools import lru_cache
from typing import List, Literal, TypedDict

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from grader import get_grader_chain
from retriever import load_retriever
from web_search import search_web

load_dotenv()


class AgentState(TypedDict):
    question: str
    documents: List[Document]
    generation: str
    web_searched: bool


def retrieve(state: AgentState) -> AgentState:
    node_name = "retrieve"
    print(f"--- NODE: {node_name} ---")
    retriever = load_retriever()
    documents = retriever.invoke(state["question"])
    return {**state, "documents": documents}


def grade_documents(state: AgentState) -> AgentState:
    node_name = "grade_documents"
    print(f"--- NODE: {node_name} ---")
    chain = get_grader_chain()
    relevant_documents: list[Document] = []

    for document in state.get("documents", []):
        grade = chain.invoke(
            {
                "question": state["question"],
                "document": document.page_content,
            }
        ).strip().lower()
        if grade == "yes" or grade.startswith("yes"):
            relevant_documents.append(document)

    return {**state, "documents": relevant_documents}


def decide_after_grading(state: AgentState) -> Literal["rewrite_query", "generate"]:
    documents = state.get("documents", [])
    web_searched = state.get("web_searched", False)

    if not documents and not web_searched:
        return "rewrite_query"
    return "generate"


def rewrite_query(state: AgentState) -> AgentState:
    node_name = "rewrite_query"
    print(f"--- NODE: {node_name} ---")
    rewritten_question = get_query_rewriter_chain().invoke(
        {"question": state["question"]}
    )
    return {**state, "question": rewritten_question.strip()}


def web_search(state: AgentState) -> AgentState:
    node_name = "web_search"
    print(f"--- NODE: {node_name} ---")
    max_results = int(os.getenv("TAVILY_MAX_RESULTS", "5"))
    documents = search_web(state["question"], max_results=max_results)
    return {**state, "documents": documents, "web_searched": True}


def generate(state: AgentState) -> AgentState:
    node_name = "generate"
    print(f"--- NODE: {node_name} ---")
    context = format_documents(state.get("documents", []))
    generation = get_generation_chain().invoke(
        {
            "context": context,
            "question": state["question"],
        }
    )
    return {**state, "generation": generation.strip()}


def format_documents(documents: list[Document]) -> str:
    if not documents:
        return "No context documents were provided."

    formatted_documents = []
    for index, document in enumerate(documents, start=1):
        metadata = document.metadata or {}
        source = metadata.get("source", "unknown")
        title = metadata.get("title")
        source_line = f"Source {index}: {source}"
        if title:
            source_line = f"{source_line} | Title: {title}"
        formatted_documents.append(f"{source_line}\n\n{document.page_content}")

    return "\n\n---\n\n".join(formatted_documents)


@lru_cache(maxsize=1)
def get_query_rewriter_chain():
    llm = ChatOpenAI(
        model=os.getenv("REWRITE_MODEL", "gpt-4o-mini"),
        temperature=0,
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Rewrite the user's question into a concise, specific query that is "
                "well suited for web search. Return only the rewritten query.",
            ),
            ("human", "{question}"),
        ]
    )
    return prompt | llm | StrOutputParser()


@lru_cache(maxsize=1)
def get_generation_chain():
    llm = ChatOpenAI(
        model=os.getenv("GENERATION_MODEL", "gpt-4o"),
        temperature=0,
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful assistant. Answer using ONLY the provided context. "
                "If context is insufficient, say so. Cite sources from document "
                "metadata where possible.",
            ),
            (
                "human",
                "Context:\n{context}\n\nQuestion:\n{question}",
            ),
        ]
    )
    return prompt | llm | StrOutputParser()

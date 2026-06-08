from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv
from langchain_core.documents import Document
from tavily import TavilyClient

load_dotenv()


def _get_tavily_client() -> TavilyClient:
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise RuntimeError("TAVILY_API_KEY is required for web search fallback.")
    return TavilyClient(api_key=api_key)


def _result_content(result: dict[str, Any]) -> str:
    content = result.get("content") or result.get("raw_content") or ""
    title = result.get("title")
    if title and title not in content:
        return f"{title}\n\n{content}".strip()
    return content.strip()


def search_web(query: str, max_results: int = 5) -> list[Document]:
    client = _get_tavily_client()
    response = client.search(
        query=query,
        max_results=max_results,
        include_answer=False,
        include_raw_content=False,
        search_depth="basic",
    )

    documents: list[Document] = []
    for result in response.get("results", []):
        page_content = _result_content(result)
        if not page_content:
            continue

        metadata = {
            "source": result.get("url", "unknown"),
            "title": result.get("title"),
            "score": result.get("score"),
        }
        documents.append(Document(page_content=page_content, metadata=metadata))

    return documents

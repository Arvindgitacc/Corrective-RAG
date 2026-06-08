from __future__ import annotations

import hashlib
import os
import sys
from typing import Any

import chromadb
from dotenv import load_dotenv
from langchain_community.document_loaders import WebBaseLoader
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

DEFAULT_URLS = [
    "https://docs.langchain.com/oss/python/langgraph",
    "https://docs.langchain.com/oss/python/langchain/overview",
]
DEFAULT_PERSIST_DIRECTORY = "./chroma_db"
DEFAULT_COLLECTION_NAME = "crag_docs"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"


def _sanitize_metadata(metadata: dict[str, Any]) -> dict[str, str | int | float | bool]:
    sanitized: dict[str, str | int | float | bool] = {}
    for key, value in metadata.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            sanitized[key] = value
        else:
            sanitized[key] = str(value)
    return sanitized


def _document_id(source: str, index: int, content: str) -> str:
    raw_id = f"{source}:{index}:{content}".encode("utf-8")
    return hashlib.sha256(raw_id).hexdigest()


def ingest_urls(urls: list[str]) -> int:
    if not urls:
        raise ValueError("At least one URL is required for ingestion.")

    loader = WebBaseLoader(urls)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    )
    chunks = splitter.split_documents(documents)
    if not chunks:
        return 0

    embeddings = OpenAIEmbeddings(
        model=os.getenv("OPENAI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
    )
    vectors = embeddings.embed_documents([chunk.page_content for chunk in chunks])

    client = chromadb.PersistentClient(
        path=os.getenv("CHROMA_PERSIST_DIRECTORY", DEFAULT_PERSIST_DIRECTORY)
    )
    collection = client.get_or_create_collection(
        name=os.getenv("CHROMA_COLLECTION_NAME", DEFAULT_COLLECTION_NAME),
        metadata={"hnsw:space": "cosine"},
    )

    ids = []
    metadatas = []
    contents = []
    for index, chunk in enumerate(chunks):
        source = str(chunk.metadata.get("source", "unknown"))
        ids.append(_document_id(source, index, chunk.page_content))
        metadatas.append(_sanitize_metadata(chunk.metadata))
        contents.append(chunk.page_content)

    collection.upsert(
        ids=ids,
        documents=contents,
        metadatas=metadatas,
        embeddings=vectors,
    )
    return len(chunks)


def main() -> None:
    urls = sys.argv[1:] or DEFAULT_URLS
    chunk_count = ingest_urls(urls)
    print(f"Ingested {chunk_count} chunks into ChromaDB.")


if __name__ == "__main__":
    main()

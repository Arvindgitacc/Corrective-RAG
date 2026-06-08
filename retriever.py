from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

import chromadb
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

load_dotenv()

DEFAULT_PERSIST_DIRECTORY = "./chroma_db"
DEFAULT_COLLECTION_NAME = "crag_docs"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_RETRIEVAL_K = 4


@dataclass(frozen=True)
class RetrieverConfig:
    persist_directory: str = DEFAULT_PERSIST_DIRECTORY
    collection_name: str = DEFAULT_COLLECTION_NAME
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    k: int = DEFAULT_RETRIEVAL_K


class ChromaRetriever:
    def __init__(self, config: RetrieverConfig | None = None) -> None:
        self.config = config or RetrieverConfig()
        self.client = chromadb.PersistentClient(path=self.config.persist_directory)
        self.collection = self.client.get_or_create_collection(
            name=self.config.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self.embeddings = OpenAIEmbeddings(model=self.config.embedding_model)

    def invoke(self, query: str) -> list[Document]:
        if self.collection.count() == 0:
            return []

        query_embedding = self.embeddings.embed_query(query)
        result = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=self.config.k,
            include=["documents", "metadatas", "distances"],
        )
        documents = result.get("documents", [[]])[0] or []
        metadatas = result.get("metadatas", [[]])[0] or []
        distances = result.get("distances", [[]])[0] or []

        retrieved_documents: list[Document] = []
        for page_content, metadata, distance in zip(documents, metadatas, distances):
            document_metadata = dict(metadata or {})
            document_metadata["distance"] = distance
            retrieved_documents.append(
                Document(page_content=page_content, metadata=document_metadata)
            )

        return retrieved_documents


@lru_cache(maxsize=1)
def load_retriever() -> ChromaRetriever:
    config = RetrieverConfig(
        persist_directory=os.getenv(
            "CHROMA_PERSIST_DIRECTORY",
            DEFAULT_PERSIST_DIRECTORY,
        ),
        collection_name=os.getenv("CHROMA_COLLECTION_NAME", DEFAULT_COLLECTION_NAME),
        embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
        k=int(os.getenv("RETRIEVAL_K", str(DEFAULT_RETRIEVAL_K))),
    )
    return ChromaRetriever(config)

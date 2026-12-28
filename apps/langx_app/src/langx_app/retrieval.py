from __future__ import annotations

import jieba
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_qdrant import QdrantVectorStore

from langx_app.config import LangxRagSettings
from langx_app.embeddings import create_embeddings
from langx_app.indexing import COLLECTION_NAME
from langx_app.ingestion import load_documents

DENSE_WEIGHT = 0.5
BM25_WEIGHT = 0.5


def open_vector_store(
    settings: LangxRagSettings,
) -> QdrantVectorStore:
    return QdrantVectorStore.from_existing_collection(
        embedding=create_embeddings(settings),
        path=str(settings.qdrant_path),
        collection_name=COLLECTION_NAME,
    )


def jieba_tokenize(text: str) -> list[str]:
    return [
        token
        for token in jieba.cut(text)
        if token.strip()
    ]


def create_dense_retriever(
    vector_store: QdrantVectorStore,
    settings: LangxRagSettings,
) -> Runnable:
    return vector_store.as_retriever(
        search_kwargs={"k": settings.candidate_depth},
    )


def create_bm25_retriever(
    settings: LangxRagSettings,
) -> BM25Retriever:
    documents = load_documents(settings)
    return BM25Retriever.from_documents(
        documents,
        k=settings.candidate_depth,
        preprocess_func=jieba_tokenize,
    )


def create_hybrid_retriever(
    vector_store: QdrantVectorStore,
    settings: LangxRagSettings,
) -> Runnable:
    dense_retriever = create_dense_retriever(vector_store, settings)
    bm25_retriever = create_bm25_retriever(settings)

    ensemble = EnsembleRetriever(
        retrievers=[dense_retriever, bm25_retriever],
        weights=[DENSE_WEIGHT, BM25_WEIGHT],
        c=settings.rrf_constant,
        id_key="chunk_id",
    )

    def limit_top_k(documents: list[Document]) -> list[Document]:
        return documents[: settings.default_top_k]

    return ensemble | RunnableLambda(
        limit_top_k,
        name="limit_top_k",
    )

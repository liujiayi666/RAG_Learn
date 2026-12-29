from __future__ import annotations

from collections.abc import Sequence

import jieba
from langchain_classic.retrievers import (
    EnsembleRetriever,
    ParentDocumentRetriever,
)
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_qdrant import QdrantVectorStore

from src.config import LangxRagSettings
from src.models.embeddings import create_embeddings
from src.indexing.store import active_collection_name
from src.ingestion.pipeline import (
    create_child_splitter,
    load_documents,
)
from src.retrieval.parent_store import ParentStore


def open_vector_store(
    settings: LangxRagSettings,
) -> QdrantVectorStore:
    return QdrantVectorStore.from_existing_collection(
        embedding=create_embeddings(settings),
        path=str(settings.qdrant_path),
        collection_name=active_collection_name(settings),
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
    *,
    documents: Sequence[Document] | None = None,
) -> BM25Retriever:
    source_documents = (
        list(documents)
        if documents is not None
        else load_documents(settings)
    )
    return BM25Retriever.from_documents(
        source_documents,
        k=settings.candidate_depth,
        preprocess_func=jieba_tokenize,
    )


def create_hybrid_child_retriever(
    vector_store: QdrantVectorStore,
    settings: LangxRagSettings,
    *,
    documents: Sequence[Document] | None = None,
) -> Runnable:
    dense_retriever = create_dense_retriever(vector_store, settings)
    bm25_retriever = create_bm25_retriever(
        settings,
        documents=documents,
    )

    ensemble = EnsembleRetriever(
        retrievers=[dense_retriever, bm25_retriever],
        weights=[
            settings.dense_weight,
            settings.bm25_weight,
        ],
        c=settings.rrf_constant,
        id_key="chunk_id",
    )

    def limit_top_k(documents: list[Document]) -> list[Document]:
        return documents[: settings.default_top_k]

    return ensemble | RunnableLambda(
        limit_top_k,
        name="limit_top_k",
    )


def create_parent_document_retriever(
    vector_store: QdrantVectorStore,
    settings: LangxRagSettings,
    *,
    parent_store: ParentStore,
    parent_documents: Sequence[Document],
) -> Runnable:
    dense_retriever = ParentDocumentRetriever(
        vectorstore=vector_store,
        docstore=parent_store.docstore,
        child_splitter=create_child_splitter(),
        parent_splitter=None,
        id_key="parent_id",
        search_kwargs={"k": settings.candidate_depth},
    )
    bm25_retriever = BM25Retriever.from_documents(
        list(parent_documents),
        k=settings.candidate_depth,
        preprocess_func=jieba_tokenize,
    )
    ensemble = EnsembleRetriever(
        retrievers=[dense_retriever, bm25_retriever],
        weights=[
            settings.dense_weight,
            settings.bm25_weight,
        ],
        c=settings.rrf_constant,
        id_key="parent_id",
    )

    def limit_top_k(
        documents: list[Document],
    ) -> list[Document]:
        return documents[: settings.default_top_k]

    return ensemble | RunnableLambda(
        limit_top_k,
        name="limit_top_k",
    )

from __future__ import annotations

import unittest
from unittest.mock import ANY, Mock, patch

from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from langx_app.config import LangxRagSettings
from langx_app.parent_store import ParentStore
from langx_app.retrieval import (
    BM25_WEIGHT,
    DENSE_WEIGHT,
    create_bm25_retriever,
    create_hybrid_child_retriever,
    create_parent_document_retriever,
    jieba_tokenize,
)


def make_settings() -> LangxRagSettings:
    return LangxRagSettings(
        _env_file=None,
        siliconflow_api_key="test-key",
        siliconflow_base_url="https://example.test/v1",
        embedding_model="test-embedding",
        siliconflow_chat_model="test-chat",
        default_top_k=2,
        candidate_depth=20,
        rrf_constant=60,
    )


class RetrievalTests(unittest.TestCase):
    def test_jieba_tokenizer_keeps_chinese_text_without_spaces(self) -> None:
        tokens = jieba_tokenize("天坛占地273公顷")

        self.assertTrue(tokens)
        self.assertEqual("".join(tokens), "天坛占地273公顷")

    @patch("langx_app.retrieval.EnsembleRetriever")
    @patch("langx_app.retrieval.BM25Retriever")
    @patch("langx_app.retrieval.load_documents")
    def test_hybrid_retriever_uses_official_ensemble_and_deduplicates_by_chunk_id(
        self,
        load_documents,
        bm25_class,
        ensemble_class,
    ) -> None:
        settings = make_settings()
        documents = [
            Document(
                page_content="天坛占地 273 公顷。",
                metadata={"chunk_id": "a"},
            )
        ]
        load_documents.return_value = documents
        vector_store = Mock()
        dense_retriever = RunnableLambda(lambda query: [])
        vector_store.as_retriever.return_value = dense_retriever
        bm25_retriever = RunnableLambda(lambda query: [])
        bm25_class.from_documents.return_value = bm25_retriever

        fused = [
            Document(page_content=f"doc-{index}", metadata={"chunk_id": str(index)})
            for index in range(4)
        ]
        ensemble_class.return_value = RunnableLambda(lambda query: fused)

        retriever = create_hybrid_child_retriever(
            vector_store,
            settings,
        )
        result = retriever.invoke("天坛占地多少公顷？")

        vector_store.as_retriever.assert_called_once_with(
            search_kwargs={"k": 20}
        )
        bm25_class.from_documents.assert_called_once_with(
            documents,
            k=20,
            preprocess_func=jieba_tokenize,
        )
        ensemble_class.assert_called_once_with(
            retrievers=[dense_retriever, bm25_retriever],
            weights=[DENSE_WEIGHT, BM25_WEIGHT],
            c=60,
            id_key="chunk_id",
        )
        self.assertEqual(result, fused[:2])

    @patch("langx_app.retrieval.EnsembleRetriever")
    @patch("langx_app.retrieval.BM25Retriever")
    @patch("langx_app.retrieval.ParentDocumentRetriever")
    def test_parent_document_retriever_uses_official_parent_expansion_and_parent_bm25(
        self,
        parent_retriever_class,
        bm25_class,
        ensemble_class,
    ) -> None:
        settings = make_settings()
        parents = [
            Document(
                id=f"parent-{index}",
                page_content=f"完整章节 {index}",
                metadata={
                    "document_kind": "parent",
                    "parent_id": f"parent-{index}",
                },
            )
            for index in range(4)
        ]
        parent_store = ParentStore(parents)
        vector_store = Mock()
        dense_parent_retriever = RunnableLambda(
            lambda query: [parents[0]]
        )
        parent_retriever_class.return_value = dense_parent_retriever
        bm25_parent_retriever = RunnableLambda(
            lambda query: [parents[1]]
        )
        bm25_class.from_documents.return_value = bm25_parent_retriever
        ensemble_class.return_value = RunnableLambda(
            lambda query: parents
        )

        retriever = create_parent_document_retriever(
            vector_store,
            settings,
            parent_store=parent_store,
            parent_documents=parents,
        )
        result = retriever.invoke("天坛占地多少公顷？")

        parent_retriever_class.assert_called_once_with(
            vectorstore=vector_store,
            docstore=parent_store.docstore,
            child_splitter=ANY,
            parent_splitter=None,
            id_key="parent_id",
            search_kwargs={"k": 20},
        )
        bm25_class.from_documents.assert_called_once_with(
            parents,
            k=20,
            preprocess_func=jieba_tokenize,
        )
        ensemble_class.assert_called_once_with(
            retrievers=[
                dense_parent_retriever,
                bm25_parent_retriever,
            ],
            weights=[DENSE_WEIGHT, BM25_WEIGHT],
            c=60,
            id_key="parent_id",
        )
        self.assertEqual(result, parents[:2])

    def test_bm25_retriever_builds_from_catalog_documents(self) -> None:
        retriever = create_bm25_retriever(make_settings())

        results = retriever.invoke("天坛占地多少公顷？")

        self.assertTrue(results)
        self.assertTrue(
            all("chunk_id" in document.metadata for document in results)
        )


if __name__ == "__main__":
    unittest.main()

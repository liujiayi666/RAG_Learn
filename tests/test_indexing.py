from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.documents import Document
from qdrant_client import QdrantClient

from src.config import LangxRagSettings
from src.indexing import (
    COLLECTION_NAME,
    apply_index_changes,
    build_vector_store,
    point_id_for_chunk,
    prepare_documents,
)


class FakeEmbeddingModel:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.texts: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self.fail:
            raise RuntimeError("embedding failed")
        self.texts.extend(texts)
        return [
            [
                float(value) / 255
                for value in hashlib.sha256(text.encode()).digest()[:4]
            ]
            for text in texts
        ]


def make_settings(root: Path | str = "/tmp/langchain-app-test") -> LangxRagSettings:
    root_path = Path(root)
    return LangxRagSettings(
        _env_file=None,
        project_root=root_path,
        siliconflow_api_key="test-key",
        siliconflow_base_url="https://example.test/v1",
        embedding_model="test-embedding",
        siliconflow_chat_model="test-chat",
        qdrant_path=root_path / "qdrant",
    )


def make_document(
    chunk_id: str,
    content: str,
    *,
    doc_id: str | None = None,
) -> Document:
    return Document(
        page_content=content,
        metadata={
            "chunk_id": chunk_id,
            "doc_id": doc_id or chunk_id,
        },
    )


class IndexingTests(unittest.TestCase):
    def test_point_id_is_stable_uuid(self) -> None:
        self.assertEqual(
            point_id_for_chunk("chunk-a"),
            point_id_for_chunk("chunk-a"),
        )
        self.assertNotEqual(
            point_id_for_chunk("chunk-a"),
            point_id_for_chunk("chunk-b"),
        )

    def test_prepare_documents_preserves_content_and_metadata(self) -> None:
        source = make_document("chunk-a", "天坛占地273公顷。")
        prepared = prepare_documents([source])

        self.assertEqual(prepared[0].page_content, source.page_content)
        self.assertEqual(prepared[0].metadata, source.metadata)
        self.assertEqual(prepared[0].id, point_id_for_chunk("chunk-a"))

    def test_prepare_documents_rejects_missing_chunk_id(self) -> None:
        with self.assertRaisesRegex(ValueError, "chunk_id"):
            prepare_documents([Document(page_content="text", metadata={})])

    @patch("src.indexing.store.QdrantVectorStore.from_existing_collection")
    @patch("src.indexing.store.create_embeddings")
    def test_build_vector_store_attaches_to_fixed_collection(
        self,
        create_embeddings,
        from_existing_collection,
    ) -> None:
        settings = make_settings()
        store = build_vector_store(settings)

        create_embeddings.assert_called_once_with(settings)
        from_existing_collection.assert_called_once_with(
            embedding=create_embeddings.return_value,
            path=str(settings.qdrant_path),
            collection_name=COLLECTION_NAME,
        )
        self.assertIs(store, from_existing_collection.return_value)

    def test_updates_points_inside_the_same_collection(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            settings = make_settings(temporary_directory)
            client = QdrantClient(path=str(settings.qdrant_path))
            try:
                first_model = FakeEmbeddingModel()
                first = apply_index_changes(
                    settings,
                    affected_documents=[
                        make_document("a-chunk", "甲文档内容。", doc_id="a"),
                        make_document("b1-chunk", "乙第一段。", doc_id="b"),
                        make_document("b2-chunk", "乙第二段。", doc_id="b"),
                    ],
                    old_chunk_ids_by_doc={},
                    deleted_chunk_ids=[],
                    embedding_model=first_model,
                    client=client,
                )
                self.assertEqual(first.embedded_chunk_count, 3)
                self.assertEqual(first.upserted_point_count, 3)

                second_model = FakeEmbeddingModel()
                second = apply_index_changes(
                    settings,
                    affected_documents=[
                        make_document("b1-chunk", "乙第一段。", doc_id="b"),
                        make_document("b2-new", "乙第二段已修改。", doc_id="b"),
                    ],
                    old_chunk_ids_by_doc={
                        "b": ("b1-chunk", "b2-chunk"),
                    },
                    deleted_chunk_ids=[],
                    embedding_model=second_model,
                    client=client,
                )
                self.assertEqual(second_model.texts, ["乙第二段已修改。"])
                self.assertEqual(second.reused_chunk_count, 1)
                self.assertEqual(second.embedded_chunk_count, 1)
                self.assertEqual(second.upserted_point_count, 2)
                self.assertEqual(second.deleted_point_count, 1)
                self.assertEqual(
                    client.count(
                        collection_name=COLLECTION_NAME,
                        exact=True,
                    ).count,
                    3,
                )

                deletion_model = FakeEmbeddingModel()
                deletion = apply_index_changes(
                    settings,
                    affected_documents=[],
                    old_chunk_ids_by_doc={},
                    deleted_chunk_ids=["a-chunk"],
                    embedding_model=deletion_model,
                    client=client,
                )
                self.assertEqual(deletion_model.texts, [])
                self.assertEqual(deletion.deleted_point_count, 1)
                self.assertEqual(
                    client.count(
                        collection_name=COLLECTION_NAME,
                        exact=True,
                    ).count,
                    2,
                )

                with self.assertRaisesRegex(
                    RuntimeError,
                    "embedding failed",
                ):
                    apply_index_changes(
                        settings,
                        affected_documents=[
                            make_document(
                                "b3-new",
                                "失败内容。",
                                doc_id="b",
                            )
                        ],
                        old_chunk_ids_by_doc={
                            "b": ("b1-chunk", "b2-new"),
                        },
                        deleted_chunk_ids=[],
                        embedding_model=FakeEmbeddingModel(fail=True),
                        client=client,
                    )
                self.assertEqual(
                    client.count(
                        collection_name=COLLECTION_NAME,
                        exact=True,
                    ).count,
                    2,
                )
            finally:
                client.close()


if __name__ == "__main__":
    unittest.main()

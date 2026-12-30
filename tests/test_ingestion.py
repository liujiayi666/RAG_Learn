from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.config import LangxRagSettings
from src.ingestion import (
    IngestionError,
    load_corpus,
    load_documents,
)
from src.ingestion.pdf import PdfLoadError, load_pdf_text

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def make_settings() -> LangxRagSettings:
    return LangxRagSettings(
        _env_file=None,
        siliconflow_api_key="test-key",
        siliconflow_base_url="https://example.test/v1",
        embedding_model="test-embedding",
        siliconflow_chat_model="test-chat",
    )


class IngestionTests(unittest.TestCase):
    def test_loads_repository_catalog_into_langchain_chunks(self) -> None:
        documents = load_documents(make_settings())

        self.assertEqual(len({doc.metadata["doc_id"] for doc in documents}), 13)
        self.assertEqual(len(documents), 55)
        self.assertEqual(
            len({doc.metadata["chunk_id"] for doc in documents}),
            len(documents),
        )
        self.assertEqual(
            len({doc.id for doc in documents}),
            len(documents),
        )
        self.assertTrue(
            all(doc.metadata["token_count"] <= 300 for doc in documents)
        )

        forbidden_history_chunks = [
            doc
            for doc in documents
            if doc.metadata["doc_id"] == "forbidden-city-history"
        ]

        self.assertTrue(forbidden_history_chunks)
        self.assertTrue(
            all(
                doc.metadata["attraction"] == "forbidden_city"
                and doc.metadata["category"] == "history"
                and doc.metadata["h1"]
                and doc.metadata["h2"]
                for doc in forbidden_history_chunks
            )
        )

        pdf_chunks = [
            doc
            for doc in documents
            if doc.metadata["doc_id"] == "beijing-museum-introduction"
        ]
        self.assertEqual(len(pdf_chunks), 7)
        self.assertTrue(
            all(
                doc.metadata["media_type"] == "application/pdf"
                and doc.metadata["attraction"] == "beijing"
                and doc.metadata["category"] == "culture"
                and "北京博物馆简介合集"
                in doc.page_content
                for doc in pdf_chunks[:1]
            )
        )
        self.assertTrue(
            all(
                doc.page_content.startswith(
                    f"# {doc.metadata['h1']}\n"
                    f"## {doc.metadata['h2']}\n\n"
                )
                for doc in forbidden_history_chunks
            )
        )

    def test_chunk_ids_are_stable(self) -> None:
        first = load_documents(make_settings())
        second = load_documents(make_settings())

        self.assertEqual(
            [doc.id for doc in first],
            [doc.id for doc in second],
        )
        self.assertEqual(
            [doc.metadata["chunk_id"] for doc in first],
            [doc.metadata["chunk_id"] for doc in second],
        )

    def test_pdf_loader_extracts_all_native_text_pages(self) -> None:
        path = (
            PROJECT_ROOT
            / "knowledge_base"
            / "travel_guides"
            / "beijing_museum.pdf"
        )

        text = load_pdf_text(path)

        self.assertIn("北京博物馆简介合集", text)
        self.assertIn("故宫博物院", text)
        self.assertIn("北京汽车博物馆", text)
        self.assertIn("纯文本 PDF 解析练习材料", text)

        with tempfile.TemporaryDirectory() as directory:
            empty_pdf = Path(directory) / "empty.pdf"
            from pypdf import PdfWriter

            writer = PdfWriter()
            writer.add_blank_page(width=100, height=100)
            with empty_pdf.open("wb") as file:
                writer.write(file)

            with self.assertRaisesRegex(PdfLoadError, "原生文本层"):
                load_pdf_text(empty_pdf)

    def test_parent_sections_keep_original_content_and_link_all_children(
        self,
    ) -> None:
        corpus = load_corpus(make_settings())

        self.assertTrue(corpus.parents)
        self.assertTrue(
            all(
                parent.page_content.strip()
                and parent.metadata["parent_id"]
                and parent.metadata["document_revision_id"]
                for parent in corpus.parents
            )
        )
        self.assertTrue(
            all(
                child.metadata["parent_id"]
                and child.metadata["document_revision_id"]
                for child in corpus.children
            )
        )

        long_section_children = [
            child
            for child in corpus.children
            if child.metadata["doc_id"] == "forbidden-city-history"
            and child.metadata["section_index"] == 1
        ]
        self.assertEqual(len(long_section_children), 2)
        self.assertEqual(
            {child.metadata["parent_id"] for child in long_section_children},
            {long_section_children[0].metadata["parent_id"]},
        )
        parent_id = long_section_children[0].metadata["parent_id"]
        parent = next(
            item
            for item in corpus.parents
            if item.metadata["parent_id"] == parent_id
        )
        self.assertIn("紫禁城", parent.page_content)
        self.assertIn("186 万件", parent.page_content)
        self.assertEqual(parent.page_content.count("紫禁城于明永乐"), 1)
        self.assertEqual(parent.page_content.count("186 万件"), 1)

    def test_matches_legacy_canonical_heading_layout(self) -> None:
        corpus = load_corpus(make_settings())

        parent = next(
            item
            for item in corpus.parents
            if item.metadata["doc_id"] == "forbidden-city-history"
            and item.metadata["h2"] == "故宫与故宫博物院"
        )

        self.assertTrue(
            parent.page_content.startswith(
                "# 故宫概况与历史沿革\n"
                "## 故宫与故宫博物院\n\n"
                "故宫博物院以"
            )
        )
        self.assertIn("1925 年 10 月 10 日", parent.page_content)
        self.assertIn("。  \n“故宫”", parent.page_content)

        section_children = [
            child
            for child in corpus.children
            if child.metadata["parent_id"] == parent.metadata["parent_id"]
        ]
        self.assertTrue(section_children)
        self.assertTrue(
            all(
                child.page_content.startswith(
                    "# 故宫概况与历史沿革\n"
                    "## 故宫与故宫博物院\n\n"
                )
                for child in section_children
            )
        )

    def test_rejects_unsupported_media_type(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            repository_root = Path(temporary_directory)
            (repository_root / "catalog").mkdir()
            (repository_root / "raw").mkdir()
            (repository_root / "raw" / "notes.txt").write_text(
                "测试资料",
                encoding="utf-8",
            )
            (repository_root / "catalog" / "catalog.yaml").write_text(
                """schema_version: 1
documents:
  plain:
    title: 纯文本
    content_uri: raw/notes.txt
    media_type: text/plain
    source: https://example.test
""",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(IngestionError, "不支持媒体类型"):
                load_documents(
                    make_settings(),
                    repository_root=repository_root,
                )


if __name__ == "__main__":
    unittest.main()

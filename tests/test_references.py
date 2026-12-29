from __future__ import annotations

import unittest

from langchain_core.documents import Document

from src.retrieval.parent_store import ParentStore
from src.workflow.references import (
    build_citation_result,
    extract_citation_ids,
)


def make_documents() -> list[Document]:
    return [
        Document(
            page_content="天坛占地 273 公顷。",
            metadata={
                "doc_id": "temple-history",
                "document_id": "temple-history",
                "document_revision_id": "revision-temple",
                "parent_id": "parent-temple",
                "chunk_id": "chunk-1",
                "citation_scope": "child",
                "title": "天坛概况与历史沿革",
                "h2": "从皇家祭坛到世界文化遗产",
                "source": "https://example.test/temple",
                "last_verified_at": "2026-12-18",
            },
        ),
        Document(
            page_content="颐和园前身是清漪园。",
            metadata={
                "doc_id": "summer-palace-history",
                "document_id": "summer-palace-history",
                "document_revision_id": "revision-palace",
                "parent_id": "parent-palace",
                "chunk_id": "chunk-2",
                "title": "颐和园概况与历史沿革",
                "h1": "颐和园概况与历史沿革",
                "source": "https://example.test/palace",
            },
        ),
    ]


def make_parent_store() -> ParentStore:
    return ParentStore(
        [
            Document(
                id="parent-temple",
                page_content="天坛完整章节内容。",
                metadata={
                    "parent_id": "parent-temple",
                    "document_id": "temple-history",
                    "document_revision_id": "revision-temple",
                    "section_index": 0,
                },
            ),
            Document(
                id="parent-palace",
                page_content="颐和园完整章节内容。",
                metadata={
                    "parent_id": "parent-palace",
                    "document_id": "summer-palace-history",
                    "document_revision_id": "revision-palace",
                    "section_index": 0,
                },
            ),
        ]
    )


class ReferenceTests(unittest.TestCase):
    def test_extracts_unique_citation_ids_in_first_appearance_order(self) -> None:
        self.assertEqual(
            extract_citation_ids("事实二 [2]，事实一 [1]，再次引用 [2]。"),
            [2, 1],
        )

    def test_builds_references_from_cited_documents(self) -> None:
        result = build_citation_result(
            "天坛占地 273 公顷 [1]。颐和园前身是清漪园 [2]。",
            make_documents(),
            parent_store=make_parent_store(),
        )

        self.assertEqual(result.citation_ids, (1, 2))
        self.assertEqual(result.warnings, ())
        self.assertEqual(
            result.references[0],
            {
                "number": 1,
                "document_id": "temple-history",
                "document_revision_id": "revision-temple",
                "parent_id": "parent-temple",
                "chunk_id": "chunk-1",
                "citation_scope": "child",
                "title": "天坛概况与历史沿革",
                "section": "从皇家祭坛到世界文化遗产",
                "source": "https://example.test/temple",
                "last_verified_at": "2026-12-18",
                "matched_content": "天坛占地 273 公顷。",
                "parent_content": "天坛完整章节内容。",
            },
        )
        self.assertEqual(result.references[1]["section"], "颐和园概况与历史沿革")
        self.assertEqual(result.references[1]["last_verified_at"], "")

    def test_invalid_citation_is_removed_and_reported(self) -> None:
        result = build_citation_result(
            "天坛占地 273 公顷 [1]。不存在的事实 [9]。",
            make_documents(),
            parent_store=make_parent_store(),
        )

        self.assertEqual(result.answer, "天坛占地 273 公顷 [1]。不存在的事实。")
        self.assertEqual(result.citation_ids, (1,))
        self.assertEqual(len(result.references), 1)
        self.assertEqual(
            result.warnings,
            ("模型引用了不存在的证据编号：[9]",),
        )

    def test_missing_citation_reports_warning_without_fabricating_references(
        self,
    ) -> None:
        result = build_citation_result(
            "天坛占地 273 公顷。",
            make_documents(),
            parent_store=make_parent_store(),
        )

        self.assertEqual(result.citation_ids, ())
        self.assertEqual(result.references, ())
        self.assertEqual(
            result.warnings,
            ("回答中没有可验证的证据引用",),
        )

    def test_parent_document_mode_creates_parent_level_reference(self) -> None:
        parent = Document(
            id="parent-palace",
            page_content="颐和园完整章节内容。",
            metadata={
                "document_kind": "parent",
                "document_id": "summer-palace-history",
                "document_revision_id": "revision-palace",
                "parent_id": "parent-palace",
                "title": "颐和园概况与历史沿革",
                "h2": "清漪园的始建",
                "source": "https://example.test/palace",
            },
        )

        result = build_citation_result(
            "颐和园前身是清漪园 [1]。",
            [parent],
        )

        reference = result.references[0]
        self.assertEqual(reference["citation_scope"], "parent")
        self.assertIsNone(reference["chunk_id"])
        self.assertEqual(
            reference["matched_content"],
            "颐和园完整章节内容。",
        )
        self.assertEqual(
            reference["parent_content"],
            "颐和园完整章节内容。",
        )
        self.assertEqual(result.warnings, ())


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import unittest

from langchain_core.documents import Document

from src.retrieval.parent_store import ParentStore


class ParentStoreTests(unittest.TestCase):
    def test_resolves_parent_from_legacy_index_metadata(self) -> None:
        parent = Document(
            id="parent-1",
            page_content="从皇宫到公共博物馆的完整章节",
            metadata={
                "parent_id": "parent-1",
                "document_id": "forbidden-city-history",
                "document_revision_id": "revision-1",
                "section_index": 1,
            },
        )
        legacy_child = Document(
            page_content="命中的 Child",
            metadata={
                "doc_id": "forbidden-city-history",
                "section_index": 1,
                "part_index": 0,
                "chunk_id": "chunk-1",
            },
        )
        store = ParentStore([parent])

        resolved = store.get_for_chunk(legacy_child)

        self.assertIs(resolved, parent)
        self.assertEqual(
            store.revision_for_chunk(legacy_child),
            "revision-1",
        )


if __name__ == "__main__":
    unittest.main()

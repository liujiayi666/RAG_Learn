from __future__ import annotations

from collections.abc import Sequence

from langchain_core.documents import Document
from langchain_core.stores import InMemoryStore


class ParentStore:
    """按 parent_id 保存完整 Section，并支持从 Child 反查 Parent。"""

    def __init__(
        self,
        parents: Sequence[Document] = (),
    ) -> None:
        self._store: InMemoryStore[str, Document] = InMemoryStore()
        self._parent_id_by_section: dict[tuple[str, int], str] = {}

        if parents:
            values: list[tuple[str, Document]] = []

            for parent in parents:
                metadata = parent.metadata
                parent_id = str(metadata.get("parent_id", ""))
                document_id = str(
                    metadata.get("document_id")
                    or metadata.get("doc_id")
                    or ""
                )
                section_index = metadata.get("section_index")

                if not parent_id:
                    continue

                values.append((parent_id, parent))

                if (
                    document_id
                    and isinstance(section_index, int)
                ):
                    self._parent_id_by_section[
                        (document_id, section_index)
                    ] = parent_id

            self._store.mset(values)

    @property
    def docstore(self) -> InMemoryStore[str, Document]:
        return self._store

    def get_for_chunk(
        self,
        chunk: Document,
    ) -> Document | None:
        metadata = chunk.metadata
        parent_id = metadata.get("parent_id")

        if not isinstance(parent_id, str) or not parent_id:
            document_id = str(
                metadata.get("document_id")
                or metadata.get("doc_id")
                or ""
            )
            section_index = metadata.get("section_index")
            if isinstance(section_index, int):
                parent_id = self._parent_id_by_section.get(
                    (document_id, section_index)
                )

        if not isinstance(parent_id, str) or not parent_id:
            return None

        return self._store.mget([parent_id])[0]

    def revision_for_chunk(
        self,
        chunk: Document,
    ) -> str:
        metadata = chunk.metadata
        raw_revision = metadata.get("document_revision_id")
        if isinstance(raw_revision, str) and raw_revision:
            return raw_revision

        parent = self.get_for_chunk(chunk)
        if parent is None:
            return ""

        parent_revision = parent.metadata.get(
            "document_revision_id",
            "",
        )
        return str(parent_revision)

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from langchain_core.documents import Document

from src.retrieval.parent_store import ParentStore

_CITATION_PATTERN = re.compile(r"\[(\d+)\]")


@dataclass(frozen=True, slots=True)
class CitationResult:
    answer: str
    references: tuple[dict[str, object], ...]
    citation_ids: tuple[int, ...]
    warnings: tuple[str, ...]


def extract_citation_ids(answer: str) -> list[int]:
    ordered: dict[int, None] = {}

    for match in _CITATION_PATTERN.finditer(answer):
        ordered[int(match.group(1))] = None

    return list(ordered)


def _reference_from_document(
    number: int,
    document: Document,
    parent: Document | None,
    document_revision_id: str,
    citation_scope: str,
) -> dict[str, object]:
    metadata = document.metadata
    parent_metadata = parent.metadata if parent is not None else {}
    return {
        "number": number,
        "document_id": str(
            metadata.get("document_id")
            or metadata.get("doc_id")
            or ""
        ),
        "document_revision_id": document_revision_id,
        "parent_id": str(
            metadata.get("parent_id")
            or parent_metadata.get("parent_id")
            or ""
        ),
        "chunk_id": (
            None
            if citation_scope == "parent"
            else str(metadata.get("chunk_id", ""))
        ),
        "citation_scope": citation_scope,
        "title": str(metadata.get("title", "未知标题")),
        "section": str(
            metadata.get("h2")
            or metadata.get("h1")
            or "未标注章节"
        ),
        "source": str(metadata.get("source", "")),
        "last_verified_at": str(
            metadata.get("last_verified_at", "")
        ),
        "matched_content": document.page_content,
        "parent_content": (
            parent.page_content
            if parent is not None
            else ""
        ),
    }


def build_citation_result(
    answer: str,
    documents: Sequence[Document],
    *,
    parent_store: ParentStore | None = None,
) -> CitationResult:
    cited_ids = extract_citation_ids(answer)
    document_count = len(documents)
    valid_ids = [
        number
        for number in cited_ids
        if 1 <= number <= document_count
    ]
    invalid_ids = [
        number
        for number in cited_ids
        if number < 1 or number > document_count
    ]

    warnings: list[str] = []
    references_list: list[dict[str, object]] = []

    for number in sorted(valid_ids):
        document = documents[number - 1]
        is_parent_document = (
            document.metadata.get("document_kind") == "parent"
        )

        if is_parent_document:
            parent = document
            revision_id = str(
                document.metadata.get("document_revision_id", "")
            )
            citation_scope = "parent"
        else:
            parent = (
                parent_store.get_for_chunk(document)
                if parent_store is not None
                else None
            )
            revision_id = (
                parent_store.revision_for_chunk(document)
                if parent_store is not None
                else str(
                    document.metadata.get(
                        "document_revision_id",
                        "",
                    )
                )
            )
            citation_scope = "child"

        references_list.append(
            _reference_from_document(
                number,
                document,
                parent,
                revision_id,
                citation_scope,
            )
        )

        if citation_scope == "child" and parent is None:
            warnings.append(
                f"引用 [{number}] 未找到对应的 Parent 内容"
            )

    references = tuple(references_list)

    if invalid_ids:
        invalid_labels = "、".join(
            f"[{number}]"
            for number in invalid_ids
        )
        warnings.append(
            f"模型引用了不存在的证据编号：{invalid_labels}"
        )

    if not valid_ids:
        warnings.append("回答中没有可验证的证据引用")

    cleaned_answer = answer
    if invalid_ids:
        invalid_set = set(invalid_ids)
        cleaned_answer = _CITATION_PATTERN.sub(
            lambda match: (
                match.group(0)
                if int(match.group(1)) not in invalid_set
                else ""
            ),
            answer,
        )
        cleaned_answer = re.sub(
            r"[ \t]{2,}",
            " ",
            cleaned_answer,
        ).strip()
        cleaned_answer = re.sub(
            r"[ \t]+([，。！？；：、,.!?;:])",
            r"\1",
            cleaned_answer,
        )

    return CitationResult(
        answer=cleaned_answer,
        references=references,
        citation_ids=tuple(sorted(valid_ids)),
        warnings=tuple(warnings),
    )

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from tiktoken import get_encoding

from src.config import LangxRagSettings
from src.ids import point_id_for_chunk
from src.ingestion.pdf import PdfLoadError, load_pdf_text


class IngestionError(RuntimeError):
    """源资料不满足 LangChain ingestion 约束时抛出。"""


@dataclass(frozen=True, slots=True)
class LoadedCorpus:
    children: tuple[Document, ...]
    parents: tuple[Document, ...]


def _required_text(
    entry: dict[str, Any],
    key: str,
    *,
    doc_id: str,
) -> str:
    value = entry.get(key)

    if not isinstance(value, str) or not value.strip():
        raise IngestionError(f"{doc_id} 缺少有效 {key}")

    return value.strip()


def _chunk_id(
    *,
    doc_id: str,
    section_index: int,
    part_index: int,
    content: str,
) -> str:
    identity = (
        f"{doc_id}\0{section_index}\0{part_index}\0{content}"
    ).encode()
    return hashlib.sha256(identity).hexdigest()


def _document_revision_id(
    *,
    document_id: str,
    content_sha256: str,
) -> str:
    identity = f"{document_id}\0{content_sha256}".encode()
    return hashlib.sha256(identity).hexdigest()


def _parent_id(
    *,
    document_revision_id: str,
    section_index: int,
) -> str:
    identity = f"{document_revision_id}\0{section_index}".encode()
    return hashlib.sha256(identity).hexdigest()


def create_child_splitter(
    *,
    chunk_size: int = 300,
    chunk_overlap: int = 40,
) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        keep_separator=True,
    )


def _section_header(
    *,
    title: str,
    heading: str | None,
) -> str:
    """Build a canonical Markdown heading context independent of the splitter."""

    return (
        f"# {title}\n## {heading}\n\n"
        if heading
        else f"# {title}\n\n"
    )


def load_corpus(
    settings: LangxRagSettings,
    *,
    repository_root: Path | None = None,
    doc_ids: set[str] | None = None,
    skip_missing: bool = False,
) -> LoadedCorpus:
    repository_root = repository_root or settings.repository_root
    catalog_path = repository_root / "catalog" / "catalog.yaml"

    catalog = yaml.safe_load(catalog_path.read_text(encoding="utf-8"))

    if not isinstance(catalog, dict):
        raise IngestionError("Catalog 根节点必须是对象")

    entries = catalog.get("documents")

    if not isinstance(entries, dict) or not entries:
        raise IngestionError("Catalog 缺少 documents")

    markdown_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[
            ("#", "h1"),
            ("##", "h2"),
        ],
        strip_headers=True,
    )

    encoding = get_encoding("cl100k_base")
    children: list[Document] = []
    parents: list[Document] = []

    selected_entries = [
        (doc_id, entry)
        for doc_id, entry in entries.items()
        if doc_ids is None or doc_id in doc_ids
    ]

    for doc_id, entry in selected_entries:
        if not isinstance(entry, dict):
            raise IngestionError(f"{doc_id} 必须是对象")

        media_type = _required_text(
            entry,
            "media_type",
            doc_id=doc_id,
        )

        if media_type not in {"text/markdown", "application/pdf"}:
            raise IngestionError(
                f"{doc_id} 不支持媒体类型：{media_type}"
            )

        content_uri = _required_text(
            entry,
            "content_uri",
            doc_id=doc_id,
        )
        source_path = repository_root / content_uri
        if not source_path.is_file():
            if skip_missing:
                continue
            raise IngestionError(f"{doc_id} 的资料文件不存在：{content_uri}")
        if media_type == "application/pdf":
            try:
                raw_text = load_pdf_text(source_path).strip()
            except PdfLoadError as error:
                raise IngestionError(str(error)) from error
        else:
            raw_text = source_path.read_text(encoding="utf-8").strip()

        if not raw_text:
            raise IngestionError(f"{doc_id} 正文为空")

        content_sha256 = hashlib.sha256(
            raw_text.encode("utf-8")
        ).hexdigest()
        document_revision_id = _document_revision_id(
            document_id=doc_id,
            content_sha256=content_sha256,
        )
        base_metadata: dict[str, Any] = {
            "doc_id": doc_id,
            "document_id": doc_id,
            "document_revision_id": document_revision_id,
            "title": _required_text(
                entry,
                "title",
                doc_id=doc_id,
            ),
            "media_type": media_type,
            "source": _required_text(
                entry,
                "source",
                doc_id=doc_id,
            ),
            "content_sha256": content_sha256,
        }

        for optional_key in (
            "attraction",
            "category",
            "last_verified_at",
            "review_after",
        ):
            if optional_key in entry:
                base_metadata[optional_key] = str(entry[optional_key])

        sections = markdown_splitter.split_text(raw_text)

        for section_index, section in enumerate(sections):
            if not section.page_content.strip():
                continue

            header = _section_header(
                title=base_metadata["title"],
                heading=section.metadata.get("h2"),
            )
            body = section.page_content.strip()
            section_content = f"{header}{body}"

            section.page_content = section_content
            parent_id = _parent_id(
                document_revision_id=document_revision_id,
                section_index=section_index,
            )

            section.metadata = {
                **base_metadata,
                **section.metadata,
            }
            parent_metadata = {
                **section.metadata,
                "document_kind": "parent",
                "parent_id": parent_id,
                "section_index": section_index,
            }
            parents.append(
                Document(
                    id=parent_id,
                    page_content=section_content,
                    metadata=parent_metadata,
                )
            )

            header_tokens = len(
                encoding.encode(
                    header,
                    disallowed_special=(),
                )
            )
            available_tokens = 300 - header_tokens
            if available_tokens <= 0:
                raise IngestionError(
                    f"{doc_id} 的标题上下文超过 Token 预算"
                )

            splitter = create_child_splitter(
                chunk_size=available_tokens,
                chunk_overlap=min(40, available_tokens // 4),
            )

            for part_index, part in enumerate(
                splitter.split_text(body)
            ):
                part_content = part.strip()
                if not part_content:
                    continue
                content = f"{header}{part_content}"

                token_count = len(
                    encoding.encode(
                        content,
                        disallowed_special=(),
                    )
                )
                chunk_id = _chunk_id(
                    doc_id=doc_id,
                    section_index=section_index,
                    part_index=part_index,
                    content=content,
                )

                metadata = {
                    **section.metadata,
                    "document_kind": "child",
                    "parent_id": parent_id,
                    "section_index": section_index,
                    "part_index": part_index,
                    "token_count": token_count,
                    "chunk_id": chunk_id,
                }

                children.append(
                    Document(
                        id=point_id_for_chunk(chunk_id),
                        page_content=content,
                        metadata=metadata,
                    )
                )

    return LoadedCorpus(
        children=tuple(children),
        parents=tuple(parents),
    )


def load_documents(
    settings: LangxRagSettings,
    *,
    repository_root: Path | None = None,
    doc_ids: set[str] | None = None,
    skip_missing: bool = False,
) -> list[Document]:
    return list(
        load_corpus(
            settings,
            repository_root=repository_root,
            doc_ids=doc_ids,
            skip_missing=skip_missing,
        ).children
    )

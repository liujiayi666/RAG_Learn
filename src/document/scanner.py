from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import yaml

from src.config import LangxRagSettings
from src.document.hasher import sha256_file

SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt", ".pdf"}


class DocumentScanError(RuntimeError):
    """Catalog 或本地文档布局无效时抛出。"""


@dataclass(frozen=True)
class ScannedDocument:
    doc_id: str
    relative_path: str
    sha256: str
    catalog_entry_sha256: str
    size_bytes: int
    mtime_ns: int


@dataclass(frozen=True)
class ScanResult:
    documents: tuple[ScannedDocument, ...]
    missing: tuple[str, ...]
    unregistered: tuple[str, ...]


@dataclass(frozen=True)
class CatalogDocument:
    doc_id: str
    content_uri: str
    raw_entry: dict[str, object]


@dataclass(frozen=True)
class CatalogSnapshot:
    content_roots: tuple[str, ...]
    documents: tuple[CatalogDocument, ...]


def _load_catalog(path: Path) -> CatalogSnapshot:
    raw_payload: object = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw_payload, dict):
        raise DocumentScanError("Catalog 根节点必须是对象")

    raw_documents_value: object = raw_payload.get("documents")
    if (
        not isinstance(raw_documents_value, dict)
        or not raw_documents_value
    ):
        raise DocumentScanError("Catalog 缺少 documents")
    raw_documents = cast(dict[object, object], raw_documents_value)

    raw_roots_value: object = raw_payload.get("content_roots")
    if raw_roots_value is None:
        roots: tuple[str, ...] = ("knowledge_base",)
    elif isinstance(raw_roots_value, list) and all(
        isinstance(item, str) and item.strip()
        for item in cast(list[object], raw_roots_value)
    ):
        roots = tuple(
            item.strip()
            for item in cast(list[str], raw_roots_value)
        )
    else:
        raise DocumentScanError("Catalog content_roots 必须是字符串列表")

    documents: list[CatalogDocument] = []
    for raw_doc_id, raw_entry_value in raw_documents.items():
        if not isinstance(raw_doc_id, str) or not raw_doc_id.strip():
            raise DocumentScanError("Catalog document id 必须是非空字符串")
        if not isinstance(raw_entry_value, dict):
            raise DocumentScanError(f"{raw_doc_id} 必须是对象")
        raw_entry = cast(dict[str, object], raw_entry_value)
        raw_uri: object = raw_entry.get("content_uri")
        if not isinstance(raw_uri, str) or not raw_uri.strip():
            raise DocumentScanError(f"{raw_doc_id} 缺少 content_uri")
        documents.append(
            CatalogDocument(
                doc_id=raw_doc_id.strip(),
                content_uri=raw_uri.strip(),
                raw_entry=dict(raw_entry),
            )
        )

    return CatalogSnapshot(
        content_roots=roots,
        documents=tuple(documents),
    )


def scan_local_documents(
    settings: LangxRagSettings,
) -> ScanResult:
    root = settings.repository_root
    catalog_path = root / "catalog" / "catalog.yaml"
    catalog = _load_catalog(catalog_path)

    scanned: list[ScannedDocument] = []
    missing: list[str] = []
    registered_paths: set[str] = set()

    for entry in catalog.documents:
        doc_id = entry.doc_id
        relative_path = entry.content_uri
        registered_paths.add(relative_path)
        path = root / relative_path
        if not path.is_file():  # 已登记（catalog有）但本地文件不存在
            missing.append(doc_id)
            continue

        stat = path.stat()
        catalog_entry_sha256 = hashlib.sha256(
            json.dumps(
                entry.raw_entry,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                default=str,
            ).encode("utf-8")
        ).hexdigest()
        scanned.append(
            ScannedDocument(
                doc_id=doc_id,
                relative_path=relative_path,
                sha256=sha256_file(path),
                catalog_entry_sha256=catalog_entry_sha256,
                size_bytes=stat.st_size,
                mtime_ns=stat.st_mtime_ns,
            )
        )

    local_paths: set[str] = set()
    for relative_root in catalog.content_roots:
        directory = root / relative_root
        if not directory.is_dir():
            continue
        for path in directory.rglob("*"):
            if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
                local_paths.add(path.relative_to(root).as_posix())

    return ScanResult(
        documents=tuple(scanned),
        missing=tuple(sorted(missing)),
        unregistered=tuple(sorted(local_paths - registered_paths)),
    )

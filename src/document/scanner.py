from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from src.config import LangxRagSettings
from src.document.hasher import sha256_file

SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt"}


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


def scan_local_documents(
    settings: LangxRagSettings,
) -> ScanResult:
    root = settings.repository_root
    catalog_path = root / "catalog" / "catalog.yaml"
    catalog = yaml.safe_load(catalog_path.read_text(encoding="utf-8"))

    if not isinstance(catalog, dict):
        raise DocumentScanError("Catalog 根节点必须是对象")

    entries = catalog.get("documents")
    if not isinstance(entries, dict) or not entries:
        raise DocumentScanError("Catalog 缺少 documents")

    scanned: list[ScannedDocument] = []
    missing: list[str] = []
    registered_paths: set[str] = set()

    for doc_id, raw_entry in entries.items():
        if not isinstance(raw_entry, dict):
            raise DocumentScanError(f"{doc_id} 必须是对象")
        raw_uri = raw_entry.get("content_uri")
        if not isinstance(raw_uri, str) or not raw_uri.strip():
            raise DocumentScanError(f"{doc_id} 缺少 content_uri")

        relative_path = raw_uri.strip()
        registered_paths.add(relative_path)
        path = root / relative_path
        if not path.is_file():
            missing.append(str(doc_id))
            continue

        stat = path.stat()
        catalog_entry_sha256 = hashlib.sha256(
            json.dumps(
                raw_entry,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                default=str,
            ).encode("utf-8")
        ).hexdigest()
        scanned.append(
            ScannedDocument(
                doc_id=str(doc_id),
                relative_path=relative_path,
                sha256=sha256_file(path),
                catalog_entry_sha256=catalog_entry_sha256,
                size_bytes=stat.st_size,
                mtime_ns=stat.st_mtime_ns,
            )
        )

    raw_roots = catalog.get("content_roots")
    roots = (
        [str(item) for item in raw_roots]
        if isinstance(raw_roots, list)
        else ["knowledge_base"]
    )
    local_paths: set[str] = set()
    for relative_root in roots:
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

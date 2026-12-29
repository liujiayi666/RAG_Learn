from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from src.config import LangxRagSettings


@dataclass(frozen=True)
class RegistryEntry:
    # Catalog 中使用的稳定文档 ID，也是文档身份的主键。
    doc_id: str
    # 相对项目根目录的源文件路径，用于发现文件移动或重命名。
    relative_path: str
    # 原始文件字节的 SHA-256，用于判断文件内容是否真正变化。
    file_sha256: str
    # Catalog Entry 规范哈希，用于发现标题、来源、分类等变化。
    catalog_entry_sha256: str
    # 原始文件大小（字节），用于审计和辅助诊断。
    size_bytes: int
    # 文件修改时间（纳秒）；只作诊断，不参与变化判定。
    mtime_ns: int
    # 这份文档最近一次成功进入已发布索引的系统时间。
    indexed_at: str
    # 由文档 ID 与规范化正文哈希派生的文档 Revision 标识。
    document_revision_id: str
    # 当前 Revision 产生的全部 Chunk ID，用于定位对应向量记录。
    chunk_ids: tuple[str, ...]


@dataclass(frozen=True)
class DocumentRegistry:
    schema_version: int
    updated_at: str
    documents: dict[str, RegistryEntry]

    @classmethod
    def empty(cls) -> DocumentRegistry:
        return cls(
            schema_version=1,
            updated_at=datetime.now(UTC).isoformat(),
            documents={},
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "updated_at": self.updated_at,
            "documents": {
                doc_id: {
                    **asdict(entry),
                    "chunk_ids": list(entry.chunk_ids),
                }
                for doc_id, entry in sorted(self.documents.items())
            },
        }


def load_registry(settings: LangxRagSettings) -> DocumentRegistry:
    path = settings.registry_path
    if not path.is_file():
        return DocumentRegistry.empty()

    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Document Registry 根节点必须是对象")
    raw_documents = raw.get("documents")
    if not isinstance(raw_documents, dict):
        raise ValueError("Document Registry 缺少 documents")

    documents: dict[str, RegistryEntry] = {}
    for doc_id, raw_entry in raw_documents.items():
        if not isinstance(raw_entry, dict):
            raise ValueError(f"Registry 文档必须是对象：{doc_id}")
        chunk_ids = raw_entry.get("chunk_ids")
        if not isinstance(chunk_ids, list):
            raise ValueError(f"Registry 文档缺少 chunk_ids：{doc_id}")
        documents[str(doc_id)] = RegistryEntry(
            doc_id=str(doc_id),
            relative_path=str(raw_entry["relative_path"]),
            file_sha256=str(raw_entry["file_sha256"]),
            catalog_entry_sha256=str(
                raw_entry.get("catalog_entry_sha256", "")
            ),
            size_bytes=int(raw_entry["size_bytes"]),
            mtime_ns=int(raw_entry["mtime_ns"]),
            indexed_at=str(raw_entry["indexed_at"]),
            document_revision_id=str(raw_entry["document_revision_id"]),
            chunk_ids=tuple(str(item) for item in chunk_ids),
        )

    return DocumentRegistry(
        schema_version=int(raw.get("schema_version", 1)),
        updated_at=str(raw.get("updated_at", "")),
        documents=documents,
    )


def save_registry(
    settings: LangxRagSettings,
    registry: DocumentRegistry,
) -> Path:
    path = settings.registry_path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            registry.to_dict(),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    temporary.replace(path)
    return path

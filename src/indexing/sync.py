from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from qdrant_client import QdrantClient

from src.config import LangxRagSettings
from src.document.change_detector import ChangeSet, detect_changes
from src.document.registry import (
    DocumentRegistry,
    RegistryEntry,
    load_registry,
    save_registry,
)
from src.document.scanner import ScanResult, scan_local_documents
from src.models.embeddings import create_embeddings
from src.indexing.store import (
    COLLECTION_NAME,
    EmbeddingModel,
    IndexApplyStats,
    IndexBuildResult,
    active_collection_name,
    apply_index_changes,
    publish_index_manifest,
    rebuild_collection_data,
)
from src.ingestion.pipeline import load_documents


@dataclass(frozen=True)
class SyncResult:
    status: str
    changes: ChangeSet
    registry_path: str
    build: IndexBuildResult | None = None


def _entries_for_documents(
    documents,
    snapshots,
    indexed_at: str,
) -> dict[str, RegistryEntry]:
    chunks_by_doc: dict[str, list[str]] = {}
    revisions: dict[str, str] = {}
    for document in documents:
        doc_id = str(document.metadata["doc_id"])
        chunk_id = str(document.metadata["chunk_id"])
        chunks_by_doc.setdefault(doc_id, []).append(chunk_id)
        revisions[doc_id] = str(
            document.metadata["document_revision_id"]
        )

    entries: dict[str, RegistryEntry] = {}
    for doc_id, snapshot in snapshots.items():
        chunk_ids = tuple(chunks_by_doc.get(doc_id, ()))
        revision = revisions.get(doc_id)
        if not chunk_ids or revision is None:
            continue
        entries[doc_id] = RegistryEntry(
            doc_id=doc_id,
            relative_path=snapshot.relative_path,
            file_sha256=snapshot.sha256,
            catalog_entry_sha256=snapshot.catalog_entry_sha256,
            size_bytes=snapshot.size_bytes,
            mtime_ns=snapshot.mtime_ns,
            indexed_at=indexed_at,
            document_revision_id=revision,
            chunk_ids=chunk_ids,
        )
    return entries


def _updated_registry(
    settings: LangxRagSettings,
    *,
    scan_result: ScanResult,
    previous: DocumentRegistry,
    documents,
    replaced_doc_ids: set[str],
    deleted_doc_ids: set[str],
    indexed_at: str,
) -> DocumentRegistry:
    snapshots = {
        document.doc_id: document
        for document in scan_result.documents
        if document.doc_id in replaced_doc_ids
    }
    entries = dict(previous.documents)
    for doc_id in deleted_doc_ids:
        entries.pop(doc_id, None)
    entries.update(
        _entries_for_documents(
            documents=documents,
            snapshots=snapshots,
            indexed_at=indexed_at,
        )
    )
    return DocumentRegistry(
        schema_version=1,
        updated_at=datetime.now(UTC).isoformat(),
        documents=entries,
    )


def sync_local_documents(
    settings: LangxRagSettings,
    *,
    embedding_model: EmbeddingModel | None = None,
    client: QdrantClient | None = None,
    build_id: str | None = None,
) -> SyncResult:
    """在同一个 Collection 内执行新增、修改和删除。"""

    scan_result = scan_local_documents(settings)
    registry = load_registry(settings)
    changes = detect_changes(scan_result, registry)
    source_collection = active_collection_name(settings) #上一次的collection
    migrating_to_fixed_collection = source_collection != COLLECTION_NAME
    if not changes.has_changes and not migrating_to_fixed_collection:
        return SyncResult(
            status="unchanged",
            changes=changes,
            registry_path=str(settings.registry_path),
        )

    if migrating_to_fixed_collection:
        affected_doc_ids = {
            document.doc_id
            for document in scan_result.documents
        }
        old_chunk_ids_by_doc = {
            doc_id: entry.chunk_ids
            for doc_id, entry in registry.documents.items()
        }
        deleted_chunk_ids: list[str] = []
    else:
        affected_doc_ids = set(changes.added) | set(changes.modified)
        old_chunk_ids_by_doc = {
            doc_id: registry.documents[doc_id].chunk_ids
            for doc_id in changes.modified
        }
        deleted_chunk_ids = [
            chunk_id
            for doc_id in changes.deleted
            for chunk_id in registry.documents[doc_id].chunk_ids
        ]
    affected_documents = load_documents(
        settings,
        doc_ids=affected_doc_ids,
        skip_missing=True,
    )

    owns_client = client is None
    if client is None:
        settings.qdrant_path.parent.mkdir(parents=True, exist_ok=True)
        client = QdrantClient(path=str(settings.qdrant_path))

    try:
        model = embedding_model or create_embeddings(settings)
        stats = apply_index_changes(
            settings,
            affected_documents=affected_documents,
            old_chunk_ids_by_doc=old_chunk_ids_by_doc,
            deleted_chunk_ids=deleted_chunk_ids,
            embedding_model=model,
            client=client,
            reuse_collection_name=source_collection,
        )
        result = publish_index_manifest(
            settings,
            client=client,
            collection_name=COLLECTION_NAME,
            stats=stats,
            run_id=build_id,
            operation=(
                "migrate_to_fixed_collection"
                if migrating_to_fixed_collection
                else "incremental"
            ),
        )
        registry = _updated_registry(
            settings,
            scan_result=scan_result,
            previous=registry,
            documents=affected_documents,
            replaced_doc_ids=affected_doc_ids,
            deleted_doc_ids=set(changes.deleted),
            indexed_at=str(result.manifest["indexed_at"]),
        )
        save_registry(settings, registry)
        return SyncResult(
            status="updated",
            changes=changes,
            registry_path=str(settings.registry_path),
            build=result,
        )
    finally:
        if owns_client:
            client.close()


def rebuild_local_index(
    settings: LangxRagSettings,
    *,
    embedding_model: EmbeddingModel | None = None,
    client: QdrantClient | None = None,
    build_id: str | None = None,
) -> SyncResult:
    """忽略旧数据，在固定 Collection 内全量重写。"""

    scan_result = scan_local_documents(settings)
    registry = load_registry(settings)
    changes = detect_changes(scan_result, registry)
    current_doc_ids = {
        document.doc_id
        for document in scan_result.documents
    }
    documents = load_documents(
        settings,
        doc_ids=current_doc_ids,
        skip_missing=True,
    )

    owns_client = client is None
    if client is None:
        settings.qdrant_path.parent.mkdir(parents=True, exist_ok=True)
        client = QdrantClient(path=str(settings.qdrant_path))

    try:
        model = embedding_model or create_embeddings(settings)
        stats: IndexApplyStats = rebuild_collection_data(
            settings,
            documents=documents,
            embedding_model=model,
            client=client,
        )
        result = publish_index_manifest(
            settings,
            client=client,
            collection_name=COLLECTION_NAME,
            stats=stats,
            run_id=build_id,
            operation="rebuild",
        )
        registry = _updated_registry(
            settings,
            scan_result=scan_result,
            previous=DocumentRegistry.empty(),
            documents=documents,
            replaced_doc_ids=current_doc_ids,
            deleted_doc_ids=set(),
            indexed_at=str(result.manifest["indexed_at"]),
        )
        save_registry(settings, registry)
        return SyncResult(
            status="rebuilt",
            changes=changes,
            registry_path=str(settings.registry_path),
            build=result,
        )
    finally:
        if owns_client:
            client.close()

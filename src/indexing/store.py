from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from src.config import LangxRagSettings
from src.models.embeddings import create_embeddings
from src.ids import point_id_for_chunk
from src.ingestion.pipeline import load_documents

COLLECTION_NAME = "langchain_attractions_v4"
ACTIVE_MANIFEST_NAME = "index_manifest.json"
# 每次请求 Qdrant upsert 的最大 Point 数，避免一次提交过多数据。
UPSERT_BATCH_SIZE = 32


class EmbeddingModel(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...


@dataclass(frozen=True)
class IndexApplyStats:
    embedded_chunk_count: int = 0
    reused_chunk_count: int = 0
    upserted_point_count: int = 0
    deleted_point_count: int = 0


@dataclass(frozen=True)
class IndexBuildResult:
    build_id: str
    collection_name: str
    manifest_path: Path
    manifest: dict[str, Any]


def content_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def prepare_documents(documents: Sequence[Document]) -> list[Document]:
    prepared: list[Document] = []

    for document in documents:
        chunk_id = document.metadata.get("chunk_id")
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError("LangChain Document 缺少稳定 chunk_id")
        prepared.append(
            Document(
                id=point_id_for_chunk(chunk_id),
                page_content=document.page_content,
                metadata=dict(document.metadata),
            )
        )
    return prepared


def _active_manifest_path(settings: LangxRagSettings) -> Path:
    return settings.manifest_dir / ACTIVE_MANIFEST_NAME


def _read_manifest(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"无法读取索引 Manifest：{path}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"索引 Manifest 必须是对象：{path}")
    return payload


def active_collection_name(settings: LangxRagSettings) -> str:
    manifest = _read_manifest(_active_manifest_path(settings))
    if manifest is None:
        return COLLECTION_NAME
    collection_name = manifest.get("collection_name")
    if not isinstance(collection_name, str) or not collection_name:
        raise ValueError("当前索引 Manifest 缺少 collection_name")
    return collection_name


def _atomic_write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


def _embed_chunks(
    chunks: Sequence[Document],
    embedding_model: EmbeddingModel,
) -> list[list[float]]:
    if not chunks:
        return []
    vectors = embedding_model.embed_documents(
        [chunk.page_content for chunk in chunks]
    )
    if len(vectors) != len(chunks):
        raise ValueError("Embedding 返回数量与待编码 Chunk 数量不一致")
    if not vectors[0]:
        raise ValueError("Embedding 返回了空向量")
    vector_size = len(vectors[0])
    if any(len(vector) != vector_size for vector in vectors):
        raise ValueError("Embedding 返回了不同维度的向量")
    return vectors


def _load_document_vectors(
    client: QdrantClient,
    collection_name: str,
    chunk_ids: set[str],
) -> dict[tuple[str, str], list[float]]:
    if not chunk_ids or not client.collection_exists(collection_name):
        return {}

    point_ids = [
        point_id_for_chunk(chunk_id)
        for chunk_id in chunk_ids
    ]
    records = client.retrieve(
        collection_name=collection_name,
        ids=point_ids,
        with_payload=True,
        with_vectors=True,
    )
    vectors: dict[tuple[str, str], list[float]] = {}
    for record in records:
        payload = record.payload or {}
        metadata = payload.get("metadata")
        content = payload.get("page_content")
        vector = record.vector
        if (
            not isinstance(metadata, dict)
            or not isinstance(content, str)
            or not isinstance(vector, list)
        ):
            continue
        chunk_id = metadata.get("chunk_id")
        if isinstance(chunk_id, str):
            vectors[(chunk_id, content_sha256(content))] = [
                float(value)
                for value in vector
            ]
    return vectors


def _point_for(
    document: Document,
    vector: Sequence[float],
) -> PointStruct:
    return PointStruct(
        id=document.id,
        vector=list(vector),
        payload={
            "page_content": document.page_content,
            "metadata": dict(document.metadata),
        },
    )


def apply_index_changes(
    settings: LangxRagSettings,
    *,
    affected_documents: Sequence[Document],# chunk 好的Document
    old_chunk_ids_by_doc: Mapping[str, Sequence[str]],
    deleted_chunk_ids: Sequence[str],
    embedding_model: EmbeddingModel,
    client: QdrantClient,
    reuse_collection_name: str = COLLECTION_NAME,
) -> IndexApplyStats:
    """在固定 Collection 内应用新增、修改和删除的 Point 操作。"""

    prepared = prepare_documents(affected_documents)
    old_ids = {
        chunk_id
        for chunk_ids in old_chunk_ids_by_doc.values()
        for chunk_id in chunk_ids
    }
    old_vectors = _load_document_vectors(
        client,
        reuse_collection_name,
        old_ids,
    )

    vectors: list[list[float] | None] = [None] * len(prepared)
    embed_indices: list[int] = []
    reused_chunk_count = 0
    for index, document in enumerate(prepared):
        chunk_id = str(document.metadata["chunk_id"])
        digest = content_sha256(document.page_content)
        vector = old_vectors.get((chunk_id, digest))
        if vector is None:
            embed_indices.append(index)
        else:
            vectors[index] = vector
            reused_chunk_count += 1

    fresh_vectors = _embed_chunks(
        [prepared[index] for index in embed_indices],
        embedding_model,
    )
    for index, vector in zip(
        embed_indices,
        fresh_vectors,
        strict=True,
    ):
        vectors[index] = vector

    complete_vectors = [
        vector
        for vector in vectors
        if vector is not None
    ]
    new_chunk_ids = {
        str(document.metadata["chunk_id"])
        for document in prepared
    }
    target_old_ids = (
        old_ids
        if reuse_collection_name == COLLECTION_NAME
        else set()
    )
    stale_chunk_ids = (target_old_ids - new_chunk_ids) | set(
        deleted_chunk_ids
    )

    if (
        reuse_collection_name != COLLECTION_NAME
        and client.collection_exists(COLLECTION_NAME)
    ):
        client.delete_collection(COLLECTION_NAME)
    collection_exists = client.collection_exists(COLLECTION_NAME)
    before_count = (
        int(
            client.count(
                collection_name=COLLECTION_NAME,
                exact=True,
            ).count
        )
        if collection_exists
        else 0
    )

    if complete_vectors and not collection_exists:
        vector_size = len(complete_vectors[0])
        if any(len(vector) != vector_size for vector in complete_vectors):
            raise ValueError("新向量维度不一致")
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=vector_size,
                distance=Distance.COSINE,
            ),
        )
        collection_exists = True

    points = [
        _point_for(document, vector)
        for document, vector in zip(
            prepared,
            complete_vectors,
            strict=True,
        )
    ]
    for start in range(0, len(points), UPSERT_BATCH_SIZE):
        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points[start : start + UPSERT_BATCH_SIZE],
            wait=True,
        )

    stale_point_ids = [
        point_id_for_chunk(chunk_id)
        for chunk_id in sorted(stale_chunk_ids)
    ]
    if collection_exists and stale_point_ids:
        client.delete(
            collection_name=COLLECTION_NAME,
            points_selector=stale_point_ids,
            wait=True,
        )

    expected_count = (
        before_count
        + len(new_chunk_ids - target_old_ids)
        - len(stale_chunk_ids - new_chunk_ids)
    )
    if collection_exists:
        actual_count = int(
            client.count(
                collection_name=COLLECTION_NAME,
                exact=True,
            ).count
        )
        if actual_count != expected_count:
            raise ValueError(
                f"Point 数量异常：期望 {expected_count}，实际 {actual_count}"
            )

    return IndexApplyStats(
        embedded_chunk_count=len(embed_indices),
        reused_chunk_count=reused_chunk_count,
        upserted_point_count=len(points),
        deleted_point_count=len(stale_point_ids),
    )


def rebuild_collection_data(
    settings: LangxRagSettings,
    *,
    documents: Sequence[Document],
    embedding_model: EmbeddingModel,
    client: QdrantClient,
) -> IndexApplyStats:
    """忽略旧向量，在固定 Collection 内全量重写全部数据。"""

    prepared = prepare_documents(documents)
    vectors = _embed_chunks(prepared, embedding_model)
    if not vectors:
        raise ValueError("全量重建没有可写入的 Document")
    vector_size = len(vectors[0])
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=vector_size,
            distance=Distance.COSINE,
        ),
    )
    points = [
        _point_for(document, vector)
        for document, vector in zip(prepared, vectors, strict=True)
    ]
    for start in range(0, len(points), UPSERT_BATCH_SIZE):
        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points[start : start + UPSERT_BATCH_SIZE],
            wait=True,
        )
    actual_count = int(
        client.count(
            collection_name=COLLECTION_NAME,
            exact=True,
        ).count
    )
    if actual_count != len(points):
        raise ValueError(
            f"Point 数量异常：期望 {len(points)}，实际 {actual_count}"
        )
    return IndexApplyStats(
        embedded_chunk_count=len(points),
        reused_chunk_count=0,
        upserted_point_count=len(points),
        deleted_point_count=0,
    )


def publish_index_manifest(
    settings: LangxRagSettings,
    *,
    client: QdrantClient,
    collection_name: str,
    stats: IndexApplyStats,
    run_id: str | None = None,
    operation: str = "incremental",
) -> IndexBuildResult:
    """写入本次同步结果，并原子更新固定 Collection 的当前清单。"""

    now = datetime.now(UTC)
    run_id = run_id or (
        now.strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    )
    count = int(
        client.count(
            collection_name=collection_name,
            exact=True,
        ).count
    )
    manifest = {
        "schema_version": 2,
        "status": "succeeded",
        "build_id": run_id,
        "run_id": run_id,
        "indexed_at": now.isoformat(),
        "collection_name": collection_name,
        "embedding_model": settings.embedding_model,
        "point_count": count,
        "operation": operation,
        "indexing": {
            "embedded_chunk_count": stats.embedded_chunk_count,
            "reused_chunk_count": stats.reused_chunk_count,
            "upserted_point_count": stats.upserted_point_count,
            "deleted_point_count": stats.deleted_point_count,
        },
    }
    path = settings.manifest_dir / f"{run_id}.json"
    _atomic_write(path, manifest)
    _atomic_write(_active_manifest_path(settings), manifest)
    return IndexBuildResult(
        build_id=run_id,
        collection_name=collection_name,
        manifest_path=path,
        manifest=manifest,
    )


def build_vector_store(
    settings: LangxRagSettings,
    documents: Sequence[Document] | None = None,
) -> QdrantVectorStore:
    del documents
    return QdrantVectorStore.from_existing_collection(
        embedding=create_embeddings(settings),
        path=str(settings.qdrant_path),
        collection_name=active_collection_name(settings),
    )

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from langchain_core.documents import Document

from src.config import (
    APP_ROOT,
    REPOSITORY_ROOT,
    LangxRagSettings,
    RetrievalMode,
)
from src.workflow.graph import create_initial_state, create_rag_graph
from src.indexing.store import active_collection_name

QUESTION_BANK_PATH = REPOSITORY_ROOT / "tests" / "question_bank.yaml"
EVALUATION_DIR = APP_ROOT / ".qdrant" / "evaluations"


@dataclass(frozen=True, slots=True)
class EvaluationInput:
    id: str
    scenario: str
    question: str
    filters: dict[str, str | None] = field(default_factory=dict)
    answerable: bool = True
    expected_answer: str = ""
    expected_doc_ids: tuple[str, ...] = ()
    expected_behavior: str = ""


def load_question_bank(
    path: Path = QUESTION_BANK_PATH,
) -> list[EvaluationInput]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))

    if not isinstance(payload, dict):
        raise ValueError("问题库根节点必须是对象")

    raw_cases = payload.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ValueError("问题库缺少 cases")

    cases: list[EvaluationInput] = []
    seen_ids: set[str] = set()

    for raw in raw_cases:
        if not isinstance(raw, dict):
            raise ValueError("问题库 cases 中的元素必须是对象")

        case_id = str(raw.get("id", "")).strip()
        if not case_id:
            raise ValueError("问题库存在空 id")
        if case_id in seen_ids:
            raise ValueError(f"问题库存在重复 id：{case_id}")
        seen_ids.add(case_id)

        raw_filters = raw.get("filters")
        filters = (
            {
                str(key): (
                    str(value)
                    if value is not None
                    else None
                )
                for key, value in raw_filters.items()
            }
            if isinstance(raw_filters, dict)
            else {}
        )
        expected_doc_ids = raw.get("expected_doc_ids") or []

        cases.append(
            EvaluationInput(
                id=case_id,
                scenario=str(raw.get("scenario", "")),
                question=str(raw["question"]),
                filters=filters,
                answerable=raw.get("answerable") is True,
                expected_answer=str(raw.get("expected_answer", "")),
                expected_doc_ids=tuple(
                    str(doc_id)
                    for doc_id in expected_doc_ids
                ),
                expected_behavior=str(
                    raw.get("expected_behavior", "")
                ),
            )
        )

    return cases


def filter_cases(
    cases: Sequence[EvaluationInput],
    case_ids: set[str] | None,
) -> list[EvaluationInput]:
    if case_ids is None:
        return list(cases)

    selected = [
        case
        for case in cases
        if case.id in case_ids
    ]
    missing = sorted(
        case_ids - {case.id for case in selected}
    )
    if missing:
        raise ValueError(f"未找到指定题号：{', '.join(missing)}")
    return selected


def format_report_contexts(
    documents: Sequence[Document],
) -> str:
    blocks: list[str] = []

    for index, document in enumerate(documents, start=1):
        metadata = document.metadata
        section = (
            metadata.get("h2")
            or metadata.get("h1")
            or "未标注章节"
        )
        lines = [
            f"[{index}]",
            f"标题：{metadata.get('title', '未知标题')}",
            f"章节：{section}",
            f"来源：{metadata.get('source', '')}",
        ]
        verified_at = metadata.get("last_verified_at")
        if isinstance(verified_at, str) and verified_at:
            lines.append(f"资料验证时间：{verified_at}")
        lines.extend(
            [
                "内容：",
                document.page_content,
            ]
        )
        blocks.append("\n".join(lines))

    return "\n\n".join(blocks)


def serialize_documents(
    documents: Sequence[Document],
) -> list[dict[str, object]]:
    serialized: list[dict[str, object]] = []

    for rank, document in enumerate(documents, start=1):
        metadata = document.metadata
        serialized.append(
            {
                "rank": rank,
                "document_id": str(
                    metadata.get("document_id")
                    or metadata.get("doc_id")
                    or ""
                ),
                "document_revision_id": str(
                    metadata.get("document_revision_id", "")
                ),
                "parent_id": str(metadata.get("parent_id", "")),
                "chunk_id": metadata.get("chunk_id"),
                "citation_scope": (
                    "parent"
                    if metadata.get("document_kind") == "parent"
                    else "child"
                ),
                "title": str(
                    metadata.get("title", "未知标题")
                ),
                "section": str(
                    metadata.get("h2")
                    or metadata.get("h1")
                    or "未标注章节"
                ),
                "source": str(metadata.get("source", "")),
                "last_verified_at": str(
                    metadata.get("last_verified_at", "")
                ),
                "content": document.page_content,
            }
        )

    return serialized


def _create_record(
    case: EvaluationInput,
) -> dict[str, object]:
    return {
        "id": case.id,
        "scenario": case.scenario,
        "question": case.question,
        "filters": dict(case.filters),
        "answerable": case.answerable,
        "expected_answer": case.expected_answer,
        "expected_doc_ids": list(case.expected_doc_ids),
        "expected_behavior": case.expected_behavior,
        "error": None,
        "answer": None,
        "references": [],
        "citation_warnings": [],
        "retrieved_count": 0,
        "contexts": [],
        "context_text": "",
        "retrieval_mode": None,
        "latency_ms": None,
        "manual_review": {
            "status": "pending",
            "answer_correct": None,
            "grounded": None,
            "citations_correct": None,
            "refusal_correct": None,
            "failure_types": [],
            "notes": "",
        },
    }


def build_case_result(
    case: EvaluationInput,
    state: Mapping[str, object],
    *,
    latency_ms: float,
) -> dict[str, object]:
    record = _create_record(case)
    answer = state.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError(f"{case.id} 没有返回有效 answer")

    raw_documents = state.get("documents", [])
    if not isinstance(raw_documents, Sequence):
        raise ValueError(f"{case.id} 返回了无效 documents")
    documents = [
        document
        for document in raw_documents
        if isinstance(document, Document)
    ]

    raw_references = state.get("references", [])
    references = (
        [
            dict(reference)
            for reference in raw_references
            if isinstance(reference, Mapping)
        ]
        if isinstance(raw_references, Sequence)
        and not isinstance(raw_references, (str, bytes))
        else []
    )
    raw_warnings = state.get("citation_warnings", [])
    warnings = (
        [str(warning) for warning in raw_warnings]
        if isinstance(raw_warnings, Sequence)
        and not isinstance(raw_warnings, (str, bytes))
        else []
    )
    context_text = format_report_contexts(documents)

    record.update(
        {
            "answer": answer,
            "references": references,
            "citation_warnings": warnings,
            "retrieved_count": len(documents),
            "contexts": serialize_documents(documents),
            "context_text": context_text,
            "retrieval_mode": str(
                state.get("retrieval_mode", "")
            ),
            "latency_ms": latency_ms,
        }
    )

    if case.answerable and not context_text:
        record["error"] = {
            "type": "EmptyRetrievalError",
            "message": "可回答题目没有返回检索上下文",
        }

    return record


GraphFactory = Callable[
    ...,
    tuple[Any, Any],
]


def evaluate_mode(
    settings: LangxRagSettings,
    cases: Sequence[EvaluationInput],
    retrieval_mode: RetrievalMode,
    *,
    output_dir: Path = EVALUATION_DIR,
    graph_factory: GraphFactory = create_rag_graph,
    comparison_group_id: str | None = None,
) -> tuple[dict[str, object], Path]:
    started_at = datetime.now(UTC)
    timestamp = started_at.strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{timestamp}-{uuid.uuid4().hex[:8]}"
    group_id = comparison_group_id or run_id
    vector_store, graph = graph_factory(
        settings,
        retrieval_mode=retrieval_mode,
    )
    records: list[dict[str, object]] = []

    try:
        for case in cases:
            started = time.perf_counter()
            record = _create_record(case)

            try:
                state = graph.invoke(
                    create_initial_state(case.question)
                )
                latency_ms = (
                    time.perf_counter() - started
                ) * 1000
                record = build_case_result(
                    case,
                    state,
                    latency_ms=latency_ms,
                )
            except Exception as error:
                record["latency_ms"] = (
                    time.perf_counter() - started
                ) * 1000
                record["error"] = {
                    "type": type(error).__name__,
                    "message": str(error),
                }

            records.append(record)
    finally:
        vector_store.client.close()

    finished_at = datetime.now(UTC)
    error_count = sum(
        record["error"] is not None
        for record in records
    )
    report: dict[str, object] = {
        "schema_version": 1,
        "run_id": run_id,
        "comparison_group_id": group_id,
        "retrieval_mode": retrieval_mode,
        "started_at": started_at.isoformat(),
        "finished_at": finished_at.isoformat(),
        "embedding_model": settings.embedding_model,
        "chat_model": settings.siliconflow_chat_model,
        "retrieval": {
            "mode": retrieval_mode,
            "collection_name": active_collection_name(settings),
            "default_top_k": settings.default_top_k,
            "candidate_depth": settings.candidate_depth,
            "dense_weight": settings.dense_weight,
            "bm25_weight": settings.bm25_weight,
            "rrf_constant": settings.rrf_constant,
            "max_rewrites": settings.graph_max_rewrites,
        },
        "case_count": len(records),
        "error_count": error_count,
        "cases": records,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = (
        output_dir
        / f"rag_langx_{retrieval_mode}_{run_id}.json"
    )
    output_path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return report, output_path


def evaluate_modes(
    settings: LangxRagSettings,
    cases: Sequence[EvaluationInput],
    retrieval_modes: Sequence[RetrievalMode],
    *,
    output_dir: Path = EVALUATION_DIR,
    graph_factory: GraphFactory = create_rag_graph,
) -> list[tuple[dict[str, object], Path]]:
    group_id = (
        datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        + "-"
        + uuid.uuid4().hex[:8]
    )
    return [
        evaluate_mode(
            settings,
            cases,
            retrieval_mode,
            output_dir=output_dir,
            graph_factory=graph_factory,
            comparison_group_id=group_id,
        )
        for retrieval_mode in retrieval_modes
    ]

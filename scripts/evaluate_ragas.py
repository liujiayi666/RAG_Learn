from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

from ragas import Dataset, experiment

from src.config import LangxRagSettings
from src.evaluation.cases import EvaluationCase, load_cases
from src.evaluation.ragas import RagasEvaluator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVALUATION_DIR = PROJECT_ROOT / "data" / "evaluations"
RAGAS_ROOT = PROJECT_ROOT / "data" / "ragas"

METRIC_NAMES = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
)


@experiment()
async def score_ragas_row(
    row: dict[str, Any],
    evaluator: Any,
    semaphore: asyncio.Semaphore,
    metric_names: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    case = EvaluationCase(
        id=str(row["id"]),
        question=str(row["question"]),
        response=str(row["response"]),
        reference=str(row["reference"]),
        retrieved_contexts=tuple(str(context) for context in row["retrieved_contexts"]),
        manual_review=dict(row.get("manual_review") or {}),
    )

    async with semaphore:
        print("evaluating:", case.id, flush=True)
        scored = await evaluator.score_case(
            case,
            metric_names=metric_names,
        )
        print("completed:", case.id, flush=True)

    return {
        **row,
        "context_count": len(case.retrieved_contexts),
        "scores": scored["scores"],
    }


def find_latest_report() -> Path:
    reports = sorted(
        EVALUATION_DIR.glob("rag_*.json"),
        key=lambda path: path.stat().st_mtime,
    )

    if not reports:
        raise RuntimeError("没有找到 rag_*.json 报告")

    return reports[-1]


def _has_valid_score(score: Any) -> bool:
    if not isinstance(score, Mapping):
        return False

    value = score.get("value")
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def missing_metric_names(row: Mapping[str, Any]) -> tuple[str, ...]:
    raw_scores = row.get("scores")
    scores = raw_scores if isinstance(raw_scores, Mapping) else {}

    return tuple(
        metric_name
        for metric_name in METRIC_NAMES
        if not _has_valid_score(scores.get(metric_name))
    )


def merge_missing_scores(
    existing_rows: Sequence[Mapping[str, Any]],
    retry_rows: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    """Only fill missing metric values; never overwrite a valid score."""

    retries_by_id = {
        str(row["id"]): row
        for row in retry_rows
    }
    existing_ids = {str(row["id"]) for row in existing_rows}
    unknown_ids = sorted(set(retries_by_id) - existing_ids)
    if unknown_ids:
        raise ValueError(
            "重试结果包含未知题号：" + ", ".join(unknown_ids)
        )

    merged_rows: list[dict[str, Any]] = []
    filled_metrics: dict[str, list[str]] = {}

    for existing in existing_rows:
        case_id = str(existing["id"])
        retry = retries_by_id.get(case_id)
        existing_scores = existing.get("scores")
        retry_scores = (
            retry.get("scores")
            if isinstance(retry, Mapping)
            else None
        )
        existing_scores = (
            existing_scores
            if isinstance(existing_scores, Mapping)
            else {}
        )
        retry_scores = (
            retry_scores
            if isinstance(retry_scores, Mapping)
            else {}
        )

        merged_scores: dict[str, dict[str, Any]] = {}
        filled: list[str] = []

        for metric_name in METRIC_NAMES:
            existing_score = existing_scores.get(metric_name)
            retry_score = retry_scores.get(metric_name)

            if _has_valid_score(existing_score):
                merged_scores[metric_name] = dict(existing_score)
            elif isinstance(retry_score, Mapping):
                merged_scores[metric_name] = dict(retry_score)
                if _has_valid_score(retry_score):
                    filled.append(metric_name)
            elif isinstance(existing_score, Mapping):
                merged_scores[metric_name] = dict(existing_score)
            else:
                merged_scores[metric_name] = {
                    "value": None,
                    "reason": None,
                    "error": "Missing score record.",
                }

        merged_row = {
            **existing,
            "scores": merged_scores,
        }
        if filled:
            previous_filled = list(
                existing.get("retry_filled_metrics", [])
            )
            merged_row["retry_filled_metrics"] = list(
                dict.fromkeys([*previous_filled, *filled])
            )
            filled_metrics[case_id] = filled

        merged_rows.append(merged_row)

    return merged_rows, filled_metrics


def summarize(case_results: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}

    for metric_name in METRIC_NAMES:
        values = [
            case.get("scores", {})
            .get(metric_name, {})
            .get("value")
            for case in case_results
            if _has_valid_score(
                case.get("scores", {}).get(metric_name)
            )
        ]

        summary[metric_name] = {
            "valid_count": len(values),
            "missing_count": len(case_results) - len(values),
            "mean": sum(values) / len(values) if values else None,
        }

    return summary


def make_evaluation_row(
    case: EvaluationCase,
    case_index: int,
) -> dict[str, Any]:
    return {
        "case_index": case_index,
        "id": case.id,
        "question": case.question,
        "response": case.response,
        "reference": case.reference,
        "retrieved_contexts": list(case.retrieved_contexts),
        "manual_review": dict(case.manual_review),
    }


def clean_retry_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """Retry experiments receive only model input, never prior scores."""

    allowed = (
        "case_index",
        "id",
        "question",
        "response",
        "reference",
        "retrieved_contexts",
        "manual_review",
    )
    cleaned = {
        key: row[key]
        for key in allowed
        if key in row
    }
    if "retrieved_contexts" in cleaned:
        cleaned["retrieved_contexts"] = list(
            cleaned["retrieved_contexts"]
        )
    if "manual_review" in cleaned:
        cleaned["manual_review"] = dict(
            cleaned["manual_review"] or {}
        )
    return cleaned


def write_results_csv(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
) -> Path:
    """Export one merged row per case with flat, numeric metric columns."""

    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "case_index",
        "id",
        "question",
        "response",
        "reference",
        "context_count",
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
        "retry_filled_metrics",
        "retrieved_contexts",
        "manual_review",
        "score_errors",
    ]
    temporary_path = path.with_suffix(path.suffix + ".tmp")

    def single_line(value: object) -> str:
        return (
            str(value)
            .replace("\r\n", "\n")
            .replace("\r", "\n")
            .replace("\n", "\\n")
            .strip()
        )

    with temporary_path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            scores_raw = row.get("scores")
            scores = (
                scores_raw if isinstance(scores_raw, Mapping) else {}
            )
            metric_values: dict[str, object] = {}
            score_errors: dict[str, object] = {}
            for metric_name in METRIC_NAMES:
                raw_score = scores.get(metric_name)
                score = (
                    raw_score if isinstance(raw_score, Mapping) else {}
                )
                metric_values[metric_name] = score.get("value")
                if score.get("error"):
                    score_errors[metric_name] = score["error"]
            writer.writerow(
                {
                    "case_index": row.get("case_index"),
                    "id": row.get("id"),
                    "question": single_line(row.get("question", "")),
                    "response": single_line(row.get("response", "")),
                    "reference": single_line(
                        row.get("reference", "")
                    ),
                    "context_count": len(
                        row.get("retrieved_contexts") or []
                    ),
                    **metric_values,
                    "retry_filled_metrics": json.dumps(
                        row.get("retry_filled_metrics") or [],
                        ensure_ascii=False,
                    ),
                    "retrieved_contexts": json.dumps(
                        row.get("retrieved_contexts") or [],
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ),
                    "manual_review": json.dumps(
                        row.get("manual_review") or {},
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ),
                    "score_errors": json.dumps(
                        score_errors,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ),
                }
            )
    temporary_path.replace(path)
    return path


async def execute_experiment(
    *,
    rows: Sequence[Mapping[str, Any]],
    dataset_name: str,
    experiment_name: str,
    evaluator: Any,
    semaphore: asyncio.Semaphore,
    metric_names: tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    RAGAS_ROOT.mkdir(parents=True, exist_ok=True)
    dataset = Dataset(
        name=dataset_name,
        backend="local/csv",
        root_dir=str(RAGAS_ROOT),
    )

    for row in rows:
        dataset.append(dict(row))

    dataset.save()
    experiment_arguments: dict[str, Any] = {
        "name": experiment_name,
        "evaluator": evaluator,
        "semaphore": semaphore,
    }
    if metric_names is not None:
        experiment_arguments["metric_names"] = tuple(metric_names)

    experiment_result = await score_ragas_row.arun(
        dataset,
        **experiment_arguments,
    )

    # @experiment 按实际完成顺序追加结果，最终报告按输入题序恢复。
    return sorted(
        (dict(row) for row in experiment_result),
        key=lambda row: int(row["case_index"]),
    )


def build_retry_settings(
    settings: LangxRagSettings,
) -> LangxRagSettings:
    return settings.model_copy(
        update={
            "ragas_max_concurrency": (
                settings.ragas_retry_max_concurrency
            ),
            "ragas_request_timeout_seconds": (
                settings.ragas_retry_request_timeout_seconds
            ),
            "ragas_max_retries": settings.ragas_retry_max_retries,
        }
    )


async def retry_missing_metrics(
    rows: Sequence[Mapping[str, Any]],
    *,
    settings: LangxRagSettings,
    timestamp: str,
    experiment_prefix: str,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    result_rows = [dict(row) for row in rows]
    grouped_rows: OrderedDict[
        tuple[str, ...],
        list[Mapping[str, Any]],
    ] = OrderedDict()
    missing_by_id: dict[str, tuple[str, ...]] = {}

    for row in result_rows:
        missing = missing_metric_names(row)
        if not missing:
            continue
        missing_by_id[str(row["id"])] = missing
        grouped_rows.setdefault(missing, []).append(row)

    if not grouped_rows:
        return result_rows, None

    retry_settings = build_retry_settings(settings)
    semaphore = asyncio.Semaphore(retry_settings.ragas_max_concurrency)
    experiment_names: list[str] = []

    async with RagasEvaluator(retry_settings) as evaluator:
        for group_index, (metric_names, group) in enumerate(
            grouped_rows.items()
        ):
            experiment_name = (
                f"{experiment_prefix}_retry_{group_index}"
            )
            experiment_names.append(experiment_name)
            retry_rows = await execute_experiment(
                rows=[clean_retry_row(row) for row in group],
                dataset_name=(
                    f"ragas_input_{timestamp}_retry_{group_index}"
                ),
                experiment_name=experiment_name,
                evaluator=evaluator,
                semaphore=semaphore,
                metric_names=metric_names,
            )
            result_rows, _ = merge_missing_scores(
                result_rows,
                retry_rows,
            )

    remaining_missing = {
        str(row["id"]): list(missing_metric_names(row))
        for row in result_rows
        if missing_metric_names(row)
    }
    filled_metrics = {
        case_id: [
            metric_name
            for metric_name in metrics
            if metric_name
            not in remaining_missing.get(case_id, [])
        ]
        for case_id, metrics in missing_by_id.items()
    }
    filled_metrics = {
        case_id: metrics
        for case_id, metrics in filled_metrics.items()
        if metrics
    }
    retry_info = {
        "strategy": "retry missing metrics only; never overwrite valid scores",
        "max_concurrency": retry_settings.ragas_max_concurrency,
        "request_timeout_seconds": (
            retry_settings.ragas_request_timeout_seconds
        ),
        "max_retries": retry_settings.ragas_max_retries,
        "attempted_cases": missing_by_id,
        "experiment_names": experiment_names,
        "filled_metrics": filled_metrics,
        "remaining_missing_metrics": remaining_missing,
    }
    return result_rows, retry_info


def final_csv_paths(
    experiment_name: str,
) -> tuple[Path, Path]:
    return (
        RAGAS_ROOT / "experiments" / f"{experiment_name}.csv",
        RAGAS_ROOT / "results" / f"{experiment_name}.csv",
    )


def write_final_csv_reports(
    rows: Sequence[Mapping[str, Any]],
    *,
    experiment_name: str,
) -> Path:
    experiment_path, result_path = final_csv_paths(experiment_name)
    raw_path = experiment_path.with_name(
        f"{experiment_path.stem}_raw.csv"
    )
    if experiment_path.exists() and not raw_path.exists():
        experiment_path.replace(raw_path)
    write_results_csv(result_path, rows)
    write_results_csv(experiment_path, rows)
    return result_path


def resolve_source_report_path(
    existing_report: Mapping[str, Any],
    evaluation_report_path: Path,
) -> Path:
    source_report = existing_report.get("source_report")
    raw_path = (
        source_report.get("path")
        if isinstance(source_report, Mapping)
        else None
    )
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError("已有 Ragas 报告缺少 source_report.path")

    source_path = Path(raw_path)
    if source_path.is_absolute():
        candidates = [source_path]
    else:
        candidates = [
            Path.cwd() / source_path,
            PROJECT_ROOT / source_path,
            evaluation_report_path.parent / source_path,
        ]

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    raise FileNotFoundError(
        f"找不到源报告：{raw_path}"
    )


def write_json_atomic(
    path: Path,
    payload: Mapping[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary_path.replace(path)


async def resume_existing_report(
    args: argparse.Namespace,
) -> int:
    report_path = Path(args.resume)
    existing_report = json.loads(
        report_path.read_text(encoding="utf-8")
    )
    if not isinstance(existing_report, dict):
        raise ValueError("已有 Ragas 报告根节点必须是 JSON 对象")

    raw_cases = existing_report.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ValueError("已有 Ragas 报告缺少 cases")

    base_rows = [
        dict(row)
        for row in raw_cases
        if isinstance(row, Mapping)
    ]
    rows_by_id = {
        str(row["id"]): row
        for row in base_rows
    }
    requested_ids = (
        set(args.case_ids)
        if args.case_ids
        else set(rows_by_id)
    )
    unknown_ids = sorted(requested_ids - set(rows_by_id))
    if unknown_ids:
        raise ValueError(
            "已有 Ragas 报告中没有这些题号："
            + ", ".join(unknown_ids)
        )

    missing_ids = {
        case_id
        for case_id in requested_ids
        if missing_metric_names(rows_by_id[case_id])
    }
    if not missing_ids:
        print("resume_report:", report_path)
        print("missing_metrics: {}")
        if args.dry_run:
            print("dry_run: true (no judge calls)")
        else:
            print("没有需要补跑的缺失指标")
        return 0

    source_report_path = resolve_source_report_path(
        existing_report,
        report_path,
    )
    source_report = json.loads(
        source_report_path.read_text(encoding="utf-8")
    )
    cases = load_cases(
        source_report,
        case_ids=missing_ids,
    )

    missing_plan = {
        case.id: list(
            missing_metric_names(rows_by_id[case.id])
        )
        for case in cases
    }
    print("resume_report:", report_path)
    print("source_report:", source_report_path)
    print("missing_metrics:", json.dumps(missing_plan, ensure_ascii=False))

    if args.dry_run:
        print("dry_run: true (no judge calls)")
        return 0

    if not cases:
        print("没有需要补跑的缺失指标")
        return 0

    settings = LangxRagSettings()
    retry_settings = build_retry_settings(settings)
    started_at = datetime.now(UTC)
    timestamp = started_at.strftime("%Y%m%dT%H%M%SZ")
    source_run_id = str(
        existing_report.get("source_report", {}).get(
            "run_id",
            source_report.get("run_id", "unknown"),
        )
    )
    selected_rows = [
        rows_by_id[case.id]
        for case in cases
    ]

    evaluated_rows, retry_info = await retry_missing_metrics(
        selected_rows,
        settings=settings,
        timestamp=timestamp,
        experiment_prefix=(
            f"ragas_resume_{source_run_id}_{timestamp}"
        ),
    )
    merged_rows, filled_metrics = merge_missing_scores(
        base_rows,
        evaluated_rows,
    )
    finished_at = datetime.now(UTC)

    if not filled_metrics:
        print("没有成功补齐指标，原报告保持不变")
        print(json.dumps(retry_info, ensure_ascii=False, indent=2))
        return 0

    updated_report = dict(existing_report)
    updated_report["schema_version"] = max(
        int(existing_report.get("schema_version", 1)),
        2,
    )
    updated_report["cases"] = merged_rows
    updated_report["case_count"] = len(merged_rows)
    updated_report["summary"] = summarize(merged_rows)
    updated_report["updated_at"] = finished_at.isoformat()
    resume_history = list(
        existing_report.get("resume_history", [])
    )
    resume_history.append(
        {
            "started_at": started_at.isoformat(),
            "finished_at": finished_at.isoformat(),
            "filled_metrics": filled_metrics,
            "retry": retry_info,
        }
    )
    updated_report["resume_history"] = resume_history
    ragas_experiment = existing_report.get("ragas_experiment")
    if isinstance(ragas_experiment, Mapping):
        experiment_name = str(
            ragas_experiment.get("experiment_name", "")
        )
        if experiment_name:
            updated_report["csv_report"] = str(
                write_final_csv_reports(
                    merged_rows,
                    experiment_name=experiment_name,
                )
            )
    write_json_atomic(report_path, updated_report)

    print("filled_metrics:", json.dumps(filled_metrics, ensure_ascii=False))
    print(
        "max_concurrency:",
        retry_settings.ragas_max_concurrency,
    )
    print(
        "request_timeout_seconds:",
        retry_settings.ragas_request_timeout_seconds,
    )
    print(
        "max_retries:",
        retry_settings.ragas_max_retries,
    )
    print(
        json.dumps(
            updated_report["summary"],
            ensure_ascii=False,
            indent=2,
        )
    )
    print("report:", report_path)
    if updated_report.get("csv_report"):
        print("csv_report:", updated_report["csv_report"])
    return 0


async def run(args: argparse.Namespace) -> int:
    resume_path = getattr(args, "resume", None)
    if resume_path:
        if getattr(args, "report", None):
            raise ValueError("--resume 不能与位置参数 report 同时使用")
        return await resume_existing_report(args)

    report_path = Path(args.report) if args.report else find_latest_report()
    source_report = json.loads(report_path.read_text(encoding="utf-8"))

    if not isinstance(source_report, dict):
        raise ValueError("评估报告根节点必须是 JSON 对象")

    case_ids = set(args.case_ids) if args.case_ids else None
    cases = load_cases(source_report, case_ids=case_ids)

    if args.dry_run:
        print("source_report:", report_path)
        print("case_count:", len(cases))
        print("case_ids:", ", ".join(case.id for case in cases))
        print(
            "context_counts:",
            {
                case.id: len(case.retrieved_contexts)
                for case in cases
            },
        )
        print("dry_run: true (no judge calls)")
        return 0

    settings = LangxRagSettings()
    started_at = datetime.now(UTC)
    timestamp = started_at.strftime("%Y%m%dT%H%M%SZ")
    source_run_id = str(source_report.get("run_id", "unknown"))

    dataset_name = f"ragas_input_{timestamp}"
    experiment_name = f"ragas_eval_{source_run_id}_{timestamp}"
    input_rows = [
        make_evaluation_row(case, index)
        for index, case in enumerate(cases)
    ]
    semaphore = asyncio.Semaphore(settings.ragas_max_concurrency)

    async with RagasEvaluator(settings) as evaluator:
        case_results = await execute_experiment(
            rows=input_rows,
            dataset_name=dataset_name,
            experiment_name=experiment_name,
            evaluator=evaluator,
            semaphore=semaphore,
        )

    case_results, retry_info = await retry_missing_metrics(
        case_results,
        settings=settings,
        timestamp=timestamp,
        experiment_prefix=experiment_name,
    )

    finished_at = datetime.now(UTC)
    csv_output_path = write_final_csv_reports(
        case_results,
        experiment_name=experiment_name,
    )

    result_report = {
        "schema_version": 2,
        "started_at": started_at.isoformat(),
        "finished_at": finished_at.isoformat(),
        "source_report": {
            "path": str(report_path),
            "run_id": source_report.get("run_id"),
            "embedding_model": source_report.get("embedding_model"),
            "chat_model": source_report.get("chat_model"),
            "retrieval": source_report.get("retrieval"),
        },
        "evaluation_config": {
            "ragas_version": version("ragas"),
            "judge_model": settings.ragas_judge_model,
            "embedding_model": settings.ragas_embedding_model,
            "strictness": settings.ragas_strictness,
            "judge_temperature": settings.ragas_judge_temperature,
            "max_concurrency": settings.ragas_max_concurrency,
            "request_timeout_seconds": (
                settings.ragas_request_timeout_seconds
            ),
            "max_retries": settings.ragas_max_retries,
        },
        "ragas_experiment": {
            "backend": "local/csv",
            "root_dir": str(RAGAS_ROOT),
            "dataset_name": dataset_name,
            "experiment_name": experiment_name,
        },
        "case_count": len(case_results),
        "summary": summarize(case_results),
        "cases": case_results,
        "retry": retry_info,
        "csv_report": str(csv_output_path),
    }

    output_path = EVALUATION_DIR / f"ragas_{source_run_id}_{timestamp}.json"
    write_json_atomic(output_path, result_report)

    print("source_report:", report_path)
    print("source_run_id:", source_run_id)
    print("generator_model:", source_report.get("chat_model"))
    print("ragas_version:", version("ragas"))
    print("judge_model:", settings.ragas_judge_model)
    print("judge_embedding:", settings.ragas_embedding_model)
    print("strictness:", settings.ragas_strictness)
    print("judge_temperature:", settings.ragas_judge_temperature)
    print("max_concurrency:", settings.ragas_max_concurrency)
    print(json.dumps(result_report["summary"], ensure_ascii=False, indent=2))
    if retry_info is not None:
        print(
            "retry_remaining_missing:",
            json.dumps(
                retry_info["remaining_missing_metrics"],
                ensure_ascii=False,
            ),
        )
    print("report:", output_path)
    print("csv_report:", csv_output_path)
    print("experiment:", experiment_name)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="使用 Ragas 标准 Experiment API 评估 RAG 报告",
    )
    parser.add_argument(
        "report",
        nargs="?",
        help="原始 rag_*.json 报告；省略时选择最新报告",
    )
    parser.add_argument(
        "--case-id",
        action="append",
        dest="case_ids",
        help="只评估指定题号，可重复传入",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只检查报告到评估样本的映射，不调用评委",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        help=(
            "已有 ragas_*.json；只用低并发重试补齐其中缺失指标，"
            "并原子更新该文件"
        ),
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())

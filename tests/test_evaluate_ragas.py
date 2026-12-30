from __future__ import annotations

import asyncio
import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

from src.config import LangxRagSettings
from src.evaluation.cases import EvaluationCase

try:
    from ragas import Dataset

    from scripts.evaluate_ragas import (
        METRIC_NAMES,
        clean_retry_row,
        missing_metric_names,
        merge_missing_scores,
        retry_missing_metrics,
        run,
        score_ragas_row,
        summarize,
        write_results_csv,
    )
except ModuleNotFoundError:
    Dataset = None  # type: ignore[assignment,misc]
    METRIC_NAMES = ()
    clean_retry_row = None
    missing_metric_names = None
    merge_missing_scores = None
    retry_missing_metrics = None
    score_ragas_row = None
    summarize = None
    write_results_csv = None
    run = None


def make_row(index: int, case_id: str) -> dict[str, Any]:
    return {
        "case_index": index,
        "id": case_id,
        "question": f"问题-{case_id}",
        "response": f"回答-{case_id}",
        "reference": f"参考答案-{case_id}",
        "retrieved_contexts": [f"Context-{case_id}-1", f"Context-{case_id}-2"],
        "manual_review": {
            "status": "reviewed",
            "answer_correct": True,
        },
    }


class FakeEvaluator:
    def __init__(self) -> None:
        self.cases: list[EvaluationCase] = []
        self.active = 0
        self.max_active = 0

    async def score_case(
        self,
        case: EvaluationCase,
        *,
        metric_names: tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        self.cases.append(case)
        self.active += 1
        self.max_active = max(self.max_active, self.active)

        try:
            await asyncio.sleep(0.01 if case.id == "q01" else 0.001)
        finally:
            self.active -= 1

        return {
            "scores": {
                metric_name: {
                    "value": 0.5,
                    "reason": None,
                }
                for metric_name in (
                    metric_names
                    if metric_names is not None
                    else METRIC_NAMES
                )
            }
        }


class FakeEvaluatorContext:
    async def __aenter__(self) -> object:
        return object()

    async def __aexit__(self, *_: object) -> None:
        return None


def make_rag_settings() -> LangxRagSettings:
    return LangxRagSettings(
        _env_file=None,
        siliconflow_api_key="test-key",
        siliconflow_base_url="https://example.test/v1",
        embedding_model="test-embedding",
        siliconflow_chat_model="test-chat",
        ragas_max_concurrency=3,
        ragas_request_timeout_seconds=60.0,
        ragas_max_retries=1,
        ragas_retry_max_concurrency=1,
        ragas_retry_request_timeout_seconds=120.0,
        ragas_retry_max_retries=3,
    )


def make_score_row(
    case_id: str,
    *,
    case_index: int = 0,
    faithfulness: float | None = 1.0,
    answer_relevancy: float | None = 0.8,
    context_precision: float | None = 0.7,
    context_recall: float | None = 0.6,
) -> dict[str, Any]:
    return {
        "case_index": case_index,
        "id": case_id,
        "scores": {
            "faithfulness": {
                "value": faithfulness,
                "reason": None,
                **(
                    {"error": "Request timed out."}
                    if faithfulness is None
                    else {}
                ),
            },
            "answer_relevancy": {
                "value": answer_relevancy,
                "reason": None,
            },
            "context_precision": {
                "value": context_precision,
                "reason": None,
            },
            "context_recall": {
                "value": context_recall,
                "reason": None,
            },
        },
    }


@unittest.skipIf(
    Dataset is None,
    "需要安装 evaluation extra：uv sync --extra evaluation",
)
class EvaluateRagasScriptTests(unittest.TestCase):
    def test_dry_run_does_not_call_judge(self) -> None:
        case = EvaluationCase(
            id="q04",
            question="天坛占地多少公顷？",
            response="天坛占地 273 公顷 [1]。",
            reference="天坛占地 273 公顷。",
            retrieved_contexts=("天坛占地 273 公顷。",),
            manual_review={},
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            report_path = (
                f"{temporary_directory}/rag_test.json"
            )
            with open(report_path, "w", encoding="utf-8") as file:
                file.write('{"run_id": "test", "cases": []}')

            output = io.StringIO()
            with patch(
                "scripts.evaluate_ragas.load_cases",
                return_value=[case],
            ):
                with redirect_stdout(output):
                    exit_code = asyncio.run(
                        run(
                            SimpleNamespace(
                                report=report_path,
                                case_ids=None,
                                dry_run=True,
                            )
                        )
                    )

        self.assertEqual(exit_code, 0)
        self.assertIn("case_count: 1", output.getvalue())
        self.assertIn("no judge calls", output.getvalue())

    def test_experiment_row_converts_case_and_preserves_row_fields(self) -> None:
        evaluator = FakeEvaluator()
        row = make_row(2, "q04")

        result = asyncio.run(
            score_ragas_row(
                row,
                evaluator=evaluator,
                semaphore=asyncio.Semaphore(1),
            )
        )

        self.assertEqual(result["id"], "q04")
        self.assertEqual(result["case_index"], 2)
        self.assertEqual(result["context_count"], 2)
        self.assertEqual(result["manual_review"]["status"], "reviewed")
        self.assertEqual(set(result["scores"]), set(METRIC_NAMES))

        case = evaluator.cases[0]
        self.assertEqual(case.id, "q04")
        self.assertEqual(case.question, "问题-q04")
        self.assertEqual(case.response, "回答-q04")
        self.assertEqual(case.reference, "参考答案-q04")
        self.assertEqual(
            case.retrieved_contexts,
            ("Context-q04-1", "Context-q04-2"),
        )

    def test_retry_input_removes_previous_scores(self) -> None:
        row = make_row(8, "q09")
        row["scores"] = {
            "faithfulness": {"value": 0.0, "reason": None},
        }
        row["retry_filled_metrics"] = ["faithfulness"]

        cleaned = clean_retry_row(row)

        self.assertEqual(
            set(cleaned),
            {
                "case_index",
                "id",
                "question",
                "response",
                "reference",
                "retrieved_contexts",
                "manual_review",
            },
        )
        self.assertNotIn("scores", cleaned)
        self.assertNotIn("retry_filled_metrics", cleaned)

    def test_final_results_csv_flattens_merged_metric_values(self) -> None:
        row = make_row(8, "q09")
        row["response"] = "第一行\n第二行"
        row["scores"] = {
            name: {"value": 0.5, "reason": None}
            for name in METRIC_NAMES
        }
        row["retry_filled_metrics"] = ["answer_relevancy"]

        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "results.csv"
            write_results_csv(path, [row])
            raw_lines = path.read_text(encoding="utf-8-sig").splitlines()
            with path.open(encoding="utf-8-sig", newline="") as file:
                saved = list(csv.DictReader(file))

        self.assertEqual(len(raw_lines), 2)
        self.assertEqual(len(saved), 1)
        self.assertEqual(saved[0]["id"], "q09")
        self.assertEqual(saved[0]["response"], "第一行\\n第二行")
        self.assertEqual(saved[0]["context_count"], "2")
        for metric_name in METRIC_NAMES:
            self.assertEqual(saved[0][metric_name], "0.5")
        self.assertEqual(
            json.loads(saved[0]["retry_filled_metrics"]),
            ["answer_relevancy"],
        )

    def test_standard_ragas_experiment_runs_rows_with_bounded_concurrency(self) -> None:
        evaluator = FakeEvaluator()

        with tempfile.TemporaryDirectory() as temporary_directory:
            dataset = Dataset(
                name="test_input",
                backend="local/csv",
                root_dir=temporary_directory,
            )

            for index, case_id in enumerate(("q01", "q02", "q03")):
                dataset.append(make_row(index, case_id))

            dataset.save()
            semaphore = asyncio.Semaphore(2)

            experiment_result = asyncio.run(
                score_ragas_row.arun(
                    dataset,
                    name="test_experiment",
                    evaluator=evaluator,
                    semaphore=semaphore,
                )
            )

        results = list(experiment_result)

        self.assertEqual(
            {row["id"] for row in results},
            {"q01", "q02", "q03"},
        )
        self.assertLessEqual(evaluator.max_active, 2)
        self.assertEqual(len(evaluator.cases), 3)
        self.assertTrue(
            all(set(row["scores"]) == set(METRIC_NAMES) for row in results)
        )

    def test_standard_experiment_supports_retrying_selected_metrics(self) -> None:
        evaluator = FakeEvaluator()

        with tempfile.TemporaryDirectory() as temporary_directory:
            dataset = Dataset(
                name="retry_input",
                backend="local/csv",
                root_dir=temporary_directory,
            )
            dataset.append(make_row(2, "q13"))
            dataset.save()

            experiment_result = asyncio.run(
                score_ragas_row.arun(
                    dataset,
                    name="retry_experiment",
                    evaluator=evaluator,
                    semaphore=asyncio.Semaphore(1),
                    metric_names=("faithfulness",),
                )
            )

        results = list(experiment_result)
        self.assertEqual(len(results), 1)
        self.assertEqual(set(results[0]["scores"]), {"faithfulness"})

    def test_summarize_ignores_missing_values(self) -> None:
        results = []

        for values in (
            {
                "faithfulness": 1.0,
                "answer_relevancy": 0.8,
                "context_precision": 0.7,
                "context_recall": 0.6,
            },
            {
                "faithfulness": None,
                "answer_relevancy": 0.4,
                "context_precision": None,
                "context_recall": 1.0,
            },
        ):
            results.append(
                {
                    "scores": {
                        metric_name: {"value": value}
                        for metric_name, value in values.items()
                    }
                }
            )

        summary = summarize(results)

        self.assertEqual(summary["faithfulness"]["valid_count"], 1)
        self.assertEqual(summary["faithfulness"]["missing_count"], 1)
        self.assertEqual(summary["faithfulness"]["mean"], 1.0)
        self.assertAlmostEqual(summary["answer_relevancy"]["mean"], 0.6)
        self.assertEqual(summary["context_precision"]["valid_count"], 1)
        self.assertEqual(summary["context_recall"]["mean"], 0.8)

    def test_missing_metric_names_only_selects_null_or_invalid_values(self) -> None:
        row = make_score_row("q13", faithfulness=None)
        row["scores"]["context_recall"]["value"] = float("nan")
        del row["scores"]["context_precision"]

        self.assertEqual(
            missing_metric_names(row),
            (
                "faithfulness",
                "context_precision",
                "context_recall",
            ),
        )

    def test_merge_missing_scores_never_overwrites_valid_values(self) -> None:
        existing = make_score_row("q13", faithfulness=None)
        retry = make_score_row(
            "q13",
            faithfulness=0.9,
            answer_relevancy=0.1,
            context_precision=0.2,
            context_recall=0.3,
        )

        merged, filled = merge_missing_scores([existing], [retry])

        self.assertEqual(filled, {"q13": ["faithfulness"]})
        self.assertEqual(merged[0]["scores"]["faithfulness"]["value"], 0.9)
        self.assertEqual(merged[0]["scores"]["answer_relevancy"]["value"], 0.8)
        self.assertEqual(merged[0]["scores"]["context_precision"]["value"], 0.7)
        self.assertEqual(merged[0]["scores"]["context_recall"]["value"], 0.6)
        self.assertEqual(
            merged[0]["retry_filled_metrics"],
            ["faithfulness"],
        )

    def test_retry_missing_metrics_uses_fallback_settings_and_only_missing(self) -> None:
        rows = [
            make_score_row("q02", case_index=1),
            make_score_row("q13", case_index=2, faithfulness=None),
        ]
        calls: list[dict[str, Any]] = []

        async def fake_execute_experiment(**kwargs: Any) -> list[dict[str, Any]]:
            calls.append(kwargs)
            return [
                {
                    **dict(row),
                    "scores": {
                        metric_name: {
                            "value": 0.95,
                            "reason": None,
                        }
                        for metric_name in kwargs["metric_names"]
                    },
                }
                for row in kwargs["rows"]
            ]

        with (
            patch(
                "scripts.evaluate_ragas.execute_experiment",
                new=AsyncMock(side_effect=fake_execute_experiment),
            ),
            patch(
                "scripts.evaluate_ragas.RagasEvaluator",
                return_value=FakeEvaluatorContext(),
            ),
        ):
            merged, retry_info = asyncio.run(
                retry_missing_metrics(
                    rows,
                    settings=make_rag_settings(),
                    timestamp="20261229T000000Z",
                    experiment_prefix="ragas_eval_test",
                )
            )

        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["metric_names"], ("faithfulness",))
        self.assertEqual(calls[0]["semaphore"]._value, 1)
        self.assertEqual(retry_info["max_concurrency"], 1)
        self.assertEqual(retry_info["request_timeout_seconds"], 120.0)
        self.assertEqual(retry_info["max_retries"], 3)
        self.assertEqual(
            retry_info["filled_metrics"],
            {"q13": ["faithfulness"]},
        )
        self.assertEqual(retry_info["remaining_missing_metrics"], {})
        self.assertEqual(merged[0]["scores"]["faithfulness"]["value"], 1.0)
        self.assertEqual(merged[1]["scores"]["faithfulness"]["value"], 0.95)

    def test_run_auto_retries_missing_metrics_and_writes_audit_fields(self) -> None:
        case = EvaluationCase(
            id="q13",
            question="为什么颐和园与中国近代历史有关？",
            response="颐和园是晚清政治和外交活动的重要场所 [1]。",
            reference="颐和园与近代历史事件有关。",
            retrieved_contexts=("颐和园是晚清政治和外交活动的重要场所。",),
            manual_review={"status": "pending"},
        )
        initial_row = make_score_row("q13", faithfulness=None)
        retry_row = make_score_row("q13", faithfulness=0.9)
        calls: list[dict[str, Any]] = []

        async def fake_execute_experiment(**kwargs: Any) -> list[dict[str, Any]]:
            calls.append(kwargs)
            if kwargs.get("metric_names") is None:
                return [initial_row]
            return [
                {
                    "case_index": 0,
                    "id": "q13",
                    "scores": {
                        "faithfulness": retry_row["scores"]["faithfulness"],
                    },
                }
            ]

        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary_path = Path(temporary_directory)
            source_path = temporary_path / "rag_source.json"
            source_path.write_text(
                json.dumps(
                    {
                        "run_id": "source-run",
                        "embedding_model": "generator-embedding",
                        "chat_model": "generator-chat",
                        "retrieval": {"mode": "hybrid_child"},
                        "cases": [],
                    }
                ),
                encoding="utf-8",
            )

            output = io.StringIO()
            with (
                patch(
                    "scripts.evaluate_ragas.load_cases",
                    return_value=[case],
                ),
                patch(
                    "scripts.evaluate_ragas.execute_experiment",
                    new=AsyncMock(side_effect=fake_execute_experiment),
                ),
                patch(
                    "scripts.evaluate_ragas.RagasEvaluator",
                    return_value=FakeEvaluatorContext(),
                ),
                patch(
                    "scripts.evaluate_ragas.LangxRagSettings",
                    return_value=make_rag_settings(),
                ),
                patch(
                    "scripts.evaluate_ragas.EVALUATION_DIR",
                    temporary_path / "evaluations",
                ),
                patch(
                    "scripts.evaluate_ragas.RAGAS_ROOT",
                    temporary_path / "ragas",
                ),
                redirect_stdout(output),
            ):
                exit_code = asyncio.run(
                    run(
                        SimpleNamespace(
                            report=str(source_path),
                            case_ids=None,
                            dry_run=False,
                            resume=None,
                        )
                    )
                )

            report_files = list(
                (temporary_path / "evaluations").glob("ragas_*.json")
            )
            saved = json.loads(
                report_files[0].read_text(encoding="utf-8")
            )

        self.assertEqual(exit_code, 0)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1]["metric_names"], ("faithfulness",))
        self.assertEqual(calls[1]["semaphore"]._value, 1)
        self.assertEqual(len(report_files), 1)
        self.assertEqual(saved["schema_version"], 2)
        self.assertEqual(
            saved["retry"]["filled_metrics"],
            {"q13": ["faithfulness"]},
        )
        self.assertEqual(saved["retry"]["remaining_missing_metrics"], {})
        self.assertEqual(saved["cases"][0]["scores"]["faithfulness"]["value"], 0.9)
        self.assertEqual(saved["cases"][0]["retry_filled_metrics"], ["faithfulness"])

    def test_resume_fills_missing_metric_in_place_and_recomputes_summary(self) -> None:
        case = EvaluationCase(
            id="q13",
            question="为什么颐和园与中国近代历史有关？",
            response="颐和园是晚清政治和外交活动的重要场所 [1]。",
            reference="颐和园与近代历史事件有关。",
            retrieved_contexts=("颐和园是晚清政治和外交活动的重要场所。",),
            manual_review={"status": "pending"},
        )

        async def fake_execute_experiment(**kwargs: Any) -> list[dict[str, Any]]:
            return [
                {
                    "case_index": 0,
                    "id": "q13",
                    "scores": {
                        "faithfulness": {
                            "value": 0.9,
                            "reason": None,
                        },
                    },
                }
            ]

        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary_path = Path(temporary_directory)
            source_path = temporary_path / "rag_source.json"
            source_path.write_text(
                json.dumps({"run_id": "source-run", "cases": []}),
                encoding="utf-8",
            )
            ragas_report_path = temporary_path / "ragas_existing.json"
            ragas_report_path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "source_report": {
                            "path": str(source_path),
                            "run_id": "source-run",
                        },
                        "case_count": 1,
                        "summary": summarize(
                            [make_score_row("q13", faithfulness=None)]
                        ),
                        "cases": [
                            make_score_row("q13", faithfulness=None)
                        ],
                    }
                ),
                encoding="utf-8",
            )

            output = io.StringIO()
            with (
                patch(
                    "scripts.evaluate_ragas.load_cases",
                    return_value=[case],
                ),
                patch(
                    "scripts.evaluate_ragas.execute_experiment",
                    new=AsyncMock(side_effect=fake_execute_experiment),
                ),
                patch(
                    "scripts.evaluate_ragas.RagasEvaluator",
                    return_value=FakeEvaluatorContext(),
                ),
                patch(
                    "scripts.evaluate_ragas.LangxRagSettings",
                    return_value=make_rag_settings(),
                ),
                patch(
                    "scripts.evaluate_ragas.RAGAS_ROOT",
                    temporary_path / "ragas",
                ),
                redirect_stdout(output),
            ):
                exit_code = asyncio.run(
                    run(
                        SimpleNamespace(
                            report=None,
                            case_ids=None,
                            dry_run=False,
                            resume=str(ragas_report_path),
                        )
                    )
                )

            saved = json.loads(
                ragas_report_path.read_text(encoding="utf-8")
            )
            temporary_files = list(
                temporary_path.glob("ragas_existing.json.tmp")
            )

        self.assertEqual(exit_code, 0)
        self.assertEqual(saved["case_count"], 1)
        self.assertEqual(saved["schema_version"], 2)
        self.assertEqual(saved["cases"][0]["scores"]["faithfulness"]["value"], 0.9)
        self.assertEqual(saved["cases"][0]["scores"]["answer_relevancy"]["value"], 0.8)
        self.assertEqual(saved["summary"]["faithfulness"]["valid_count"], 1)
        self.assertEqual(saved["summary"]["faithfulness"]["missing_count"], 0)
        self.assertEqual(saved["summary"]["faithfulness"]["mean"], 0.9)
        self.assertEqual(
            saved["resume_history"][0]["filled_metrics"],
            {"q13": ["faithfulness"]},
        )
        self.assertIn("updated_at", saved)
        self.assertEqual(temporary_files, [])


if __name__ == "__main__":
    unittest.main()

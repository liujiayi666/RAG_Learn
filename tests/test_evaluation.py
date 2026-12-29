from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, Mock

from langchain_core.documents import Document

from src.config import LangxRagSettings
from src.evaluation import (
    EvaluationInput,
    build_case_result,
    evaluate_mode,
    filter_cases,
    format_report_contexts,
    load_question_bank,
)
from src.indexing import COLLECTION_NAME


def make_settings() -> LangxRagSettings:
    return LangxRagSettings(
        _env_file=None,
        project_root=Path("/tmp/langx-evaluation-settings"),
        siliconflow_api_key="test-key",
        siliconflow_base_url="https://example.test/v1",
        embedding_model="test-embedding",
        siliconflow_chat_model="test-chat",
    )


def make_case(case_id: str = "q01") -> EvaluationInput:
    return EvaluationInput(
        id=case_id,
        scenario="single_fact",
        question="天坛占地多少公顷？",
        answerable=True,
        expected_answer="天坛占地 273 公顷。",
    )


def make_document() -> Document:
    return Document(
        page_content="天坛占地 273 公顷。",
        metadata={
            "document_id": "temple-history",
            "document_revision_id": "revision-1",
            "parent_id": "parent-1",
            "chunk_id": "chunk-1",
            "document_kind": "child",
            "title": "天坛概况",
            "h2": "整体布局",
            "source": "https://example.test/temple",
            "last_verified_at": "2026-12-18",
        },
    )


class EvaluationTests(unittest.TestCase):
    def test_loads_and_filters_repository_question_bank(self) -> None:
        cases = load_question_bank()

        self.assertEqual(len(cases), 20)
        self.assertEqual(cases[0].id, "q01")
        self.assertEqual(
            sum(case.answerable for case in cases),
            15,
        )

        selected = filter_cases(cases, {"q04", "q16"})
        self.assertEqual(
            [case.id for case in selected],
            ["q04", "q16"],
        )

    def test_formats_context_text_for_ragas_parser(self) -> None:
        context_text = format_report_contexts([make_document()])

        self.assertIn("[1]\n标题：天坛概况", context_text)
        self.assertIn("章节：整体布局", context_text)
        self.assertIn("来源：https://example.test/temple", context_text)
        self.assertIn("资料验证时间：2026-12-18", context_text)
        self.assertIn("内容：\n天坛占地 273 公顷。", context_text)

    def test_builds_case_result_with_model_visible_contexts_and_references(
        self,
    ) -> None:
        document = make_document()
        result = build_case_result(
            make_case(),
            {
                "answer": "天坛占地 273 公顷 [1]。",
                "documents": [document],
                "references": [{"number": 1, "chunk_id": "chunk-1"}],
                "citation_warnings": [],
                "retrieval_mode": "hybrid_child",
            },
            latency_ms=12.5,
        )

        self.assertEqual(result["answer"], "天坛占地 273 公顷 [1]。")
        self.assertEqual(result["retrieved_count"], 1)
        self.assertEqual(result["retrieval_mode"], "hybrid_child")
        self.assertEqual(result["latency_ms"], 12.5)
        self.assertEqual(result["references"][0]["number"], 1)
        self.assertIn("天坛占地 273 公顷", result["context_text"])
        self.assertIsNone(result["error"])

    def test_evaluate_mode_writes_compatible_report_and_closes_store(
        self,
    ) -> None:
        close = Mock()
        store = SimpleNamespace(client=SimpleNamespace(close=close))

        def answer(state: dict[str, object]):
            if state["question"] == "失败问题":
                raise RuntimeError("boom")
            return {
                "answer": "天坛占地 273 公顷 [1]。",
                "documents": [make_document()],
                "references": [{"number": 1}],
                "citation_warnings": [],
                "retrieval_mode": "parent_document",
            }

        graph = SimpleNamespace(invoke=answer)
        factory = Mock(return_value=(store, graph))
        cases = [
            make_case("q04"),
            EvaluationInput(
                id="q99",
                scenario="error",
                question="失败问题",
                answerable=True,
                expected_answer="应有答案",
            ),
        ]

        with tempfile.TemporaryDirectory() as temporary_directory:
            report, report_path = evaluate_mode(
                make_settings(),
                cases,
                "parent_document",
                output_dir=Path(temporary_directory),
                graph_factory=factory,
                comparison_group_id="compare-1",
            )

            saved = json.loads(report_path.read_text(encoding="utf-8"))

        factory.assert_called_once_with(
            ANY,
            retrieval_mode="parent_document",
        )
        close.assert_called_once_with()
        self.assertEqual(report["case_count"], 2)
        self.assertEqual(report["error_count"], 1)
        self.assertEqual(report["comparison_group_id"], "compare-1")
        self.assertEqual(saved["retrieval"]["mode"], "parent_document")
        self.assertEqual(
            saved["retrieval"]["collection_name"],
            COLLECTION_NAME,
        )
        self.assertEqual(saved["retrieval"]["dense_weight"], 0.5)
        self.assertEqual(saved["retrieval"]["bm25_weight"], 0.5)
        self.assertEqual(saved["cases"][0]["id"], "q04")
        self.assertEqual(
            saved["cases"][0]["contexts"][0]["chunk_id"],
            "chunk-1",
        )
        self.assertEqual(
            saved["cases"][1]["error"]["type"],
            "RuntimeError",
        )


if __name__ == "__main__":
    unittest.main()

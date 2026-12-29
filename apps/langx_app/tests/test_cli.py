from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from langx_app.cli import (
    GraphResponse,
    ReviewRequest,
    build_parser,
    main,
    run_graph,
)
from langx_app.config import LangxRagSettings


class CliTests(unittest.TestCase):
    def test_parser_accepts_chain_and_graph_modes(self) -> None:
        parser = build_parser()

        chain_args = parser.parse_args(["天坛开放时间？"])
        graph_args = parser.parse_args(["天坛开放时间？", "--mode", "graph"])

        self.assertEqual(chain_args.mode, "chain")
        self.assertEqual(graph_args.mode, "graph")
        self.assertEqual(graph_args.question, "天坛开放时间？")

        review_args = parser.parse_args(
            [
                "--mode",
                "graph",
                "--thread-id",
                "thread-1",
                "--human-review",
            ]
        )
        resume_args = parser.parse_args(
            [
                "--mode",
                "graph",
                "--thread-id",
                "thread-1",
                "--resume-review",
                "approve",
            ]
        )
        parent_args = parser.parse_args(
            [
                "天坛开放时间？",
                "--mode",
                "graph",
                "--retrieval-mode",
                "parent_document",
            ]
        )

        self.assertEqual(review_args.thread_id, "thread-1")
        self.assertTrue(review_args.human_review)
        self.assertEqual(resume_args.resume_review, "approve")
        self.assertIsNone(resume_args.question)
        self.assertEqual(parent_args.retrieval_mode, "parent_document")

    @patch(
        "langx_app.cli.run_graph",
        return_value=GraphResponse(
            answer="图回答 [1]。",
            references=(
                {
                    "number": 1,
                    "title": "天坛概况与历史沿革",
                    "section": "从皇家祭坛到世界文化遗产",
                    "source": "https://example.test/temple",
                    "last_verified_at": "2026-12-18",
                },
            ),
            citation_warnings=(),
        ),
    )
    @patch("langx_app.cli.run_chain")
    @patch("langx_app.cli.LangxRagSettings")
    def test_main_dispatches_graph_mode(
        self,
        settings_class,
        run_chain,
        run_graph,
    ) -> None:
        output = io.StringIO()

        with redirect_stdout(output):
            main(["天坛占地多少公顷？", "--mode", "graph"])

        settings = settings_class.return_value
        run_graph.assert_called_once_with(
            "天坛占地多少公顷？",
            settings,
            thread_id=None,
            human_review=False,
            resume_review=None,
            checkpoint_db_path=None,
            retrieval_mode=None,
        )
        run_chain.assert_not_called()
        self.assertIn("图回答 [1]。", output.getvalue())
        self.assertIn("[1] 天坛概况与历史沿革", output.getvalue())
        self.assertIn("https://example.test/temple", output.getvalue())

    @patch(
        "langx_app.cli.run_graph",
        return_value=GraphResponse(
            answer="图回答 [1]。",
            references=(
                {
                    "number": 1,
                    "title": "天坛概况与历史沿革",
                },
            ),
            citation_warnings=("模型引用了不存在的证据编号：[9]",),
        ),
    )
    @patch("langx_app.cli.LangxRagSettings")
    def test_main_outputs_graph_json_with_references(
        self,
        settings_class,
        run_graph,
    ) -> None:
        output = io.StringIO()

        with redirect_stdout(output):
            main(
                [
                    "天坛占地多少公顷？",
                    "--mode",
                    "graph",
                    "--json",
                ]
            )

        payload = json.loads(output.getvalue())
        self.assertEqual(payload["answer"], "图回答 [1]。")
        self.assertEqual(payload["references"][0]["number"], 1)
        self.assertEqual(
            payload["citation_warnings"],
            ["模型引用了不存在的证据编号：[9]"],
        )
        run_graph.assert_called_once()

    @patch("langx_app.cli.create_rag_graph")
    def test_run_graph_initializes_state_and_closes_vector_store(
        self,
        create_rag_graph,
    ) -> None:
        close = Mock()
        vector_store = SimpleNamespace(client=SimpleNamespace(close=close))
        graph = SimpleNamespace(
            invoke=Mock(
                return_value={
                    "answer": "图回答 [1]。",
                    "references": [
                        {
                            "number": 1,
                            "title": "天坛概况与历史沿革",
                        }
                    ],
                    "citation_warnings": [],
                }
            )
        )
        create_rag_graph.return_value = (vector_store, graph)
        settings = LangxRagSettings(
            _env_file=None,
            siliconflow_api_key="test-key",
            siliconflow_base_url="https://example.test/v1",
            embedding_model="test-embedding",
            siliconflow_chat_model="test-chat",
        )

        response = run_graph("  天坛占地多少公顷？  ", settings)

        self.assertIsInstance(response, GraphResponse)
        self.assertEqual(response.answer, "图回答 [1]。")
        self.assertEqual(
            response.references,
            ({"number": 1, "title": "天坛概况与历史沿革"},),
        )
        self.assertEqual(response.citation_warnings, ())
        graph.invoke.assert_called_once_with(
            {
                "question": "天坛占地多少公顷？",
                "retrieval_query": "天坛占地多少公顷？",
                "retry_count": 0,
            }
        )
        create_rag_graph.assert_called_once_with(
            settings,
            retrieval_mode=None,
        )
        close.assert_called_once_with()

    @patch("langx_app.cli.open_sqlite_checkpointer")
    @patch("langx_app.cli.create_rag_graph")
    def test_run_graph_interrupt_returns_review_request(
        self,
        create_rag_graph,
        open_sqlite_checkpointer,
    ) -> None:
        close = Mock()
        vector_store = SimpleNamespace(client=SimpleNamespace(close=close))
        interrupt = SimpleNamespace(
            value={
                "type": "answer_review",
                "answer": "草稿回答",
            }
        )
        graph = SimpleNamespace(
            invoke=Mock(return_value={"__interrupt__": [interrupt]})
        )
        create_rag_graph.return_value = (vector_store, graph)
        checkpointer = Mock()
        context = MagicMock()
        context.__enter__.return_value = checkpointer
        open_sqlite_checkpointer.return_value = context
        settings = LangxRagSettings(
            _env_file=None,
            siliconflow_api_key="test-key",
            siliconflow_base_url="https://example.test/v1",
            embedding_model="test-embedding",
            siliconflow_chat_model="test-chat",
        )
        database_path = Path("/tmp/langx-cli-test.sqlite")

        outcome = run_graph(
            "天坛占地多少公顷？",
            settings,
            thread_id="thread-1",
            human_review=True,
            checkpoint_db_path=database_path,
        )

        self.assertIsInstance(outcome, ReviewRequest)
        self.assertEqual(outcome.thread_id, "thread-1")
        self.assertEqual(outcome.payload["answer"], "草稿回答")
        open_sqlite_checkpointer.assert_called_once_with(database_path)
        create_rag_graph.assert_called_once_with(
            settings,
            checkpointer=checkpointer,
            human_review=True,
            retrieval_mode=None,
        )
        graph.invoke.assert_called_once_with(
            {
                "question": "天坛占地多少公顷？",
                "retrieval_query": "天坛占地多少公顷？",
                "retry_count": 0,
            },
            config={"configurable": {"thread_id": "thread-1"}},
        )
        close.assert_called_once_with()
        context.__exit__.assert_called_once()

    @patch("langx_app.cli.open_sqlite_checkpointer")
    @patch("langx_app.cli.create_rag_graph")
    def test_run_graph_resumes_saved_review_with_command(
        self,
        create_rag_graph,
        open_sqlite_checkpointer,
    ) -> None:
        close = Mock()
        vector_store = SimpleNamespace(client=SimpleNamespace(close=close))
        graph = SimpleNamespace(
            invoke=Mock(
                return_value={
                    "answer": "审核通过的回答 [1]。",
                    "references": [
                        {
                            "number": 1,
                            "title": "天坛概况与历史沿革",
                        }
                    ],
                    "citation_warnings": [],
                }
            )
        )
        create_rag_graph.return_value = (vector_store, graph)
        checkpointer = Mock()
        context = MagicMock()
        context.__enter__.return_value = checkpointer
        open_sqlite_checkpointer.return_value = context
        settings = LangxRagSettings(
            _env_file=None,
            siliconflow_api_key="test-key",
            siliconflow_base_url="https://example.test/v1",
            embedding_model="test-embedding",
            siliconflow_chat_model="test-chat",
        )
        database_path = Path("/tmp/langx-cli-test.sqlite")

        response = run_graph(
            "",
            settings,
            thread_id="thread-1",
            resume_review="approve",
            checkpoint_db_path=database_path,
        )

        self.assertIsInstance(response, GraphResponse)
        self.assertEqual(response.answer, "审核通过的回答 [1]。")
        self.assertEqual(len(response.references), 1)
        command = graph.invoke.call_args.args[0]
        self.assertEqual(command.resume, {"approved": True})
        self.assertEqual(
            graph.invoke.call_args.kwargs["config"],
            {"configurable": {"thread_id": "thread-1"}},
        )
        create_rag_graph.assert_called_once_with(
            settings,
            checkpointer=checkpointer,
            human_review=True,
            retrieval_mode=None,
        )
        close.assert_called_once_with()

    def test_run_graph_requires_thread_for_human_review(self) -> None:
        settings = LangxRagSettings(
            _env_file=None,
            siliconflow_api_key="test-key",
            siliconflow_base_url="https://example.test/v1",
            embedding_model="test-embedding",
            siliconflow_chat_model="test-chat",
        )

        with self.assertRaisesRegex(ValueError, "thread_id"):
            run_graph("天坛占地多少公顷？", settings, human_review=True)

        with self.assertRaisesRegex(ValueError, "thread_id"):
            run_graph("", settings, resume_review="approve")


if __name__ == "__main__":
    unittest.main()

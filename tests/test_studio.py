from __future__ import annotations

import json
import unittest
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from src.workflow.graph import create_initial_state
from src.workflow.studio_test import create_studio_test_graph

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class StudioTests(unittest.TestCase):
    def test_langgraph_config_exposes_real_and_test_studio_graphs(
        self,
    ) -> None:
        payload = json.loads(
            (PROJECT_ROOT / "langgraph.json").read_text(
                encoding="utf-8"
            )
        )

        self.assertEqual(
            set(payload["graphs"]),
            {"langx_rag", "langx_rag_test"},
        )
        for pointer in payload["graphs"].values():
            relative_path = pointer.split(":", 1)[0]
            self.assertTrue((PROJECT_ROOT / relative_path).is_file())

    def test_test_studio_graph_runs_without_external_models(self) -> None:
        graph = create_studio_test_graph(checkpointer=InMemorySaver())
        config = {"configurable": {"thread_id": "studio-test"}}

        interrupted = graph.invoke(
            create_initial_state("Studio 怎么测试？"),
            config=config,
        )
        resumed = graph.invoke(
            Command(resume={"approved": True}),
            config=config,
        )

        self.assertIn("__interrupt__", interrupted)
        self.assertEqual(resumed["answer"], "Studio 测试回答 [1]。")
        self.assertEqual(
            resumed["references"][0]["document_id"],
            "studio-test-document",
        )
        self.assertTrue(resumed["human_approved"])


if __name__ == "__main__":
    unittest.main()

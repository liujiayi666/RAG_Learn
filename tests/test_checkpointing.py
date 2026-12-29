from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.types import Command

from src.workflow.checkpointing import open_sqlite_checkpointer
from src.config import LangxRagSettings
from src.workflow.evidence import EvidenceDecision
from src.workflow.graph import create_initial_state, create_rag_graph
from src.retrieval.parent_store import ParentStore


def make_settings() -> LangxRagSettings:
    return LangxRagSettings(
        _env_file=None,
        siliconflow_api_key="test-key",
        siliconflow_base_url="https://example.test/v1",
        embedding_model="test-embedding",
        siliconflow_chat_model="test-chat",
    )


class CheckpointTests(unittest.TestCase):
    @patch("src.workflow.graph.open_vector_store")
    @patch("src.workflow.graph.create_chat_model")
    def test_sqlite_checkpoint_resumes_interrupted_thread_in_new_connection(
        self,
        create_chat_model,
        open_vector_store,
    ) -> None:
        create_chat_model.return_value = RunnableLambda(
            lambda prompt_value: AIMessage(content="天坛占地 273 公顷 [1]。")
        )
        retriever = RunnableLambda(
            lambda query: [
                Document(
                    page_content="天坛占地 273 公顷。",
                    metadata={
                        "chunk_id": "chunk-temple-area",
                        "document_id": "temple-of-heaven-history",
                        "document_revision_id": "revision-temple",
                        "parent_id": "parent-temple-area",
                        "section_index": 0,
                    },
                )
            ]
        )
        parent_store = ParentStore(
            [
                Document(
                    id="parent-temple-area",
                    page_content="天坛完整章节。",
                    metadata={
                        "parent_id": "parent-temple-area",
                        "document_id": "temple-of-heaven-history",
                        "document_revision_id": "revision-temple",
                        "section_index": 0,
                    },
                )
            ]
        )
        grader = lambda question, documents: EvidenceDecision(
            sufficient=True,
            reason="资料直接支持问题",
        )
        config = {"configurable": {"thread_id": "durable-review"}}

        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = Path(temporary_directory) / "state" / "graph.sqlite"

            with open_sqlite_checkpointer(database_path) as checkpointer:
                _, first_graph = create_rag_graph(
                    make_settings(),
                    retriever=retriever,
                    parent_store=parent_store,
                    evidence_grader=grader,
                    checkpointer=checkpointer,
                    human_review=True,
                )
                interrupted = first_graph.invoke(
                    create_initial_state("天坛占地多少公顷？"),
                    config=config,
                )

            self.assertIn("__interrupt__", interrupted)
            self.assertTrue(database_path.exists())

            with open_sqlite_checkpointer(database_path) as checkpointer:
                _, resumed_graph = create_rag_graph(
                    make_settings(),
                    retriever=retriever,
                    parent_store=parent_store,
                    evidence_grader=grader,
                    checkpointer=checkpointer,
                    human_review=True,
                )
                result = resumed_graph.invoke(
                    Command(resume={"approved": True}),
                    config=config,
                )

        self.assertTrue(result["human_approved"])
        self.assertEqual(result["answer"], "天坛占地 273 公顷 [1]。")
        open_vector_store.assert_called()


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pydantic import ValidationError

from src.config import LangxRagSettings
from src.workflow.evidence import EvidenceDecision
from src.workflow.graph import (
    create_initial_state,
    create_rag_graph,
)
from src.workflow.nodes import HUMAN_REJECTED_ANSWER, REFUSAL_ANSWER
from src.retrieval.parent_store import ParentStore


def make_settings() -> LangxRagSettings:
    return LangxRagSettings(
        _env_file=None,
        siliconflow_api_key="test-key",
        siliconflow_base_url="https://example.test/v1",
        embedding_model="test-embedding",
        siliconflow_chat_model="test-chat",
        default_top_k=5,
        retrieval_mode="hybrid_child",
    )


def make_document() -> Document:
    return Document(
        page_content="天坛占地 273 公顷。",
        metadata={
            "chunk_id": "chunk-temple-area",
            "doc_id": "temple-of-heaven-history",
            "document_id": "temple-of-heaven-history",
            "document_revision_id": "revision-temple",
            "parent_id": "parent-temple-area",
            "section_index": 0,
            "title": "天坛概况与历史沿革",
            "h2": "从皇家祭坛到世界文化遗产",
            "source": "https://example.test/temple",
            "last_verified_at": "2026-12-18",
        },
    )


def make_parent_store() -> ParentStore:
    return ParentStore(
        [
            Document(
                id="parent-temple-area",
                page_content="天坛完整章节：天坛占地 273 公顷。",
                metadata={
                    "parent_id": "parent-temple-area",
                    "document_id": "temple-of-heaven-history",
                    "document_revision_id": "revision-temple",
                    "section_index": 0,
                },
            )
        ]
    )


def make_retriever(
    questions: list[str],
) -> RunnableLambda:
    def retrieve(question: str) -> list[Document]:
        questions.append(question)
        return [make_document()]

    return RunnableLambda(retrieve)


def answer_chat(calls: list[str]) -> RunnableLambda:
    def fake_chat(prompt_value) -> AIMessage:
        messages = prompt_value.to_messages()
        prompt_text = "\n".join(
            str(message.content) for message in messages
        )
        calls.append(prompt_text)
        return AIMessage(content="天坛占地 273 公顷 [1]。")

    return RunnableLambda(fake_chat)


class GraphTests(unittest.TestCase):
    def test_initial_state_strips_question_and_rejects_blank(self) -> None:
        self.assertEqual(
            create_initial_state("  天坛占地多少公顷？  "),
            {
                "question": "天坛占地多少公顷？",
                "retrieval_query": "天坛占地多少公顷？",
                "retry_count": 0,
            },
        )

        with self.assertRaisesRegex(ValueError, "问题不能为空"):
            create_initial_state("   ")

    def test_graph_generates_when_evidence_is_sufficient(self) -> None:
        store = object()
        questions: list[str] = []
        captured_prompts: list[str] = []

        with (
            patch(
                "src.workflow.graph.open_vector_store",
                return_value=store,
            ),
            patch(
                "src.workflow.graph.create_chat_model",
                return_value=answer_chat(captured_prompts),
            ),
        ):
            vector_store, graph = create_rag_graph(
                make_settings(),
                retriever=make_retriever(questions),
                parent_store=make_parent_store(),
                evidence_grader=lambda question, documents: EvidenceDecision(
                    sufficient=True,
                    reason="资料正文直接给出了天坛面积",
                ),
            )
            result = graph.invoke(
                create_initial_state("天坛占地多少公顷？")
            )

        self.assertIs(vector_store, store)
        self.assertEqual(questions, ["天坛占地多少公顷？"])
        self.assertEqual(result["retry_count"], 0)
        self.assertTrue(result["evidence_sufficient"])
        self.assertEqual(
            result["evidence_reason"],
            "资料正文直接给出了天坛面积",
        )
        self.assertEqual(result["answer"], "天坛占地 273 公顷 [1]。")
        self.assertEqual(result["citation_ids"], [1])
        self.assertEqual(result["citation_warnings"], [])
        self.assertEqual(
            result["references"],
            [
                {
                    "number": 1,
                    "document_id": "temple-of-heaven-history",
                    "document_revision_id": "revision-temple",
                    "parent_id": "parent-temple-area",
                    "chunk_id": "chunk-temple-area",
                    "citation_scope": "child",
                    "title": "天坛概况与历史沿革",
                    "section": "从皇家祭坛到世界文化遗产",
                    "source": "https://example.test/temple",
                    "last_verified_at": "2026-12-18",
                    "matched_content": "天坛占地 273 公顷。",
                    "parent_content": "天坛完整章节：天坛占地 273 公顷。",
                }
            ],
        )
        self.assertEqual(len(captured_prompts), 1)
        self.assertIn("只能根据 <evidence>", captured_prompts[0])
        self.assertIn("[1]", captured_prompts[0])

    @patch("src.workflow.graph.create_evidence_grader")
    @patch("src.workflow.graph.create_hybrid_child_retriever")
    @patch("src.workflow.graph.create_chat_model")
    @patch("src.workflow.graph.open_vector_store")
    def test_graph_builds_default_hybrid_retriever_and_evidence_grader(
        self,
        open_vector_store,
        create_chat_model,
        create_hybrid_child_retriever,
        create_evidence_grader,
    ) -> None:
        settings = make_settings()
        corpus = SimpleNamespace(
            children=(make_document(),),
            parents=(),
        )
        with patch(
            "src.workflow.graph.load_corpus",
            return_value=corpus,
        ):
            create_rag_graph(settings)

        vector_store = open_vector_store.return_value
        chat_model = create_chat_model.return_value
        create_hybrid_child_retriever.assert_called_once_with(
            vector_store,
            settings,
            documents=corpus.children,
        )
        create_evidence_grader.assert_called_once_with(
            settings,
            chat_model=chat_model,
        )

    @patch("src.workflow.graph.create_evidence_grader")
    @patch("src.workflow.graph.create_chat_model")
    @patch("src.workflow.graph.create_parent_document_retriever")
    @patch("src.workflow.graph.open_vector_store")
    @patch("src.workflow.graph.load_corpus")
    def test_graph_can_select_official_parent_document_mode(
        self,
        load_corpus,
        open_vector_store,
        create_parent_document_retriever,
        create_chat_model,
        create_evidence_grader,
    ) -> None:
        settings = make_settings()
        parent = Document(
            id="parent-temple",
            page_content="完整章节",
            metadata={
                "document_kind": "parent",
                "parent_id": "parent-temple",
            },
        )
        corpus = SimpleNamespace(
            children=(make_document(),),
            parents=(parent,),
        )
        load_corpus.return_value = corpus
        parent_store = ParentStore(corpus.parents)

        create_rag_graph(
            settings,
            parent_store=parent_store,
            retrieval_mode="parent_document",
        )

        create_parent_document_retriever.assert_called_once_with(
            open_vector_store.return_value,
            settings,
            parent_store=parent_store,
            parent_documents=corpus.parents,
        )

    def test_graph_rewrites_once_with_evidence_reason_then_generates(
        self,
    ) -> None:
        questions: list[str] = []
        decisions = iter(
            [
                EvidenceDecision(
                    sufficient=False,
                    reason="当前资料没有说明天坛占地面积",
                ),
                EvidenceDecision(
                    sufficient=True,
                    reason="改写后资料直接支持面积问题",
                ),
            ]
        )
        chat_calls: list[str] = []

        def fake_chat(prompt_value) -> AIMessage:
            messages = prompt_value.to_messages()
            prompt_text = "\n".join(
                str(message.content) for message in messages
            )
            chat_calls.append(prompt_text)

            if "检索查询改写器" in prompt_text:
                return AIMessage(content=" 天坛面积是多少公顷 ")

            return AIMessage(content="天坛占地 273 公顷 [1]。")

        with (
            patch("src.workflow.graph.open_vector_store"),
            patch(
                "src.workflow.graph.create_chat_model",
                return_value=RunnableLambda(fake_chat),
            ),
        ):
            _, graph = create_rag_graph(
                make_settings(),
                retriever=make_retriever(questions),
                parent_store=make_parent_store(),
                evidence_grader=lambda question, documents: next(decisions),
            )
            result = graph.invoke(create_initial_state("天坛有多大？"))

        self.assertEqual(
            questions,
            ["天坛有多大？", "天坛面积是多少公顷"],
        )
        self.assertEqual(result["question"], "天坛有多大？")
        self.assertEqual(result["retrieval_query"], "天坛面积是多少公顷")
        self.assertEqual(result["retry_count"], 1)
        self.assertTrue(result["evidence_sufficient"])
        self.assertEqual(
            result["evidence_reason"],
            "改写后资料直接支持面积问题",
        )
        self.assertEqual(result["answer"], "天坛占地 273 公顷 [1]。")
        self.assertEqual(result["citation_ids"], [1])
        self.assertEqual(result["references"][0]["number"], 1)
        self.assertEqual(len(chat_calls), 2)
        self.assertIn("检索查询改写器", chat_calls[0])
        self.assertIn("当前资料没有说明天坛占地面积", chat_calls[0])
        self.assertIn("只能根据 <evidence>", chat_calls[1])
        self.assertIn("天坛有多大？", chat_calls[1])

    def test_graph_refuses_after_retry_limit_without_generating(self) -> None:
        questions: list[str] = []
        rewriter = Mock(return_value="天坛面积查询")
        chat_calls: list[str] = []

        with (
            patch("src.workflow.graph.open_vector_store"),
            patch(
                "src.workflow.graph.create_chat_model",
                return_value=answer_chat(chat_calls),
            ),
        ):
            _, graph = create_rag_graph(
                make_settings(),
                retriever=make_retriever(questions),
                parent_store=make_parent_store(),
                max_rewrites=1,
                evidence_grader=lambda question, documents: EvidenceDecision(
                    sufficient=False,
                    reason="两轮资料都没有给出天坛占地面积",
                ),
                query_rewriter=rewriter,
            )
            result = graph.invoke(create_initial_state("天坛有多大？"))

        self.assertEqual(questions, ["天坛有多大？", "天坛面积查询"])
        self.assertEqual(result["retrieval_query"], "天坛面积查询")
        self.assertEqual(result["retry_count"], 1)
        self.assertFalse(result["evidence_sufficient"])
        self.assertEqual(
            result["answer"],
            REFUSAL_ANSWER,
        )
        self.assertEqual(result["references"], [])
        self.assertEqual(result["citation_ids"], [])
        self.assertEqual(chat_calls, [])
        rewriter.assert_called_once_with(
            "天坛有多大？",
            "天坛有多大？",
            "两轮资料都没有给出天坛占地面积",
        )

    def test_graph_with_zero_rewrites_refuses_immediately(self) -> None:
        questions: list[str] = []
        rewriter = Mock()

        with (
            patch("src.workflow.graph.open_vector_store"),
            patch(
                "src.workflow.graph.create_chat_model",
                return_value=answer_chat([]),
            ),
        ):
            _, graph = create_rag_graph(
                make_settings(),
                retriever=make_retriever(questions),
                parent_store=make_parent_store(),
                max_rewrites=0,
                evidence_grader=lambda question, documents: EvidenceDecision(
                    sufficient=False,
                    reason="没有可直接回答问题的相关正文证据",
                ),
                query_rewriter=rewriter,
            )
            result = graph.invoke(create_initial_state("天坛有多大？"))

        self.assertEqual(questions, ["天坛有多大？"])
        self.assertEqual(result["retry_count"], 0)
        self.assertEqual(result["retrieval_mode"], "hybrid_child")
        self.assertEqual(result["answer"], REFUSAL_ANSWER)
        self.assertEqual(result["references"], [])
        self.assertEqual(result["citation_warnings"], [])
        rewriter.assert_not_called()

    def test_human_review_interrupts_and_resumes_with_edited_answer(self) -> None:
        questions: list[str] = []
        captured_prompts: list[str] = []
        checkpointer = InMemorySaver()
        config = {"configurable": {"thread_id": "review-approve"}}

        with (
            patch("src.workflow.graph.open_vector_store"),
            patch(
                "src.workflow.graph.create_chat_model",
                return_value=answer_chat(captured_prompts),
            ),
        ):
            _, graph = create_rag_graph(
                make_settings(),
                retriever=make_retriever(questions),
                parent_store=make_parent_store(),
                evidence_grader=lambda question, documents: EvidenceDecision(
                    sufficient=True,
                    reason="事实直接支持问题",
                ),
                checkpointer=checkpointer,
                human_review=True,
            )
            interrupted = graph.invoke(
                create_initial_state("天坛占地多少公顷？"),
                config=config,
            )

            interrupts = interrupted["__interrupt__"]
            payload = interrupts[0].value
            response_schema = interrupts[0].response_schema

            result = graph.invoke(
                Command(
                    resume={
                        "approved": True,
                        "answer": "人工修订后的回答 [1]。",
                    }
                ),
                config=config,
            )

        self.assertEqual(payload["type"], "answer_review")
        self.assertEqual(payload["question"], "天坛占地多少公顷？")
        self.assertEqual(payload["answer"], "天坛占地 273 公顷 [1]。")
        self.assertEqual(payload["evidence_reason"], "事实直接支持问题")
        self.assertEqual(payload["references"][0]["number"], 1)
        self.assertEqual(payload["citation_warnings"], [])
        self.assertEqual(
            response_schema["properties"]["approved"]["type"],
            "boolean",
        )
        self.assertEqual(
            response_schema["required"],
            ["approved"],
        )
        self.assertTrue(result["human_approved"])
        self.assertEqual(result["answer"], "人工修订后的回答 [1]。")
        self.assertEqual(result["citation_ids"], [1])
        self.assertEqual(result["references"][0]["chunk_id"], "chunk-temple-area")
        self.assertEqual(result["citation_warnings"], [])
        self.assertGreaterEqual(
            len(list(graph.get_state_history(config))),
            3,
        )

    def test_human_review_rejection_replaces_answer(self) -> None:
        questions: list[str] = []
        checkpointer = InMemorySaver()
        config = {"configurable": {"thread_id": "review-reject"}}

        with (
            patch("src.workflow.graph.open_vector_store"),
            patch(
                "src.workflow.graph.create_chat_model",
                return_value=answer_chat([]),
            ),
        ):
            _, graph = create_rag_graph(
                make_settings(),
                retriever=make_retriever(questions),
                parent_store=make_parent_store(),
                evidence_grader=lambda question, documents: EvidenceDecision(
                    sufficient=True,
                    reason="事实直接支持问题",
                ),
                checkpointer=checkpointer,
                human_review=True,
            )
            graph.invoke(
                create_initial_state("天坛占地多少公顷？"),
                config=config,
            )
            result = graph.invoke(
                Command(resume={"approved": False}),
                config=config,
            )

        self.assertFalse(result["human_approved"])
        self.assertEqual(result["answer"], HUMAN_REJECTED_ANSWER)
        self.assertEqual(result["references"], [])
        self.assertEqual(result["citation_ids"], [])

    def test_human_review_schema_rejects_string_approve_and_allows_retry(
        self,
    ) -> None:
        questions: list[str] = []
        checkpointer = InMemorySaver()
        config = {"configurable": {"thread_id": "review-invalid"}}

        with (
            patch("src.workflow.graph.open_vector_store"),
            patch(
                "src.workflow.graph.create_chat_model",
                return_value=answer_chat([]),
            ),
        ):
            _, graph = create_rag_graph(
                make_settings(),
                retriever=make_retriever(questions),
                parent_store=make_parent_store(),
                evidence_grader=lambda question, documents: EvidenceDecision(
                    sufficient=True,
                    reason="事实直接支持问题",
                ),
                checkpointer=checkpointer,
                human_review=True,
            )
            graph.invoke(
                create_initial_state("天坛占地多少公顷？"),
                config=config,
            )

            with self.assertRaises(ValidationError):
                graph.invoke(
                    Command(resume={"approved": "approve"}),
                    config=config,
                )

            result = graph.invoke(
                Command(resume={"approved": True}),
                config=config,
            )

        self.assertTrue(result["human_approved"])

    @patch("src.workflow.graph.open_vector_store")
    @patch("src.workflow.graph.create_chat_model")
    @patch("src.workflow.graph.create_hybrid_child_retriever")
    @patch("src.workflow.graph.create_evidence_grader")
    def test_human_review_graph_can_be_compiled_for_hosted_persistence(
        self,
        create_evidence_grader,
        create_hybrid_child_retriever,
        create_chat_model,
        open_vector_store,
    ) -> None:
        _, graph = create_rag_graph(
            make_settings(),
            human_review=True,
        )

        self.assertIn("review_answer", set(graph.get_graph().nodes))

    def test_graph_rejects_negative_retry_limit(self) -> None:
        with self.assertRaisesRegex(ValueError, "max_rewrites"):
            create_rag_graph(make_settings(), max_rewrites=-1)


if __name__ == "__main__":
    unittest.main()

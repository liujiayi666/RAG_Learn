from __future__ import annotations

from typing import Literal

from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from src.retrieval.parent_store import ParentStore
from src.workflow.evidence import EvidenceDecision
from src.workflow.graph import RagGraphState
from src.workflow.nodes import RagGraphNodes


TEST_DOCUMENT = Document(
    page_content=(
        "# Studio 测试资料\n\n"
        "天坛位于北京，是用于验证 LangGraph 节点和引用的本地测试证据。"
    ),
    metadata={
        "doc_id": "studio-test-document",
        "document_id": "studio-test-document",
        "document_revision_id": "studio-test-revision",
        "parent_id": "studio-test-parent",
        "chunk_id": "studio-test-chunk",
        "title": "Studio 测试资料",
        "h2": "固定测试证据",
        "source": "local://studio-test",
        "last_verified_at": "2026-12-29",
    },
)


def create_studio_test_graph(
    *,
    checkpointer: BaseCheckpointSaver | None = None,
):
    parent_document = Document(
        id="studio-test-parent",
        page_content=TEST_DOCUMENT.page_content,
        metadata={
            **TEST_DOCUMENT.metadata,
            "document_kind": "parent",
            "section_index": 0,
        },
    )
    parent_store = ParentStore([parent_document])
    nodes = RagGraphNodes(
        retriever=RunnableLambda(lambda _query: [TEST_DOCUMENT]),
        answer_chain=RunnableLambda(
            lambda _input: "Studio 测试回答 [1]。"
        ),
        rewrite_chain=RunnableLambda(
            lambda _input: "Studio 测试改写查询"
        ),
        grader=lambda _question, _documents: EvidenceDecision(
            sufficient=True,
            reason="Studio 测试图固定判定证据充分",
        ),
        query_rewriter=lambda question, _current, _reason: question,
        parent_store=parent_store,
        retrieval_mode="hybrid_child",
    )

    def route_after_grade(
        state: RagGraphState,
    ) -> Literal["generate", "rewrite", "refuse"]:
        if state.get("evidence_sufficient", False):
            return "generate"
        if state["retry_count"] < 1:
            return "rewrite"
        return "refuse"

    builder = StateGraph(RagGraphState)
    builder.add_node("retrieve", nodes.retrieve)
    builder.add_node("grade_evidence", nodes.grade_evidence)
    builder.add_node("rewrite_query", nodes.rewrite_query)
    builder.add_node("generate", nodes.generate)
    builder.add_node("refuse", nodes.refuse)
    builder.add_node("review_answer", nodes.review_answer)

    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "grade_evidence")
    builder.add_conditional_edges(
        "grade_evidence",
        route_after_grade,
        {
            "generate": "generate",
            "rewrite": "rewrite_query",
            "refuse": "refuse",
        },
    )
    builder.add_edge("rewrite_query", "retrieve")
    builder.add_edge("refuse", END)
    builder.add_edge("generate", "review_answer")
    builder.add_edge("review_answer", END)
    return builder.compile(checkpointer=checkpointer)


graph = create_studio_test_graph()

from __future__ import annotations

from typing import Literal, NotRequired, TypedDict

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable
from langchain_qdrant import QdrantVectorStore
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from src.models.chat import create_chat_model
from src.config import LangxRagSettings, RetrievalMode
from src.ingestion.pipeline import load_corpus
from src.workflow.evidence import EvidenceGrader, create_evidence_grader
from src.workflow.nodes import (
    REWRITE_PROMPT,
    QueryRewriter,
    RagGraphNodes,
)
from src.retrieval.parent_store import ParentStore
from src.retrieval.pipeline import (
    create_hybrid_child_retriever,
    create_parent_document_retriever,
    open_vector_store,
)
from src.workflow.prompting import create_prompt


class RagGraphState(TypedDict):
    question: str
    retrieval_query: str
    retry_count: int
    documents: NotRequired[list[Document]]
    evidence_sufficient: NotRequired[bool]
    evidence_reason: NotRequired[str]
    answer: NotRequired[str]
    references: NotRequired[list[dict[str, object]]]
    citation_ids: NotRequired[list[int]]
    citation_warnings: NotRequired[list[str]]
    human_approved: NotRequired[bool]
    retrieval_mode: NotRequired[RetrievalMode]


def create_initial_state(question: str) -> RagGraphState:
    normalized = question.strip()

    if not normalized:
        raise ValueError("问题不能为空")

    return {
        "question": normalized,
        "retrieval_query": normalized,
        "retry_count": 0,
    }


def create_rag_graph(
    settings: LangxRagSettings,
    *,
    retriever: Runnable | None = None,
    max_rewrites: int | None = None,
    evidence_grader: EvidenceGrader | None = None,
    query_rewriter: QueryRewriter | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    human_review: bool = False,
    parent_store: ParentStore | None = None,
    retrieval_mode: RetrievalMode | None = None,
) -> tuple[QdrantVectorStore, Runnable]:
    if max_rewrites is None:
        max_rewrites = settings.graph_max_rewrites

    if max_rewrites < 0:
        raise ValueError("max_rewrites 不能小于 0")

    mode = retrieval_mode or settings.retrieval_mode
    corpus = (
        load_corpus(settings)
        if retriever is None
        else None
    )
    if parent_store is None:
        parent_store = ParentStore(
            corpus.parents
            if corpus is not None
            else ()
        )

    vector_store = open_vector_store(settings)
    if retriever is not None:
        active_retriever = retriever
    else:
        if corpus is None:
            raise RuntimeError("默认检索器缺少 Corpus")
        if mode == "parent_document":
            active_retriever = create_parent_document_retriever(
                vector_store,
                settings,
                parent_store=parent_store,
                parent_documents=corpus.parents,
            )
        else:
            active_retriever = create_hybrid_child_retriever(
                vector_store,
                settings,
                documents=corpus.children,
            )
    chat_model = create_chat_model(settings)
    answer_chain = create_prompt() | chat_model | StrOutputParser()
    rewrite_chain = REWRITE_PROMPT | chat_model | StrOutputParser()

    grader: EvidenceGrader = (
        evidence_grader
        if evidence_grader is not None
        else create_evidence_grader(
            settings,
            chat_model=chat_model,
        )
    )

    nodes = RagGraphNodes(
        retriever=active_retriever,
        answer_chain=answer_chain,
        rewrite_chain=rewrite_chain,
        grader=grader,
        query_rewriter=query_rewriter,
        parent_store=parent_store,
        retrieval_mode=mode,
    )

    def route_after_grade(
        state: RagGraphState,
    ) -> Literal["generate", "rewrite", "refuse"]:
        if state.get("evidence_sufficient", False):
            return "generate"

        if state["retry_count"] < max_rewrites:
            return "rewrite"

        return "refuse"

    builder = StateGraph(RagGraphState)
    builder.add_node("retrieve", nodes.retrieve)
    builder.add_node("grade_evidence", nodes.grade_evidence)
    builder.add_node("rewrite_query", nodes.rewrite_query)
    builder.add_node("generate", nodes.generate)
    builder.add_node("refuse", nodes.refuse)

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

    if human_review:
        builder.add_node("review_answer", nodes.review_answer)
        builder.add_edge("generate", "review_answer")
        builder.add_edge("review_answer", END)
    else:
        builder.add_edge("generate", END)

    return vector_store, builder.compile(checkpointer=checkpointer)

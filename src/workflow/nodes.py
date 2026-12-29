from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langgraph.types import interrupt
from pydantic import BaseModel, ConfigDict, Field

from src.config import RetrievalMode
from src.workflow.evidence import EvidenceGrader
from src.retrieval.parent_store import ParentStore
from src.workflow.prompting import format_documents
from src.workflow.references import build_citation_result

if TYPE_CHECKING:
    from src.workflow.graph import RagGraphState


REFUSAL_ANSWER = "当前资料不足，无法回答。"
HUMAN_REJECTED_ANSWER = "该回答未通过人工审核，暂不返回。"

REWRITE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "你是检索查询改写器，不负责回答用户问题。"
            "请根据证据不足的原因改写检索查询，"
            "使下一轮更容易搜到缺少的事实。"
            "不得改变原始问题的意图，"
            "不得省略问题中的对象、时间、数字和限制条件，"
            "不得编造问题没有出现的新实体或事实。"
            "只输出一条检索查询，不要解释。",
        ),
        (
            "human",
            "原始问题：\n{question}\n\n"
            "当前检索查询：\n{current_query}\n\n"
            "证据不足原因：\n{evidence_reason}\n\n"
            "请输出改写后的检索查询。",
        ),
    ]
)

QueryRewriter = Callable[[str, str, str], str]


class HumanReviewResponse(BaseModel):
    """人工审核恢复值的公开 Schema。"""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    approved: bool = Field(
        description=(
            "是否通过人工审核；true 表示批准，false 表示拒绝"
        ),
    )
    answer: str | None = Field(
        default=None,
        description=(
            "可选修订答案；仅在 approved=true 时用于替换原回答"
        ),
    )


def create_model_query_rewriter(
    rewrite_chain: Runnable,
) -> QueryRewriter:
    def rewrite_with_model(
        question: str,
        current_query: str,
        evidence_reason: str,
    ) -> str:
        reason = (
            evidence_reason.strip()
            or "现有证据不足以回答原始问题"
        )
        rewritten = rewrite_chain.invoke(
            {
                "question": question,
                "current_query": current_query,
                "evidence_reason": reason,
            }
        ).strip()
        return rewritten or question

    return rewrite_with_model


class RagGraphNodes:
    def __init__(
        self,
        *,
        retriever: Runnable,
        answer_chain: Runnable,
        rewrite_chain: Runnable,
        grader: EvidenceGrader,
        query_rewriter: QueryRewriter | None = None,
        parent_store: ParentStore | None = None,
        retrieval_mode: RetrievalMode = "hybrid_child",
    ) -> None:
        self._retriever = retriever
        self._answer_chain = answer_chain
        self._grader = grader
        self._parent_store = parent_store or ParentStore()
        self._retrieval_mode = retrieval_mode
        self._query_rewriter = (
            query_rewriter
            if query_rewriter is not None
            else create_model_query_rewriter(rewrite_chain)
        )

    def retrieve(
        self,
        state: RagGraphState,
    ) -> dict[str, object]:
        documents = self._retriever.invoke(state["retrieval_query"])
        return {
            "documents": documents,
            "retrieval_mode": self._retrieval_mode,
        }

    def grade_evidence(
        self,
        state: RagGraphState,
    ) -> dict[str, object]:
        decision = self._grader(
            state["question"],
            state.get("documents", []),
        )
        return {
            "evidence_sufficient": decision.sufficient,
            "evidence_reason": decision.reason,
        }

    def rewrite_query(
        self,
        state: RagGraphState,
    ) -> dict[str, object]:
        evidence_reason = (
            state.get("evidence_reason", "").strip()
            or "现有证据不足以回答原始问题"
        )
        next_query = self._query_rewriter(
            state["question"],
            state["retrieval_query"],
            evidence_reason,
        ).strip()

        if not next_query:
            next_query = state["question"]

        return {
            "retrieval_query": next_query,
            "retry_count": state["retry_count"] + 1,
        }

    def generate(
        self,
        state: RagGraphState,
    ) -> dict[str, object]:
        documents = state.get("documents", [])
        context = format_documents(documents)
        answer = self._answer_chain.invoke(
            {
                "context": context,
                "question": state["question"],
            }
        )
        citation_result = build_citation_result(
            answer,
            documents,
            parent_store=self._parent_store,
        )
        return {
            "answer": citation_result.answer,
            "references": list(citation_result.references),
            "citation_ids": list(citation_result.citation_ids),
            "citation_warnings": list(citation_result.warnings),
        }

    def refuse(
        self,
        state: RagGraphState,
    ) -> dict[str, object]:
        return {
            "answer": REFUSAL_ANSWER,
            "references": [],
            "citation_ids": [],
            "citation_warnings": [],
        }

    def review_answer(
        self,
        state: RagGraphState,
    ) -> dict[str, object]:
        response = interrupt(
            {
                "type": "answer_review",
                "question": state["question"],
                "answer": state.get("answer", ""),
                "evidence_reason": state.get("evidence_reason", ""),
                "references": state.get("references", []),
                "citation_warnings": state.get(
                    "citation_warnings",
                    [],
                ),
            },
            response_schema=HumanReviewResponse,
        )
        approved = response.approved is True

        if not approved:
            return {
                "human_approved": False,
                "answer": HUMAN_REJECTED_ANSWER,
                "references": [],
                "citation_ids": [],
                "citation_warnings": [],
            }

        edited_answer = response.answer
        final_answer = (
            edited_answer.strip()
            if isinstance(edited_answer, str) and edited_answer.strip()
            else state.get("answer", "")
        )
        citation_result = build_citation_result(
            final_answer,
            state.get("documents", []),
            parent_store=self._parent_store,
        )
        return {
            "human_approved": True,
            "answer": citation_result.answer,
            "references": list(citation_result.references),
            "citation_ids": list(citation_result.citation_ids),
            "citation_warnings": list(citation_result.warnings),
        }

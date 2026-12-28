from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langgraph.types import interrupt

from langx_app.evidence import EvidenceGrader
from langx_app.prompting import format_documents

if TYPE_CHECKING:
    from langx_app.graph import RagGraphState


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
    ) -> None:
        self._retriever = retriever
        self._answer_chain = answer_chain
        self._grader = grader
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
        return {"documents": documents}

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
        context = format_documents(state.get("documents", []))
        answer = self._answer_chain.invoke(
            {
                "context": context,
                "question": state["question"],
            }
        )
        return {"answer": answer}

    def refuse(
        self,
        state: RagGraphState,
    ) -> dict[str, object]:
        return {"answer": REFUSAL_ANSWER}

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
            }
        )
        approved = (
            isinstance(response, Mapping)
            and response.get("approved") is True
        )

        if not approved:
            return {
                "human_approved": False,
                "answer": HUMAN_REJECTED_ANSWER,
            }

        edited_answer = (
            response.get("answer")
            if isinstance(response, Mapping)
            else None
        )
        final_answer = (
            edited_answer.strip()
            if isinstance(edited_answer, str) and edited_answer.strip()
            else state.get("answer", "")
        )
        return {
            "human_approved": True,
            "answer": final_answer,
        }

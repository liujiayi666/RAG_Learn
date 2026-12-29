from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from langgraph.types import Command

from langx_app.checkpointing import open_sqlite_checkpointer
from langx_app.chain import create_rag_chain
from langx_app.config import LangxRagSettings, RetrievalMode
from langx_app.graph import create_initial_state, create_rag_graph

RunMode = Literal["chain", "graph"]
ReviewDecision = Literal["approve", "reject"]


@dataclass(frozen=True)
class ReviewRequest:
    thread_id: str
    payload: Mapping[str, object]
    checkpoint_db_path: Path | None = None


@dataclass(frozen=True)
class GraphResponse:
    answer: str
    references: tuple[Mapping[str, object], ...]
    citation_warnings: tuple[str, ...]
    retrieval_mode: str = ""

    def as_dict(self) -> dict[str, object]:
        return {
            "answer": self.answer,
            "references": list(self.references),
            "citation_warnings": list(self.citation_warnings),
            "retrieval_mode": self.retrieval_mode,
        }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="langx-app",
        description="使用 LangChain LCEL 或 LangGraph 回答北京景点问题。",
    )
    parser.add_argument("question", nargs="?", help="要查询的自然语言问题")
    parser.add_argument(
        "--mode",
        choices=("chain", "graph"),
        default="chain",
        help="执行入口：chain 使用 LCEL，graph 使用 LangGraph（默认 chain）",
    )
    parser.add_argument(
        "--thread-id",
        help="graph 模式的 Checkpoint 线程 ID",
    )
    parser.add_argument(
        "--human-review",
        action="store_true",
        help="graph 生成后暂停，等待人工审核",
    )
    parser.add_argument(
        "--resume-review",
        choices=("approve", "reject"),
        help="恢复指定 thread 的人工审核",
    )
    parser.add_argument(
        "--checkpoint-db",
        type=Path,
        help="SQLite Checkpoint 文件路径（默认使用配置中的路径）",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="graph 模式输出结构化 JSON",
    )
    parser.add_argument(
        "--retrieval-mode",
        choices=("hybrid_child", "parent_document"),
        help="graph 检索模式（默认使用 RETRIEVAL_MODE 配置）",
    )
    return parser


def run_chain(question: str, settings: LangxRagSettings) -> str:
    vector_store, chain = create_rag_chain(settings)

    try:
        answer = chain.invoke(question)
        return str(answer)
    finally:
        vector_store.client.close()


def _extract_graph_response(result: object) -> GraphResponse:
    if not isinstance(result, Mapping) or not isinstance(
        result.get("answer"), str
    ):
        raise RuntimeError("LangGraph 没有返回有效 answer")

    raw_references = result.get("references", [])
    if (
        isinstance(raw_references, (str, bytes))
        or not isinstance(raw_references, Sequence)
        or not all(
            isinstance(reference, Mapping)
            for reference in raw_references
        )
    ):
        raise RuntimeError("LangGraph 返回了无效 references")
    references = tuple(
        dict(reference)
        for reference in raw_references
    )

    raw_warnings = result.get("citation_warnings", [])
    if (
        isinstance(raw_warnings, (str, bytes))
        or not isinstance(raw_warnings, Sequence)
    ):
        raise RuntimeError("LangGraph 返回了无效 citation_warnings")
    warnings = tuple(str(item) for item in raw_warnings)
    retrieval_mode = result.get("retrieval_mode", "")
    if not isinstance(retrieval_mode, str):
        raise RuntimeError("LangGraph 返回了无效 retrieval_mode")

    return GraphResponse(
        answer=result["answer"],
        references=references,
        citation_warnings=warnings,
        retrieval_mode=retrieval_mode,
    )


def _interrupt_payload(result: object) -> Mapping[str, object] | None:
    if not isinstance(result, Mapping):
        return None

    interrupts = result.get("__interrupt__")
    if not isinstance(interrupts, Sequence) or not interrupts:
        return None

    value = getattr(interrupts[0], "value", interrupts[0])
    if not isinstance(value, Mapping):
        raise RuntimeError("人工审核中断没有返回有效 payload")
    return value


def run_graph(
    question: str,
    settings: LangxRagSettings,
    *,
    thread_id: str | None = None,
    human_review: bool = False,
    resume_review: ReviewDecision | None = None,
    checkpoint_db_path: Path | None = None,
    retrieval_mode: RetrievalMode | None = None,
) -> GraphResponse | ReviewRequest:
    if resume_review is not None and thread_id is None:
        raise ValueError("恢复人工审核需要 thread_id")

    if human_review and thread_id is None:
        raise ValueError("human_review 需要 thread_id")

    if checkpoint_db_path is not None and thread_id is None:
        raise ValueError("checkpoint_db_path 需要 thread_id")

    if thread_id is None:
        vector_store, graph = create_rag_graph(
            settings,
            retrieval_mode=retrieval_mode,
        )

        try:
            result = graph.invoke(create_initial_state(question))
            return _extract_graph_response(result)
        finally:
            vector_store.client.close()

    config = {"configurable": {"thread_id": thread_id}}
    checkpoint_path = checkpoint_db_path or settings.checkpoint_db_path

    with open_sqlite_checkpointer(checkpoint_path) as checkpointer:
        vector_store, graph = create_rag_graph(
            settings,
            checkpointer=checkpointer,
            human_review=human_review or resume_review is not None,
            retrieval_mode=retrieval_mode,
        )

        try:
            if resume_review is not None:
                result = graph.invoke(
                    Command(
                        resume={
                            "approved": resume_review == "approve",
                        }
                    ),
                    config=config,
                )
            else:
                result = graph.invoke(
                    create_initial_state(question),
                    config=config,
                )

            payload = _interrupt_payload(result)
            if payload is not None:
                return ReviewRequest(
                    thread_id=thread_id,
                    payload=payload,
                    checkpoint_db_path=checkpoint_db_path,
                )

            return _extract_graph_response(result)
        finally:
            vector_store.client.close()


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = LangxRagSettings()

    if args.mode == "chain":
        if not args.question:
            parser.error("chain 模式需要提供 question")
        if (
            args.thread_id
            or args.human_review
            or args.resume_review
            or args.checkpoint_db
            or args.retrieval_mode
        ):
            parser.error("thread/checkpoint/human review 仅用于 graph 模式")
        if args.json:
            parser.error("--json 仅用于 graph 模式")
        answer = run_chain(args.question, settings)
        print(answer)
        return

    if args.resume_review is not None:
        if not args.thread_id:
            parser.error("--resume-review 需要 --thread-id")
        if args.question:
            parser.error("--resume-review 不接受新的 question")
        if args.human_review:
            parser.error("--resume-review 不能与 --human-review 同时使用")
    else:
        if not args.question:
            parser.error("graph 模式需要提供 question")
        if args.human_review and not args.thread_id:
            parser.error("--human-review 需要 --thread-id")

    if args.checkpoint_db and not args.thread_id:
        parser.error("--checkpoint-db 需要 --thread-id")

    outcome = run_graph(
        args.question or "",
        settings,
        thread_id=args.thread_id,
        human_review=args.human_review,
        resume_review=args.resume_review,
        checkpoint_db_path=args.checkpoint_db,
        retrieval_mode=args.retrieval_mode,
    )

    if isinstance(outcome, ReviewRequest):
        if args.json:
            print(
                json.dumps(
                    {
                        "status": "interrupted",
                        "thread_id": outcome.thread_id,
                        "review": outcome.payload,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return
        print("等待人工审核，State 已保存到 Checkpoint：")
        print(
            json.dumps(
                outcome.payload,
                ensure_ascii=False,
                indent=2,
            )
        )
        print("恢复命令：")
        command = [
            "uv run --project apps/langx_app --env-file .env langx-app",
            "--mode graph",
            f"--thread-id {outcome.thread_id}",
            "--resume-review approve|reject",
        ]
        if outcome.checkpoint_db_path is not None:
            command.append(
                f"--checkpoint-db {outcome.checkpoint_db_path}"
            )
        print(" ".join(command))
        return

    if args.json:
        print(
            json.dumps(
                outcome.as_dict(),
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    print(outcome.answer)

    if outcome.references:
        print("\n参考资料：")
        for reference in outcome.references:
            number = reference.get("number", "?")
            title = reference.get("title", "未知标题")
            section = reference.get("section", "未标注章节")
            source = reference.get("source", "")
            verified_at = reference.get(
                "last_verified_at",
                "",
            )
            print(f"[{number}] {title} · {section}")
            if source:
                verification = (
                    f"（资料验证时间：{verified_at}）"
                    if verified_at
                    else ""
                )
                print(f"    {source}{verification}")

    if outcome.citation_warnings:
        print("\n引用校验提示：")
        for warning in outcome.citation_warnings:
            print(f"- {warning}")


if __name__ == "__main__":
    main()

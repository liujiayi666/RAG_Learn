from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal

from langx_app.config import LangxRagSettings, RetrievalMode
from langx_app.evaluation import (
    EVALUATION_DIR,
    QUESTION_BANK_PATH,
    evaluate_modes,
    filter_cases,
    load_question_bank,
)

ModeArgument = Literal["both", "hybrid_child", "parent_document"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "运行 Langx LangGraph 评估并生成 Ragas 兼容报告。"
        ),
    )
    parser.add_argument(
        "--retrieval-mode",
        choices=("both", "hybrid_child", "parent_document"),
        default="both",
        help="要评估的检索模式（默认两种都跑）",
    )
    parser.add_argument(
        "--case-id",
        action="append",
        dest="case_ids",
        help="只运行指定题号，可重复传入",
    )
    parser.add_argument(
        "--question-bank",
        type=Path,
        default=QUESTION_BANK_PATH,
        help="问题库 YAML 路径",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=EVALUATION_DIR,
        help="评估报告输出目录",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅检查问题库与模式，不调用模型",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    all_cases = load_question_bank(args.question_bank)
    case_ids = set(args.case_ids) if args.case_ids else None
    cases = filter_cases(all_cases, case_ids)
    modes: list[RetrievalMode] = (
        ["hybrid_child", "parent_document"]
        if args.retrieval_mode == "both"
        else [args.retrieval_mode]
    )

    print("cases:", len(cases))
    print(
        "case_ids:",
        ", ".join(case.id for case in cases),
    )
    print("modes:", ", ".join(modes))

    if args.dry_run:
        return 0

    settings = LangxRagSettings()
    results = evaluate_modes(
        settings,
        cases,
        modes,
        output_dir=args.output_dir,
    )

    for report, report_path in results:
        print(
            f"{report['retrieval_mode']}: "
            f"errors={report['error_count']} "
            f"report={report_path}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

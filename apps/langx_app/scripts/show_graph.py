from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal

from langgraph.checkpoint.memory import InMemorySaver

from langx_app.config import LangxRagSettings
from langx_app.graph import create_rag_graph

GraphFormat = Literal["png", "ascii", "mermaid"]

APP_ROOT = Path(__file__).resolve().parents[1]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="显示 langx_app 的 LangGraph 图结构。",
    )
    parser.add_argument(
        "--format",
        choices=("png", "ascii", "mermaid"),
        default="png",
        help="输出格式：png 生成图片，ascii 打印终端图，mermaid 打印源码",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=APP_ROOT / "graph.png",
        help="png 格式的输出路径（默认 apps/langx_app/graph.png）",
    )
    parser.add_argument(
        "--human-review",
        action="store_true",
        help="在图中包含人工审核节点",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    settings = LangxRagSettings()
    vector_store, compiled_graph = create_rag_graph(
        settings,
        human_review=args.human_review,
        checkpointer=(
            InMemorySaver()
            if args.human_review
            else None
        ),
    )

    try:
        drawing = compiled_graph.get_graph()

        if args.format == "mermaid":
            print(drawing.draw_mermaid())
            return

        if args.format == "ascii":
            try:
                print(drawing.draw_ascii())
            except ImportError as exc:
                raise SystemExit(
                    "ASCII 模式需要 grandalf，请运行：\n"
                    "uv run --with grandalf python scripts/show_graph.py "
                    "--format ascii"
                ) from exc
            return

        args.output.parent.mkdir(parents=True, exist_ok=True)
        drawing.draw_mermaid_png(output_file_path=str(args.output))
        print(f"图已生成：{args.output}")
    finally:
        vector_store.client.close()


if __name__ == "__main__":
    main()

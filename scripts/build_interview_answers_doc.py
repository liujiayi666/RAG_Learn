from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = REPOSITORY_ROOT / "docs" / "interview-answer-book-src"
DEFAULT_OUTPUT = (
    REPOSITORY_ROOT
    / "docs"
    / "北京景点RAG项目面试题库与参考答案.docx"
)

BODY_FONT = "Songti SC"
HEADING_FONT = "Heiti SC"
LATIN_FONT = "Menlo"
INK = RGBColor(0, 0, 0)
TABLE_HEADER = "315D7C"
TABLE_ALT = "EEF4F8"
TABLE_BORDER = "C8D0D8"


def set_run_fonts(
    run,
    *,
    east_asia: str = BODY_FONT,
    latin: str = BODY_FONT,
) -> None:
    run.font.name = latin
    r_pr = run._element.get_or_add_rPr()
    r_fonts = r_pr.rFonts
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.insert(0, r_fonts)
    r_fonts.set(qn("w:ascii"), latin)
    r_fonts.set(qn("w:hAnsi"), latin)
    r_fonts.set(qn("w:cs"), latin)
    r_fonts.set(qn("w:eastAsia"), east_asia)


def configure_style(
    doc: Document,
    style_name: str,
    *,
    east_asia: str,
    latin: str,
    size: float,
    bold: bool = False,
) -> None:
    style = doc.styles[style_name]
    style.font.name = latin
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.color.rgb = INK
    r_pr = style.element.get_or_add_rPr()
    r_fonts = r_pr.rFonts
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.insert(0, r_fonts)
    for key in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
        r_fonts.attrib.pop(qn(f"w:{key}"), None)
    r_fonts.set(qn("w:ascii"), latin)
    r_fonts.set(qn("w:hAnsi"), latin)
    r_fonts.set(qn("w:cs"), latin)
    r_fonts.set(qn("w:eastAsia"), east_asia)


def set_cell_margins(cell, *, top: int, start: int, bottom: int, end: int) -> None:
    cell_properties = cell._tc.get_or_add_tcPr()
    margins = cell_properties.first_child_found_in("w:tcMar")
    if margins is None:
        margins = OxmlElement("w:tcMar")
        cell_properties.append(margins)
    for margin_name, width in (
        ("top", top),
        ("start", start),
        ("bottom", bottom),
        ("end", end),
    ):
        node = margins.find(qn(f"w:{margin_name}"))
        if node is None:
            node = OxmlElement(f"w:{margin_name}")
            margins.append(node)
        node.set(qn("w:w"), str(width))
        node.set(qn("w:type"), "dxa")


def shade_cell(cell, fill: str) -> None:
    cell_properties = cell._tc.get_or_add_tcPr()
    shading = cell_properties.find(qn("w:shd"))
    if shading is None:
        shading = OxmlElement("w:shd")
        cell_properties.append(shading)
    shading.set(qn("w:fill"), fill)
    shading.set(qn("w:val"), "clear")


def set_repeat_table_header(row) -> None:
    row_properties = row._tr.get_or_add_trPr()
    repeat = OxmlElement("w:tblHeader")
    repeat.set(qn("w:val"), "true")
    row_properties.append(repeat)


def set_cannot_split(row) -> None:
    row_properties = row._tr.get_or_add_trPr()
    cannot_split = OxmlElement("w:cantSplit")
    row_properties.append(cannot_split)


def set_table_borders(table, color: str) -> None:
    table_properties = table._tbl.tblPr
    borders = table_properties.find(qn("w:tblBorders"))
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        table_properties.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        border = borders.find(qn(f"w:{edge}"))
        if border is None:
            border = OxmlElement(f"w:{edge}")
            borders.append(border)
        border.set(qn("w:val"), "single")
        border.set(qn("w:sz"), "4")
        border.set(qn("w:space"), "0")
        border.set(qn("w:color"), color)


def set_table_fixed_layout(table) -> None:
    table_properties = table._tbl.tblPr
    layout = table_properties.find(qn("w:tblLayout"))
    if layout is None:
        layout = OxmlElement("w:tblLayout")
        table_properties.append(layout)
    layout.set(qn("w:type"), "fixed")


def add_inline_markup(
    paragraph,
    text: str,
    *,
    base_size: float | None = None,
    force_bold: bool = False,
) -> None:
    pattern = re.compile(r"(\*\*.*?\*\*|`[^`]+`)")
    for token in pattern.split(text):
        if not token:
            continue
        is_bold = token.startswith("**") and token.endswith("**")
        is_code = token.startswith("`") and token.endswith("`")
        content = token[2:-2] if is_bold else token[1:-1] if is_code else token
        run = paragraph.add_run(content)
        run.bold = force_bold or is_bold
        if base_size is not None:
            run.font.size = Pt(base_size)
        if is_code:
            set_run_fonts(run, east_asia=BODY_FONT, latin=LATIN_FONT)
            if base_size is not None:
                run.font.size = Pt(base_size - 0.6)
        else:
            set_run_fonts(run)


def add_body_paragraph(doc: Document, text: str):
    paragraph = doc.add_paragraph(style="Normal")
    add_inline_markup(paragraph, text)
    return paragraph


def add_heading(doc: Document, text: str, level: int):
    paragraph = doc.add_paragraph(style=f"Heading {level}")
    add_inline_markup(paragraph, text, force_bold=True)
    return paragraph


def parse_markdown_table(lines: list[str]) -> list[list[str]]:
    rows: list[list[str]] = []
    for index, line in enumerate(lines):
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if index == 1 and all(
            re.fullmatch(r":?-{3,}:?", cell.replace(" ", ""))
            for cell in cells
        ):
            continue
        rows.append(cells)
    return rows


def add_markdown_table(doc: Document, lines: list[str]) -> None:
    rows = parse_markdown_table(lines)
    if not rows:
        return
    column_count = len(rows[0])
    table = doc.add_table(rows=len(rows), cols=column_count)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_fixed_layout(table)
    set_table_borders(table, TABLE_BORDER)

    usable_width = 6.5
    widths = (
        [1.15, 2.05, 3.30]
        if column_count == 3
        else [1.62, 4.88]
        if column_count == 2
        else [usable_width / column_count] * column_count
    )

    for row_index, row in enumerate(table.rows):
        set_cannot_split(row)
        if row_index == 0:
            set_repeat_table_header(row)
        for column_index, cell in enumerate(row.cells):
            cell.width = Inches(widths[column_index])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.TOP
            set_cell_margins(cell, top=70, start=85, bottom=70, end=85)
            if row_index == 0:
                shade_cell(cell, TABLE_HEADER)
            elif row_index % 2 == 0:
                shade_cell(cell, TABLE_ALT)

            output = cell.text
            if output:
                output = output.strip()
            cell.text = ""
            paragraph = cell.paragraphs[0]
            paragraph.style = doc.styles["Normal"]
            paragraph.paragraph_format.space_before = Pt(0)
            paragraph.paragraph_format.space_after = Pt(0)
            paragraph.paragraph_format.line_spacing = 1.05
            text = rows[row_index][column_index]
            add_inline_markup(
                paragraph,
                text,
                base_size=8.8,
                force_bold=row_index == 0,
            )
            if row_index == 0:
                for run in paragraph.runs:
                    run.font.color.rgb = RGBColor(255, 255, 255)

    spacer = doc.add_paragraph(style="Normal")
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(2)
    spacer.paragraph_format.line_spacing = 0.5


def add_page_number_footer(section, label: str) -> None:
    footer = section.footer
    footer.is_linked_to_previous = False
    paragraph = footer.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.space_after = Pt(0)
    run = paragraph.add_run(label)
    set_run_fonts(run)
    run.font.size = Pt(8.5)
    run.font.color.rgb = RGBColor(90, 90, 90)
    tab = OxmlElement("w:ptab")
    tab.set(qn("w:alignment"), "right")
    tab.set(qn("w:relativeTo"), "margin")
    tab.set(qn("w:leader"), "none")
    paragraph.add_run()._r.append(tab)
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    paragraph._p.append(field)


def setup_document() -> Document:
    doc = Document()
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.header_distance = Inches(0.45)
    section.footer_distance = Inches(0.48)

    configure_style(
        doc,
        "Normal",
        east_asia=BODY_FONT,
        latin=BODY_FONT,
        size=10.5,
    )
    normal = doc.styles["Normal"]
    normal.paragraph_format.line_spacing = 1.12
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(5)
    normal.paragraph_format.widow_control = True

    configure_style(
        doc,
        "Title",
        east_asia=HEADING_FONT,
        latin=HEADING_FONT,
        size=21,
        bold=True,
    )
    title_style = doc.styles["Title"]
    for border in title_style.element.xpath("./w:pPr/w:pBdr/w:bottom"):
        border.set(qn("w:val"), "nil")
    title_style.paragraph_format.space_before = Pt(0)
    title_style.paragraph_format.space_after = Pt(12)
    title_style.paragraph_format.keep_with_next = True

    configure_style(
        doc,
        "Heading 1",
        east_asia=HEADING_FONT,
        latin=HEADING_FONT,
        size=15.5,
        bold=True,
    )
    h1 = doc.styles["Heading 1"]
    h1.paragraph_format.space_before = Pt(14)
    h1.paragraph_format.space_after = Pt(7)
    h1.paragraph_format.keep_with_next = True
    h1.paragraph_format.keep_together = True

    configure_style(
        doc,
        "Heading 2",
        east_asia=HEADING_FONT,
        latin=HEADING_FONT,
        size=11.4,
        bold=True,
    )
    h2 = doc.styles["Heading 2"]
    h2.paragraph_format.space_before = Pt(9)
    h2.paragraph_format.space_after = Pt(3.5)
    h2.paragraph_format.keep_with_next = True
    h2.paragraph_format.keep_together = True

    configure_style(
        doc,
        "Heading 3",
        east_asia=HEADING_FONT,
        latin=HEADING_FONT,
        size=11,
        bold=True,
    )

    add_page_number_footer(
        section,
        "北京景点 RAG 项目 · 面试题库与参考答案",
    )
    return doc


def add_cover(doc: Document, main_headings: list[str]) -> None:
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(84)

    title = doc.add_paragraph(style="Title")
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("北京景点 RAG 项目面试题库与参考答案")
    set_run_fonts(run, east_asia=HEADING_FONT, latin=HEADING_FONT)
    run.bold = True
    run.font.size = Pt(21)

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.paragraph_format.space_before = Pt(4)
    subtitle.paragraph_format.space_after = Pt(18)
    run = subtitle.add_run("191 道分层题　·　10 道代码追问　·　12 项设计挑战")
    set_run_fonts(run, east_asia=HEADING_FONT, latin=HEADING_FONT)
    run.font.size = Pt(12)
    run.font.color.rgb = RGBColor(70, 70, 70)

    statement = doc.add_paragraph()
    statement.alignment = WD_ALIGN_PARAGRAPH.CENTER
    statement.paragraph_format.left_indent = Inches(0.55)
    statement.paragraph_format.right_indent = Inches(0.55)
    statement.paragraph_format.space_after = Pt(26)
    run = statement.add_run(
        "以项目答辩为标准，既能讲清原理，也能打开代码说明设计、边界与改进。"
    )
    set_run_fonts(run)
    run.font.size = Pt(11)
    run.font.color.rgb = RGBColor(55, 55, 55)

    facts = [
        ("版本基线", "2026 年 12 月 30 日工作区代码"),
        ("索引事实", "固定 Collection v4 · 13 份文档 · 55 个 Child Point"),
        ("模型事实", "Qwen3-VL-Embedding-8B · 4096 维 Cosine · DeepSeek Chat"),
        ("使用方法", "先按题意口述，再对照答案补上代码事实、局限与替代方案"),
    ]
    table = doc.add_table(rows=len(facts), cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_fixed_layout(table)
    set_table_borders(table, TABLE_BORDER)
    widths = [1.25, 5.15]
    for index, (label, value) in enumerate(facts):
        for column, text in enumerate((label, value)):
            cell = table.cell(index, column)
            cell.width = Inches(widths[column])
            set_cell_margins(cell, top=90, start=95, bottom=90, end=95)
            if column == 0:
                shade_cell(cell, "EAF1F6")
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.space_after = Pt(0)
            paragraph.paragraph_format.line_spacing = 1.05
            run = paragraph.add_run(text)
            set_run_fonts(run)
            run.font.size = Pt(9.5)
            run.bold = column == 0

    doc.add_page_break()


def add_reader_guide(doc: Document, main_headings: list[str]) -> None:
    add_heading(doc, "如何使用参考答案", 1)
    add_body_paragraph(
        doc,
        "这不是只需要背结论的“八股文”答案册。每道参考答案都按面试中可以直接口述的结构写：先给结论，再解释机制、代码事实与适用边界。涉及项目现状的回答，以当前仓库为准；属于通用原理或生产改进的内容，会明确说明与当前实现的区别。",
    )
    add_body_paragraph(
        doc,
        "建议采用三轮练习。第一轮只看题目，用 20 至 30 秒说主线；第二轮打开对应文件，用输入、输出、关键变量、失败点和替代方案补齐代码细节；第三轮随机抽题，连续回答一个请求如何经过离线索引、在线检索、证据门控、生成和引用。若口述与答案出现分歧，应回到代码核对，不把文档当作永远正确的接口说明。",
    )
    add_body_paragraph(
        doc,
        "题目保留原有的优先级精神：项目整体、增量索引、检索与工作流应达到脱口而出；框架与代码追问应能指出文件；多用户、海量数据、零停机迁移属于进一步设计，不应误说成当前已经实现。",
    )

    add_heading(doc, "版本基线与关键纠偏", 1)
    baseline_rows = [
        ("当前 Collection", "`langchain_attractions_v4`。附件中的 v3 是旧描述，当前 README 仍有少量滞后文字，应以代码常量为准。"),
        ("向量与模型", "当前 Manifest 使用 `Qwen/Qwen3-VL-Embedding-8B`，Qdrant 实测为 4096 维 Cosine；Chat 使用 `deepseek-ai/DeepSeek-V4-Flash`。"),
        ("BM25 分词", "实际是 `jieba.cut` 后过滤空白；没有使用 `lcut_for_search`，也没有 NFKC 与大小写归一。"),
        ("默认检索", "配置默认 `parent_document`；固定评估脚本评估 `hybrid_child`。两种模式的引用范围与 ID 必须分清。"),
        ("发布一致性", "Registry 最后提交、同步幂等可重跑，但固定 Collection 的 Upsert 与 Delete 不是事务，不能承诺零混合。"),
        ("评估范围", "当前有 20 题问题库、人工评项和四项 Ragas；Recall@K、MRR 是应当掌握并可补充的检索指标。"),
    ]
    table = doc.add_table(rows=len(baseline_rows) + 1, cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_fixed_layout(table)
    set_table_borders(table, TABLE_BORDER)
    widths = [1.45, 5.05]
    headers = ("检查项", "当前事实")
    all_rows = [headers, *baseline_rows]
    for row_index, row in enumerate(all_rows):
        set_cannot_split(table.rows[row_index])
        if row_index == 0:
            set_repeat_table_header(table.rows[row_index])
        for column_index, text in enumerate(row):
            cell = table.cell(row_index, column_index)
            cell.width = Inches(widths[column_index])
            set_cell_margins(cell, top=70, start=85, bottom=70, end=85)
            if row_index == 0:
                shade_cell(cell, TABLE_HEADER)
            elif row_index % 2 == 0:
                shade_cell(cell, TABLE_ALT)
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.space_after = Pt(0)
            paragraph.paragraph_format.line_spacing = 1.05
            add_inline_markup(
                paragraph,
                text,
                base_size=8.8,
                force_bold=row_index == 0,
            )
            if row_index == 0:
                for run in paragraph.runs:
                    run.font.color.rgb = RGBColor(255, 255, 255)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(2)
    add_heading(doc, "内容导航", 1)
    for heading in main_headings:
        paragraph = doc.add_paragraph(style="Normal")
        paragraph.paragraph_format.left_indent = Inches(0.12)
        paragraph.paragraph_format.space_after = Pt(2.5)
        paragraph.paragraph_format.line_spacing = 1.0
        run = paragraph.add_run(heading)
        set_run_fonts(run, east_asia=HEADING_FONT, latin=HEADING_FONT)
        run.font.size = Pt(9.7)

    doc.add_page_break()


def read_content_blocks() -> list[tuple[str, str | list[str]]]:
    blocks: list[tuple[str, str | list[str]]] = []
    for path in sorted(SOURCE_DIR.glob("*.md")):
        lines = path.read_text(encoding="utf-8").splitlines()
        index = 0
        while index < len(lines):
            line = lines[index].strip()
            if not line:
                index += 1
                continue
            if line.startswith("|"):
                table_lines: list[str] = []
                while index < len(lines) and lines[index].strip().startswith("|"):
                    table_lines.append(lines[index].strip())
                    index += 1
                blocks.append(("table", table_lines))
                continue
            if line.startswith("### "):
                blocks.append(("h2", line[4:].strip()))
            elif line.startswith("## "):
                blocks.append(("h1", line[3:].strip()))
            else:
                blocks.append(("p", line))
            index += 1
    return blocks


def validate_content(blocks: Iterable[tuple[str, str | list[str]]]) -> tuple[int, int, int]:
    question_numbers: list[int] = []
    code_questions = 0
    challenges = 0
    for kind, value in blocks:
        if kind != "h2" or not isinstance(value, str):
            continue
        question = re.match(r"^(\d+)\.", value)
        if question:
            question_numbers.append(int(question.group(1)))
        elif re.match(r"^K\d+\.", value):
            code_questions += 1
        elif re.match(r"^C\d+\.", value):
            challenges += 1
    expected = list(range(1, 192))
    if question_numbers != expected:
        missing = sorted(set(expected) - set(question_numbers))
        extra = sorted(set(question_numbers) - set(expected))
        duplicates = sorted(
            number
            for number in set(question_numbers)
            if question_numbers.count(number) > 1
        )
        raise ValueError(
            "题库编号校验失败："
            f"missing={missing}, extra={extra}, duplicates={duplicates}"
        )
    if code_questions != 10 or challenges != 12:
        raise ValueError(
            f"附录校验失败：code_questions={code_questions}, challenges={challenges}"
        )
    return len(question_numbers), code_questions, challenges


def build_document(output_path: Path) -> Path:
    blocks = read_content_blocks()
    question_count, code_count, challenge_count = validate_content(blocks)
    main_headings = [
        value
        for kind, value in blocks
        if kind == "h1" and isinstance(value, str)
    ]

    doc = setup_document()
    add_cover(doc, main_headings)
    add_reader_guide(doc, main_headings)

    for kind, value in blocks:
        if kind == "h1":
            add_heading(doc, str(value), 1)
        elif kind == "h2":
            add_heading(doc, str(value), 2)
        elif kind == "table":
            add_markdown_table(doc, list(value))
        else:
            add_body_paragraph(doc, str(value))

    properties = doc.core_properties
    properties.title = "北京景点 RAG 项目面试题库与参考答案"
    properties.subject = "Beijing Attractions RAG 项目答辩与工程追问"
    properties.author = ""
    properties.keywords = "RAG, Qdrant, BM25, RRF, LangGraph, Ragas, 面试"
    properties.comments = (
        f"{question_count} 道主题题、{code_count} 道代码追问、"
        f"{challenge_count} 项设计挑战；依据 2026-12-30 工作区代码核对。"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(".tmp.docx")
    doc.save(temporary)
    temporary.replace(output_path)
    return output_path


def main() -> None:
    output = build_document(DEFAULT_OUTPUT)
    print(output)


if __name__ == "__main__":
    main()

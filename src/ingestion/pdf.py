from __future__ import annotations

from pathlib import Path

from pypdf import PdfReader


class PdfLoadError(RuntimeError):
    """PDF 无法读取或没有原生文本层时抛出。"""


def load_pdf_text(path: Path) -> str:
    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted and not reader.decrypt(""):
            raise PdfLoadError(f"{path}: PDF 已加密，无法提取正文")
    except PdfLoadError:
        raise
    except Exception as error:
        raise PdfLoadError(f"{path}: 无法读取 PDF") from error

    pages: list[str] = []
    for page_number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception as error:
            raise PdfLoadError(
                f"{path}: 第 {page_number} 页提取失败"
            ) from error
        normalized = "\n".join(
            line.rstrip()
            for line in text.replace("\r\n", "\n").split("\n")
        ).strip()
        if normalized:
            pages.append(normalized)

    if not pages:
        raise PdfLoadError(
            f"{path}: PDF 没有原生文本层，当前不支持扫描版 PDF"
        )
    return "\n\n".join(pages)

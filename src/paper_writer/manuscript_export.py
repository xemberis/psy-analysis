"""独立论文初稿的三个导出格式。解析写作引擎使用的少量 Markdown 结构。"""

from __future__ import annotations

from html import escape
import io
import re

from src.utils.archive_names import document_name
from src.utils.privacy_ethics import export_pre_check


FORMATS = {
    "📄 Markdown (.md)": ("md", "text/markdown"),
    "📕 Word (.docx)": ("docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
    "🌐 HTML (.html)": ("html", "text/html"),
}


class DraftPrivacyError(ValueError):
    pass


def blocks(text):
    """逐行识别明确的标题、分隔线与项目符号。正文中的 # 不触发标题。"""
    for line in text.splitlines():
        if not line.strip():
            continue
        if line.strip() == "---":
            yield "hr", ""
        elif match := re.fullmatch(r"(#{1,3})\s+(.+)", line):
            yield "h" + str(len(match[1])), match[2]
        elif line.startswith("- "):
            yield "li", line[2:]
        else:
            yield "p", line


def _parts(text):
    """只转换成对的强调标记，显著性星号作为原始文本保留。"""
    for chunk in re.split(r"((?<!\*)\*\*[^*\n]+\*\*(?!\*)|(?<!\*)\*[^*\n]+\*(?!\*))", text):
        if len(chunk) > 4 and chunk.startswith("**") and chunk.endswith("**"):
            yield "strong", chunk[2:-2]
        elif len(chunk) > 2 and chunk.startswith("*") and chunk.endswith("*") and "*" not in chunk[1:-1]:
            yield "em", chunk[1:-1]
        elif chunk:
            yield "", chunk


def draft_html(markdown, title):
    parts = [
        '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{escape(title)}</title>",
        "<style>body{max-width:44rem;margin:auto;padding:1.2rem;line-height:1.85;"
        "color:#1e293b;overflow-wrap:anywhere;font-family:system-ui,sans-serif}"
        "h1{font-size:1.55rem}h2{font-size:1.28rem}h3{font-size:1.08rem}"
        "h1,h2,h3{line-height:1.4;break-after:avoid}p,li{orphans:2;widows:2}"
        "@media print{body{padding:0;color:black}}</style></head><body><main>",
    ]
    in_list = False
    for tag, line in blocks(markdown):
        if in_list and tag != "li":
            parts.append("</ul>")
        if tag == "li" and not in_list:
            parts.append("<ul>")
        in_list = tag == "li"
        if tag == "hr":
            parts.append("<hr>")
            continue
        content = "".join(f"<{style}>{escape(value)}</{style}>" if style else escape(value)
                          for style, value in _parts(line))
        parts.append(f"<{tag}>{content}</{tag}>")
    if in_list:
        parts.append("</ul>")
    parts.append("</main></body></html>")
    return "\n".join(parts)


def draft_word(markdown):
    from docx import Document
    from docx.oxml.ns import qn
    from docx.shared import Pt

    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    for tag, text in blocks(markdown):
        if tag == "hr":
            continue
        if tag.startswith("h"):
            paragraph = doc.add_heading(level=int(tag[1:]) - 1)
        else:
            paragraph = doc.add_paragraph(style="List Bullet" if tag == "li" else "Normal")
        for style, value in _parts(text):
            run = paragraph.add_run(value)
            if style == "strong":
                run.bold = True
            elif style == "em":
                run.italic = True
    out = io.BytesIO()
    doc.save(out)
    return out.getvalue()


def draft_download(engine, selected):
    """返回原生下载控件的数据，敏感文本只报告条数，不附原文。"""
    markdown = engine.assemble_manuscript()
    privacy = export_pre_check(markdown, source="论文初稿")
    if not privacy["safe"]:
        raise DraftPrivacyError(f"初稿检测到 {privacy['blocking_count']} 处敏感信息，请脱敏并重新生成。")
    ext, mime = FORMATS[selected]
    title = engine.state.generated_sections.get("title") or "论文初稿"
    filename = document_name(f"{title}.{ext}", f"论文初稿.{ext}")
    if ext == "docx":
        data = draft_word(markdown)
    elif ext == "html":
        data = draft_html(markdown, title).encode("utf-8")
    else:
        data = markdown.encode("utf-8")
    return {"data": data, "file_name": filename, "mime": mime}

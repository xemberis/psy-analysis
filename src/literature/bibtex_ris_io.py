"""BibTeX 和 RIS 格式导入导出。

第一版支持 BibTeX 的基本导入/导出，以及 RIS 导入。
不依赖外部库，使用正则解析。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class BibEntry:
    """标准化的文献条目。"""
    entry_type: str = "article"
    citation_key: str = ""
    title: str = ""
    author: str = ""
    year: str = ""
    journal: str = ""
    volume: str = ""
    number: str = ""
    pages: str = ""
    doi: str = ""
    abstract: str = ""
    keywords: str = ""
    extra: dict = field(default_factory=dict)

    def to_bibtex(self) -> str:
        lines = [f"@{self.entry_type}{{{self.citation_key},"]
        fields = [
            ("title", self.title),
            ("author", self.author),
            ("year", self.year),
            ("journal", self.journal),
            ("volume", self.volume),
            ("number", self.number),
            ("pages", self.pages),
            ("doi", self.doi),
            ("abstract", self.abstract),
            ("keywords", self.keywords),
        ]
        for key, val in fields:
            if val:
                lines.append(f"  {key} = {{{val}}},")
        for key, val in self.extra.items():
            if val:
                lines.append(f"  {key} = {{{val}}},")
        lines.append("}")
        return "\n".join(lines)


def _bracketed(text: str, start: int) -> tuple[str, int]:
    """读取嵌套花括号或引号中的字段，保留 LaTeX 的内层分组和转义字符。"""
    opening = text[start]
    depth = 0
    i = start + 1
    while i < len(text):
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
        elif depth == 0 and ch == ("}" if opening == "{" else '"'):
            return text[start + 1:i], i + 1
        i += 1
    raise ValueError("文献条目的引号或花括号未闭合。")


def parse_bibtex(text: str) -> list[BibEntry]:
    """解析常用 BibTeX 条目，包括行内条目、带引号的字段和未加引号的年份。"""
    entries = []
    entry_pattern = re.compile(r"@(\w+)\s*[{(]\s*([^,\n})]+),")
    field_pattern = re.compile(r"([\w-]+)\s*=\s*")
    pos = 0
    while match := entry_pattern.search(text, pos):
        pos = match.end()
        kind = match.group(1).lower()
        if kind in ("comment", "string", "preamble"):
            continue
        entry = BibEntry(entry_type=kind, citation_key=match.group(2).strip())
        while pos < len(text):
            if text[pos] in "})":
                pos += 1
                break
            if text[pos].isspace() or text[pos] == ",":
                pos += 1
                continue
            if text[pos] == "%":
                pos = text.find("\n", pos)
                if pos < 0:
                    raise ValueError("文献条目未闭合。")
                continue
            field = field_pattern.match(text, pos)
            if not field or field.end() == len(text):
                raise ValueError(f"第 {len(entries) + 1} 条文献的字段格式有误。")
            key = field.group(1).lower()
            pos = field.end()
            if text[pos] in '{"':
                val, pos = _bracketed(text, pos)
            else:
                end = pos
                while end < len(text) and text[end] not in ",})":
                    end += 1
                val, pos = text[pos:end], end
            if key in ("title", "author", "year", "journal", "volume", "number", "pages",
                       "doi", "abstract", "keywords"):
                setattr(entry, key, val.strip())
            else:
                entry.extra[key] = val.strip()
        else:
            raise ValueError("文献条目未闭合。")
        entries.append(entry)
    return entries


def parse_ris(text: str) -> list[BibEntry]:
    """解析 RIS 格式字符串。"""
    entries = []
    current: Optional[BibEntry] = None
    authors = []

    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue

        if len(line) < 5 or line[2:4] != "  " or line[4] != "-":
            continue

        tag = line[:2].strip()
        value = line[6:].strip() if len(line) > 6 else ""

        if tag == "TY":
            current = BibEntry()
            authors = []
            type_map = {"JOUR": "article", "BOOK": "book", "CONF": "inproceedings", "THES": "phdthesis"}
            current.entry_type = type_map.get(value, "misc")
        elif tag == "ER":
            if current:
                if authors:
                    current.author = " and ".join(authors)
                entries.append(current)
            current = None
            authors = []
        elif current:
            if tag == "TI" or tag == "T1":
                current.title = value
            elif tag == "AU" or tag == "A1":
                authors.append(value)
            elif tag == "PY" or tag == "Y1":
                current.year = value[:4] if len(value) >= 4 else value
            elif tag == "JO" or tag == "JF" or tag == "T2":
                current.journal = value
            elif tag == "VL":
                current.volume = value
            elif tag == "IS":
                current.number = value
            elif tag == "SP":
                current.pages = value
            elif tag == "EP":
                if current.pages:
                    current.pages = f"{current.pages}-{value}"
                else:
                    current.pages = value
            elif tag == "DO":
                current.doi = value
            elif tag == "AB":
                current.abstract = value
            elif tag == "KW":
                if current.keywords:
                    current.keywords += f", {value}"
                else:
                    current.keywords = value
            elif tag == "ID":
                current.citation_key = value

    if current:
        if authors:
            current.author = " and ".join(authors)
        entries.append(current)
    return entries


def entries_to_bibtex(entries: list[BibEntry]) -> str:
    """导出为 BibTeX 格式文本。"""
    return "\n\n".join(e.to_bibtex() for e in entries)


def entries_to_ris(entries: list[BibEntry]) -> str:
    """导出为 RIS 格式文本。"""
    lines = []
    type_map = {"article": "JOUR", "book": "BOOK", "inproceedings": "CONF", "phdthesis": "THES"}

    for e in entries:
        lines.append(f"TY  - {type_map.get(e.entry_type, 'GEN')}")
        if e.citation_key:
            lines.append(f"ID  - {e.citation_key}")
        if e.title:
            lines.append(f"TI  - {e.title}")
        if e.author:
            for author in e.author.split(" and "):
                lines.append(f"AU  - {author.strip()}")
        if e.year:
            lines.append(f"PY  - {e.year}")
        if e.journal:
            lines.append(f"JO  - {e.journal}")
        if e.volume:
            lines.append(f"VL  - {e.volume}")
        if e.number:
            lines.append(f"IS  - {e.number}")
        if e.pages:
            parts = e.pages.split("-")
            lines.append(f"SP  - {parts[0]}")
            if len(parts) > 1:
                lines.append(f"EP  - {parts[1]}")
        if e.doi:
            lines.append(f"DO  - {e.doi}")
        if e.abstract:
            lines.append(f"AB  - {e.abstract}")
        if e.keywords:
            for kw in e.keywords.split(","):
                lines.append(f"KW  - {kw.strip()}")
        lines.append("ER  - ")
        lines.append("")
    return "\n".join(lines)


def export_ris(entries: list[BibEntry]) -> str:
    """导出为 RIS 格式文本（Zotero / EndNote 通用，entries_to_ris 别名）。"""
    return entries_to_ris(entries)


def parse_cnki_refworks(text: str) -> list[BibEntry]:
    """解析知网（CNKI）RefWorks / NoteExpress 导出文本（RT/A1/T1/JF/YR/VO/IS/OP/K1/AB/DO）。"""
    entries: list[BibEntry] = []
    current: Optional[BibEntry] = None
    authors: list[str] = []
    keywords: list[str] = []

    def _flush():
        nonlocal current, authors, keywords
        if current is not None:
            if authors:
                current.author = " and ".join(authors)
            if keywords:
                current.keywords = ", ".join(keywords)
            if not current.citation_key and authors and current.year:
                current.citation_key = f"{authors[0]}{current.year}"
            entries.append(current)
        current = None
        authors = []
        keywords = []

    type_map = {
        "Journal Article": "article",
        "Dissertation/Thesis": "phdthesis",
        "Conference Proceedings": "inproceedings",
        "Book, Whole": "book",
    }

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = re.match(r"^([A-Z][A-Z0-9])\s+(.+)$", line)
        if not m:
            continue
        tag, val = m.group(1), m.group(2).strip()
        if tag == "RT":
            _flush()
            current = BibEntry(entry_type=type_map.get(val, "article"))
        elif current is not None:
            if tag in ("A1", "AU"):
                for part in re.split(r"[;；]", val):
                    if part.strip():
                        authors.append(part.strip())
            elif tag == "T1":
                current.title = val
            elif tag in ("JF", "JO"):
                current.journal = val
            elif tag == "YR":
                current.year = val[:4]
            elif tag == "VO":
                current.volume = val
            elif tag == "IS":
                current.number = val
            elif tag in ("OP", "SP"):
                current.pages = val
            elif tag == "K1":
                for kw in re.split(r"[;；,，]", val):
                    if kw.strip():
                        keywords.append(kw.strip())
            elif tag == "AB":
                current.abstract = val
            elif tag == "DO":
                current.doi = val
    _flush()
    return entries


def import_references_auto(text: str) -> list[BibEntry]:
    """自动识别并导入 BibTeX、RIS 或知网 RefWorks 文献文本。"""
    sample = (text or "").lstrip()
    if not sample:
        return []
    if "@" in sample[:200] and re.search(r"@\w+\s*[{(]", sample):
        return parse_bibtex(sample)
    if re.search(r"^TY\s{2}-", sample, flags=re.MULTILINE):
        return parse_ris(sample)
    if re.search(r"^RT\s+", sample, flags=re.MULTILINE):
        return parse_cnki_refworks(sample)
    return []

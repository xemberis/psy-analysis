"""Local citation identity and non-executing BibTeX parsing."""

from collections import defaultdict
import re


CITATION_MARKER = re.compile(r"\[@([^\]\s]+)\]")


def citation_markers(sections):
    return {
        marker
        for text in sections.values()
        for marker in CITATION_MARKER.findall(str(text))
    }


def citation_index(entries):
    """Map an ID or key to every matching entry and its one-based reference number."""
    index = defaultdict(list)
    for position, entry in enumerate(entries, 1):
        for marker in {entry["id"], entry.get("key", "")} - {""}:
            index[marker].append((position, entry))
    return dict(index)


def reject_new_citation_conflicts(before, after):
    """Existing ambiguous markers may be repaired, but writes cannot add a target."""
    previous = citation_index(before)
    for marker, matches in citation_index(after).items():
        if len(matches) <= 1:
            continue
        previous_ids = {entry["id"] for _, entry in previous.get(marker, [])}
        if any(entry["id"] not in previous_ids for _, entry in matches):
            raise ValueError(f"文献引用标记冲突（{marker}），请使用其他引用键。")


def preserve_cited_entries(sections, before, after):
    """A library edit must preserve the target of each resolved manuscript citation."""
    markers = citation_markers(sections)
    if not markers:
        return
    previous, updated = citation_index(before), citation_index(after)
    for marker in sorted(markers):
        old = previous.get(marker, [])
        if len(old) != 1:
            continue
        new = updated.get(marker, [])
        if len(new) != 1 or old[0][1]["id"] != new[0][1]["id"]:
            raise ValueError(
                f"论文正文仍引用 [@{marker}]。请先在正文替换或移除该标记并保存，再改键或删除文献。"
            )


def apa_year_labels(entries):
    """Disambiguate ordinary four-digit years for the same ordered authors."""
    groups = defaultdict(list)
    manually_labeled = set()
    for position, entry in enumerate(entries, 1):
        authors = tuple(
            " ".join(author.split()).casefold() for author in entry["authors"] if author.strip()
        )
        match = re.fullmatch(r"([0-9]{4})([A-Za-z]+)?", entry["year"])
        if authors and match:
            group_key = authors, match[1]
            if match[2]:
                manually_labeled.add(group_key)
            else:
                groups[group_key].append((entry["title"].strip().casefold(), position))

    labels = {}
    for group_key, group in groups.items():
        if (
            group_key in manually_labeled
            or not 2 <= len(group) <= 26
            or len({title for title, _ in group}) != len(group)
        ):
            continue
        _, year = group_key
        for i, (_, position) in enumerate(sorted(group)):
            labels[position] = f"{year}{chr(ord('a') + i)}"
    return labels


def parse_bibtex(text):
    entries, pos = [], 0
    while found := re.search(r"@(\w+)\s*\{", text[pos:]):
        kind = found.group(1).lower()
        start = pos + found.end()
        depth, quote, escaped, end = 1, False, False, start
        for end in range(start, len(text)):
            char = text[end]
            if escaped:
                escaped = False
                continue
            if char == "\\":
                escaped = True
            elif char == '"':
                quote = not quote
            elif not quote:
                depth += (char == "{") - (char == "}")
                if depth == 0:
                    break
        if depth:
            raise ValueError("BibTeX 括号未闭合，请核对导出文件。")
        body, pos = text[start:end], end + 1
        if kind in {"comment", "preamble", "string"}:
            continue
        if "," not in body:
            raise ValueError("BibTeX 缺少条目键或字段。")
        key, fields = body.split(",", 1)
        record, i = {}, 0
        while i < len(fields):
            match = re.match(r"\s*,?\s*([\w-]+)\s*=\s*", fields[i:])
            if not match:
                if fields[i:].strip().strip(","):
                    raise ValueError("BibTeX 字段无法识别，请导出 RIS 后重试。")
                break
            name, i = match.group(1).lower(), i + match.end()
            if i >= len(fields):
                raise ValueError("BibTeX 字段缺少值。")
            opener = fields[i]
            if opener in '{"':
                close = "}" if opener == "{" else '"'
                i += 1
                start, level, escape = i, 1, False
                while i < len(fields):
                    c = fields[i]
                    if escape:
                        escape = False
                    elif c == "\\":
                        escape = True
                    elif opener == "{" and c == "{":
                        level += 1
                    elif c == close:
                        level -= 1
                        if not level:
                            break
                    i += 1
                if level:
                    raise ValueError("BibTeX 字段未闭合。")
                value, i = fields[start:i], i + 1
            else:
                end = fields.find(",", i)
                end = len(fields) if end < 0 else end
                value, i = fields[i:end], end
            record[name] = re.sub(r"[{}]", "", value).strip()
        entries.append(
            {
                "key": key.strip(),
                "title": record.get("title", ""),
                "authors": re.split(r"\s+and\s+", record.get("author", ""))
                if record.get("author")
                else [],
                "year": record.get("year", ""),
                "journal": record.get("journal", record.get("booktitle", "")),
                "volume": record.get("volume", ""),
                "issue": record.get("number", ""),
                "pages": record.get("pages", "").replace("--", "–"),
                "doi": record.get("doi", ""),
                "url": record.get("url", ""),
                "abstract": record.get("abstract", ""),
            }
        )
    if not entries:
        raise ValueError("未读取到 BibTeX 文献。")
    return entries

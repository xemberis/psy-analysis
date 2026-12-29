"""Small non-executing BibTeX importer with balanced value parsing."""

import re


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

"""Read-only import review and append-only selection of local references."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from urllib.parse import unquote, urlsplit
from uuid import uuid4

from src.desk.publication import literature_entries, parse_references
from src.desk.publication_refs import citation_index, reject_new_citation_conflicts


def canonical_doi(value):
    value = unicodedata.normalize("NFKC", str(value or "")).strip()
    if re.match(r"^https?://(?:dx\.)?doi\.org/", value, re.IGNORECASE):
        value = urlsplit(value).path.lstrip("/")
    else:
        value = re.sub(r"^doi\s*:\s*", "", value, flags=re.IGNORECASE)
    return unquote(value).strip().casefold()


def normalized(value):
    value = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return "".join(c for c in value if c.isalnum())


def _authors(entry):
    return tuple(
        normalized(name) for name in entry.get("authors", []) if normalized(name)
    )


def _comparison(candidate, other):
    doi, old_doi = canonical_doi(candidate.get("doi")), canonical_doi(other.get("doi"))
    title, old_title = (
        normalized(candidate.get("title")),
        normalized(other.get("title")),
    )
    year, old_year = normalized(candidate.get("year")), normalized(other.get("year"))
    authors, old_authors = _authors(candidate), _authors(other)
    publication_differences = [
        label
        for key, label in (
            ("journal", "刊物不同"),
            ("volume", "卷号不同"),
            ("issue", "期号不同"),
            ("pages", "页码不同"),
        )
        if normalized(candidate.get(key))
        and normalized(other.get(key))
        and normalized(candidate.get(key)) != normalized(other.get(key))
    ]
    same_doi = bool(doi and old_doi and doi == old_doi)
    same_title = bool(title and title == old_title)
    if same_doi:
        differences = []
        if title and old_title and not same_title:
            differences.append("标题不同")
        if year and old_year and year != old_year:
            differences.append("年份不同")
        if authors and old_authors and authors != old_authors:
            differences.append("作者记录不同")
        differences.extend(publication_differences)
        if differences:
            return "review", "DOI 一致，但" + "、".join(
                differences
            ) + "，需核对是否为同一作品"
        return "duplicate", "规范化后的 DOI 完全一致，且已有元数据未见冲突"
    if not same_title:
        return None
    if doi and old_doi and doi != old_doi:
        return "review", "标题一致但 DOI 不同，不能据此认定重复"
    if year and old_year and year != old_year:
        return "new", "标题一致但年份不同，按独立作品保留"
    if authors and old_authors and authors != old_authors:
        return "new", "标题一致但作者记录不同，按独立作品保留"
    if publication_differences:
        return "review", "标题相同但" + "、".join(
            publication_differences
        ) + "，不能仅凭标题、年份和作者认定重复"
    if (
        year
        and old_year
        and year == old_year
        and authors
        and old_authors
        and authors == old_authors
    ):
        return "duplicate", "规范化标题、年份及完整作者记录一致"
    return "review", "标题相近，年份或作者信息不足，不能据此认定重复"


def source_hash(text, fmt):
    return hashlib.sha256((str(fmt) + "\n" + text).encode("utf-8")).hexdigest()


def review_import(project, text, fmt):
    if not isinstance(fmt, str) or fmt not in {"ris", "json", "bib", "bibtex"}:
        raise ValueError("请选择 RIS、BibTeX 或 JSON 文献文件。")
    incoming = parse_references(text, fmt)
    existing = literature_entries(project)
    doi_index, title_index = {}, {}

    def index(entry, source, position=None):
        target = {"entry": entry, "source": source, "position": position}
        if doi := canonical_doi(entry.get("doi")):
            doi_index.setdefault(doi, []).append(target)
        title_index.setdefault(normalized(entry.get("title")), []).append(target)

    for entry in existing:
        index(entry, "library")
    keys = set(citation_index(existing))
    rows = []
    for position, raw in enumerate(incoming):
        entry = dict(raw)
        by_doi = doi_index.get(canonical_doi(entry.get("doi")), [])
        by_title = title_index.get(normalized(entry.get("title")), [])
        truncated = len(by_doi) > 12 or len(by_title) > 12
        candidates = by_doi[:12] + by_title[:12]
        seen, matches, outcomes = set(), [], []
        for target in candidates:
            identity = (
                target["source"],
                target["position"]
                if target["source"] == "incoming"
                else target["entry"]["id"],
            )
            if identity in seen:
                continue
            seen.add(identity)
            comparison = _comparison(entry, target["entry"])
            if comparison is None:
                continue
            state, reason = comparison
            outcomes.append(state)
            if len(matches) < 6:
                other = target["entry"]
                matches.append(
                    {
                        "source": target["source"],
                        "position": target["position"],
                        "id": other["id"],
                        "title": other["title"],
                        "year": other.get("year", ""),
                        "authors": other.get("authors", []),
                        "doi": other.get("doi", ""),
                        "journal": other.get("journal", ""),
                        "volume": other.get("volume", ""),
                        "issue": other.get("issue", ""),
                        "pages": other.get("pages", ""),
                        "reason": reason,
                        "has_evidence": bool(
                            other.get("evidence") or other.get("note")
                        ),
                        "state": state,
                    }
                )
        state = (
            "review"
            if truncated or "review" in outcomes
            else "duplicate"
            if "duplicate" in outcomes
            else "new"
        )
        key_change = None
        original_key = entry.get("key", "")
        if original_key and original_key in keys:
            base_key = original_key[:180]
            suffix = 2
            while f"{base_key}_import{suffix}" in keys:
                suffix += 1
            entry["key"] = f"{base_key}_import{suffix}"
            key_change = {"from": original_key, "to": entry["key"]}
        if entry.get("key"):
            keys.add(entry["key"])
        reason = {
            "new": "未发现可认定为重复的记录，将作为独立文献新增",
            "duplicate": "发现高置信重复，默认跳过；仍可选择作为独立记录保留",
            "review": "存在元数据差异或信息不足，请对照后决定是否新增",
        }[state]
        if truncated:
            reason = (
                "同名或同 DOI 记录较多，仅展示部分候选；未自动判定重复，请对照后选择"
            )
        rows.append(
            {
                "index": position,
                "entry": entry,
                "state": state,
                "reason": reason,
                "matches": matches,
                "selected_default": state == "new",
                "key_change": key_change,
                "matches_more": truncated or len(outcomes) > len(matches),
            }
        )
        index(raw, "incoming", position)
    return {
        "revision": project["revision"],
        "source_hash": source_hash(text, fmt),
        "rows": rows,
        "counts": {
            state: sum(row["state"] == state for row in rows)
            for state in ("new", "duplicate", "review")
        },
    }


def append_selected(project, review, selected=None):
    rows = review["rows"]
    if selected is None:
        selected = [r["index"] for r in rows if r["selected_default"]]
    if (
        not isinstance(selected, list)
        or any(type(i) is not int or not 0 <= i < len(rows) for i in selected)
        or len(selected) != len(set(selected))
    ):
        raise ValueError("导入选择无效，请重新预览并勾选文献。")
    previous = literature_entries(project)
    entries = previous.copy()
    # Imports are always new records. An uploaded ID must never update an existing
    # reference or replace its evidence, even when the source is a project export.
    for index in sorted(selected):
        entries.append({**rows[index]["entry"], "id": str(uuid4())})
    reject_new_citation_conflicts(previous, entries)
    project["literature"] = entries
    return len(selected)

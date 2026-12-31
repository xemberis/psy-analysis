"""Reapply only a reviewed sequence of transformations to a fresh raw batch."""

from __future__ import annotations

import hashlib
import json


def external_batch(dataset, version):
    """Follow same-source steps, including imports made before the parent link was split."""
    versions = {v["id"]: v for v in dataset["versions"]}
    seen = set()
    while version and version["id"] not in seen:
        seen.add(version["id"])
        if (version.get("summary") or {}).get("kind") == "import":
            return True
        version = versions.get(version.get("parent_id"))
    return False


def lineage(dataset, version):
    versions = {v["id"]: v for v in dataset["versions"]}
    cursor = version
    chain = []
    visited = set()
    while cursor["rules"]:
        if cursor["id"] in visited or len(chain) >= 24:
            raise ValueError("处理步骤循环或过多，请手动核对。")
        visited.add(cursor["id"])
        chain.append(cursor["rules"])
        cursor = versions.get(cursor.get("parent_id"))
        if cursor is None:
            raise ValueError("处理步骤没有可追溯的原始版本。")
    return cursor, list(reversed(chain))


def source_signature(version, frame):
    meta = version.get("meta") or {}
    summary = version.get("summary") or {}
    spec = {
        "schema": [[col, str(dtype)] for col, dtype in frame.dtypes.items()],
        "mapping": meta.get("mapping") or {},
        "sheet": meta.get("sheet_name"),
        "design": summary.get("design_id"),
        "dictionary": summary.get("dictionary") or meta.get("dictionary") or {},
    }
    return hashlib.sha256(
        json.dumps(spec, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def replay(frame, version, recipes):
    from .tables import transform

    candidates = [r for r in recipes if r.get("steps")]
    if not candidates:
        return []
    source = source_signature(version, frame)
    steps = candidates[0]["steps"]
    if any(r.get("steps") != steps for r in candidates):
        raise ValueError("同一数据集有不同清洗方案，请先选择适用的规则。")
    if any(r.get("source_signature") != source for r in candidates):
        raise ValueError("原始字段、映射、工作表或量尺字典已变，清洗已暂停。")
    if not isinstance(steps, list) or len(steps) > 24:
        raise ValueError("清洗步骤无效。")
    results = []
    for rules in steps:
        current, summary = transform(frame, rules)
        if summary.get("warnings") or current.empty:
            raise ValueError("清洗出现警告或没有保留记录，请预览后手动处理。")
        results.append((current, rules, summary))
        frame = current
    return results

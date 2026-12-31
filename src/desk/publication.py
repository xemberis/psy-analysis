"""Version-aware local manuscript records and deliverables."""

from __future__ import annotations

import base64
import csv
import hashlib
import html
import io
import json
import re
import zipfile
from datetime import datetime, timezone
from uuid import uuid4

from src.desk.publication_lineage import (
    ROLE_LABELS,
    chapter_key,
    lineage_text,
    ordered_sections,
    reference_roles,
    run_lineage,
    section_label,
)
from src.desk.publication_refs import (
    CITATION_MARKER,
    apa_year_labels,
    citation_index,
    citation_markers,
)
from src.utils.privacy_ethics import export_pre_check

SECTION_LABELS = {
    "introduction": "引言与研究问题",
    "methods": "研究方法",
    "results": "研究结果",
    "discussion": "总讨论",
    "limitations": "局限与后续研究",
}


def now():
    return datetime.now(timezone.utc).isoformat()


def literature_entries(project):
    """Read legacy records without assigning a new random identity on each read."""
    entries = []
    for raw in project.get("literature", []):
        if not isinstance(raw, dict):
            raise ValueError("旧文献条目格式需要核对，请先保留项目备份。")  # noqa: TRY004 -- API input validation uses ValueError.
        digest = hashlib.sha256(
            json.dumps(raw, ensure_ascii=False, sort_keys=True, default=str).encode()
        ).hexdigest()[:24]
        entry = {**raw, "id": str(raw.get("id") or "legacy-" + digest)}
        for key in [
            "title",
            "year",
            "journal",
            "volume",
            "issue",
            "pages",
            "doi",
            "url",
            "abstract",
            "evidence",
            "locator",
            "note",
            "key",
        ]:
            entry[key] = str(entry.get(key) or "")
        authors = entry.get("authors", [])
        if isinstance(authors, str):
            authors = [a.strip() for a in re.split(r"[;；\n]", authors) if a.strip()]
        entry["authors"] = (
            [str(a) for a in authors] if isinstance(authors, list) else []
        )
        entry["source_level"] = (
            entry.get("source_level")
            if entry.get("source_level") in {"metadata", "abstract", "fulltext"}
            else "metadata"
        )
        entry["verified"] = bool(entry.get("verified"))
        entries.append(entry)
    return entries


def sample_description(result):
    """Display the engine's actual count range and observation unit."""
    unit = str(result.get("unit") or "个有效观测")
    if unit == "频数记录":
        unit = "条频数记录"
    bounds = result.get("n_range")
    if (
        isinstance(bounds, list)
        and len(bounds) == 2
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in bounds)
    ):
        if bounds[0] != bounds[1]:
            return (
                f"{bounds[0]:g}–{bounds[1]:g} {unit}（各变量或配对按实际可用记录计数）"
            )
        n = bounds[0]
    else:
        n = result.get("n", "待核对")
    return f"{n} {unit}"


def all_runs(project):
    return [
        {**r, "study_id": s["id"], "study_name": s.get("name", "未命名研究")}
        for s in project.get("studies", [])
        for r in s.get("runs", [])
    ]


def stale_run(project, run):
    study = next(
        (s for s in project.get("studies", []) if s["id"] == run.get("study_id")), {}
    )
    dataset = next(
        (d for d in study.get("datasets", []) if d["id"] == run.get("dataset_id")), None
    )
    return bool(
        run.get("stale")
        or not dataset
        or run.get("version_id") != dataset.get("active_version_id")
    )


def fingerprint(project):
    paper, runs = project.get("paper", {}), {r["id"]: r for r in all_runs(project)}
    refs = [
        {
            "id": rid,
            "run": runs.get(rid),
            "stale": stale_run(project, runs[rid]) if rid in runs else True,
        }
        for rid in paper.get("refs", [])
    ]
    content = {
        "refs": refs,
        "roles": reference_roles(project),
        "literature": project.get("literature", []),
        "style": paper.get("reference_style", "apa7"),
    }
    # Require a fresh review of previously acknowledged drafts that could
    # have attributed a replacement upload to the dataset's original design.
    linked = {
        (s["id"], ds["id"])
        for s in project.get("studies", [])
        for ds in s.get("datasets", [])
        if ds.get("collection_design_id") or ds.get("source_design_id")
    }
    for ref in refs:
        run = ref.get("run")
        if run and (run.get("study_id"), run.get("dataset_id")) in linked:
            chain = run_lineage(project, run)["chain"]
            if chain and chain[0].get("external_import"):
                ref["external_source"] = chain[0]["version_id"]
    return hashlib.sha256(
        json.dumps(content, ensure_ascii=False, sort_keys=True, default=str).encode()
    ).hexdigest()


SYNTHETIC_LABEL = "【含合成演练数据，仅供流程验证】"


def _contradictory_rm(run):
    """Pre-fix zero-error fits could save a missing F alongside p=0."""
    from .publication_figures import _finite

    if (run.get("plan") or {}).get("method") != "two_way_rm_anova":
        return False
    for table in (run.get("result") or {}).get("tables", []):
        if table.get("title") != "双因素重复测量方差分析表":
            continue
        for row in table["rows"]:
            values = dict(zip(table["columns"], row))
            if _finite(values.get("F")) is None and (
                values.get("原始 p") is not None or values.get("GG 校正 p") is not None
            ):
                return True
    return False


def analysis_reference_issue(run, *, stale):
    """Use the same analysis eligibility rules when adopting and exporting a reference."""
    if run.get("status") != "success":
        return "分析尚未成功，不能用于正式交付。"
    if not run.get("result"):
        return "分析记录缺少结果，不能用于正式交付。"
    if _contradictory_rm(run):
        return "历史重复测量记录中 F 缺失但仍有 p 值，请重新分析后引用。"
    if stale:
        return "数据或计分版本已变化，请重新分析并核对。"
    return None


def paper_status(project):
    paper, runs = project.get("paper", {}), {r["id"]: r for r in all_runs(project)}
    selected, issues = [], []
    for rid in paper.get("refs", []):
        run = runs.get(rid)
        if not run:
            issues.append({"id": rid, "reason": "分析记录已不存在，请移除引用。"})
            continue
        stale = stale_run(project, run)
        selected.append(
            {
                **run,
                "stale": stale,
                "citation_role": reference_roles(project).get(rid, "supplementary"),
                "provenance": run_lineage(project, run),
            }
        )
        if issue := analysis_reference_issue(run, stale=stale):
            issues.append({"id": rid, "reason": issue})
    sections = paper.get("sections", {})
    drafted = any(str(v).strip() for v in sections.values())
    expected = fingerprint(project)
    changed = bool(drafted and paper.get("review_fingerprint") != expected)
    has_synthetic = any(r["provenance"]["synthetic"] for r in selected) or any(
        SYNTHETIC_LABEL in str(value) for value in sections.values()
    )
    # The bundled demonstration project can still demonstrate document export,
    # with a permanent notice. Real projects can rehearse only up to the draft.
    block_synthetic = has_synthetic and not project.get("synthetic")
    citations = citation_markers(sections)
    index = citation_index(literature_entries(project))
    missing = sorted(citations - index.keys())
    ambiguous = sorted(marker for marker in citations & index.keys() if len(index[marker]) > 1)
    citation_issues = [
        {"id": f"citation:{marker}", "reason": f"正文标记 [@{marker}] 对应多条文献，请核对文献库。"}
        for marker in ambiguous
    ]
    return {
        "refs": selected,
        "issues": issues + citation_issues,
        "analysis_issues": issues,
        "review_required": changed,
        "fingerprint": expected,
        "missing_citations": missing,
        "ambiguous_citations": ambiguous,
        "drafted": drafted,
        "synthetic_blocked": block_synthetic,
        "can_export": drafted and not issues and not missing and not ambiguous and not changed and not block_synthetic,
        "available_runs": [
            {**r, "stale": stale_run(project, r)} for r in runs.values()
        ],
        "chapters": [
            {
                "id": s["id"],
                "name": s["name"],
                "section_keys": {
                    part: chapter_key(s["id"], part)
                    for part in ("methods", "results", "discussion")
                },
            }
            for s in project.get("studies", [])
        ],
        "section_labels": {
            key: section_label(key, project.get("studies", [])) for key in sections
        },
    }


def clean_entry(raw):
    if not isinstance(raw, dict):
        raise ValueError("请填写文献标题。")
    title = raw.get("title")
    if title is None or not str(title).strip():
        raise ValueError("请填写文献标题。")
    authors = raw.get("authors", [])
    if isinstance(authors, str):
        authors = [x.strip() for x in re.split(r"[;；\n]", authors) if x.strip()]
    if not isinstance(authors, list) or not all(isinstance(a, str) for a in authors):
        raise ValueError("文献作者应为姓名列表。")
    result = {
        k: "" if (value := raw.get(k)) is None else str(value).strip()
        for k in [
            "title",
            "year",
            "journal",
            "volume",
            "issue",
            "pages",
            "doi",
            "url",
            "abstract",
            "evidence",
            "locator",
            "note",
            "key",
        ]
    }
    if any(len(v) > 50000 for v in result.values()):
        raise ValueError("文献字段过长，请分条导入。")
    if result["key"] and (
        len(result["key"]) > 200 or re.search(r"[\[\]\s]", result["key"])
    ):
        raise ValueError("文献引用键最多 200 字符，不能包含空格或方括号。")
    if result["url"] and not re.match(
        r"^https?://[^\s]+$", result["url"], re.IGNORECASE
    ):
        raise ValueError("来源链接须为 http 或 https 地址。")
    level = raw.get("source_level", "metadata")
    if level not in {"metadata", "abstract", "fulltext"}:
        raise ValueError("请选择实际阅读的来源范围。")
    result.update(
        id=str(raw.get("id") or uuid4()),
        authors=authors,
        source_level=level,
        verified=bool(raw.get("verified")),
        created_at=str(raw.get("created_at") or now()),
    )
    return result


def reference(entry, style="apa7"):
    from src.paper_writer.literature_manager import LiteratureEntry

    entry = literature_entries({"literature": [entry]})[0]
    keys = ["title", "year", "journal", "volume", "issue", "pages", "doi"]
    obj = LiteratureEntry(
        key=entry.get("key") or entry["id"],
        authors=entry.get("authors", []),
        is_chinese=bool(re.search(r"[\u4e00-\u9fff]", entry.get("title", ""))),
        **{k: entry.get(k, "") for k in keys},
    )
    return obj.format_reference(style)


def parse_references(text, fmt):
    if len(text.encode("utf-8")) > 2_000_000:
        raise ValueError("文献导入上限为 2 MB。")
    if fmt == "json":
        data = json.loads(text)
        if not isinstance(data, list) or not all(isinstance(e, dict) for e in data):
            raise ValueError("JSON 文献应为条目数组。")
        return [clean_entry(e) for e in data]
    if fmt in {"bib", "bibtex"}:
        from src.desk.publication_refs import parse_bibtex

        return [clean_entry(e) for e in parse_bibtex(text)]
    if fmt != "ris":
        raise ValueError("支持 RIS、BibTeX 和 JSON 文献导入。")
    entries, current, last = [], {}, None
    for line in text.replace("\r", "").splitlines():
        match = re.match(r"^([A-Z0-9]{2})\s+-\s?(.*)$", line)
        if not match:
            if line.strip() and last:
                current[last][-1] += " " + line.strip()
            continue
        tag, value = match.groups()
        if tag == "ER":
            if current:

                def one(*keys, data=current):
                    return next((data[k][0] for k in keys if data.get(k)), "")

                entries.append(
                    clean_entry(
                        {
                            "title": one("TI", "T1"),
                            "authors": current.get("AU", current.get("A1", [])),
                            "year": one("PY", "Y1")[:4],
                            "journal": one("JO", "JF", "T2"),
                            "volume": one("VL"),
                            "issue": one("IS"),
                            "pages": "–".join(x for x in [one("SP"), one("EP")] if x),
                            "doi": one("DO"),
                            "url": one("UR"),
                            "abstract": one("AB", "N2"),
                            "note": "\n".join(current.get("N1", [])),
                        }
                    )
                )
            current, last = {}, None
        else:
            current.setdefault(tag, []).append(value.strip())
            last = tag
    if current:
        raise ValueError("RIS 末条缺少 ER 结束标记，请核对文件。")
    if not entries:
        raise ValueError("没有读取到 RIS 文献，请检查导出格式。")
    return entries


def export_literature(project, fmt):
    entries = literature_entries(project)
    fields = (
        "id",
        "key",
        "title",
        "authors",
        "year",
        "journal",
        "volume",
        "issue",
        "pages",
        "doi",
        "url",
        "abstract",
        "evidence",
        "locator",
        "note",
        "source_level",
        "verified",
    )
    records = [{k: e.get(k, "") for k in fields} for e in entries]
    content = json.dumps(records, ensure_ascii=False, indent=2, allow_nan=False)
    if not export_pre_check(content, "文献与阅读证据")["safe"]:
        raise ValueError("文献或阅读证据含可能识别个人的信息或凭据，请核对后再导出。")
    if fmt == "json":
        return (
            content.encode("utf-8"),
            "application/json; charset=utf-8",
            "literature-evidence.json",
        )
    if fmt == "ris":
        lines = []
        for entry in records:
            lines.append("TY  - JOUR")
            for tag, field in [
                ("TI", "title"),
                ("PY", "year"),
                ("JO", "journal"),
                ("VL", "volume"),
                ("IS", "issue"),
                ("SP", "pages"),
                ("DO", "doi"),
                ("UR", "url"),
                ("AB", "abstract"),
            ]:
                if entry.get(field):
                    lines.append(
                        f"{tag}  - "
                        + str(entry[field]).replace("\n", " ").replace("\r", " ")
                    )
            lines.extend(
                "AU  - " + author.replace("\n", " ").replace("\r", " ")
                for author in entry["authors"]
            )
            notes = [
                f"{label}={entry[field]}"
                for label, field in [
                    ("阅读范围", "source_level"),
                    ("原文证据", "evidence"),
                    ("证据位置", "locator"),
                    ("研究笔记", "note"),
                ]
                if entry.get(field)
            ]
            lines.extend(
                "N1  - " + text.replace("\n", " ").replace("\r", " ") for text in notes
            )
            lines.extend(["ER  -", ""])
        return (
            "\n".join(lines).encode("utf-8"),
            "application/x-research-info-systems; charset=utf-8",
            "literature.ris",
        )
    raise ValueError("文献可导出为 JSON 证据库或 RIS 题录。")


def correlation_result_text(result, plan):
    """Report a two-variable correlation from its audit row, retaining p-value labels."""
    if len(plan.get("variables", [])) != 2:
        return ""
    table = next(
        (t for t in result.get("tables", []) if t.get("title") == "逐对相关结果"), None
    )
    if not table or len(table.get("rows", [])) != 1:
        return ""
    from src.desk.publication_figures import _finite, correlation_interval

    columns, row = table.get("columns", []), table["rows"][0]

    def value(name):
        return (
            row[columns.index(name)]
            if name in columns and columns.index(name) < len(row)
            else None
        )

    r, n = _finite(value("相关系数")), _finite(value("使用 N"))
    left, right = value("变量 1"), value("变量 2")
    if r is None or left is None or right is None:
        return ""
    method = str(plan.get("method", ""))
    symbol = (
        "Spearman r_s"
        if "spearman" in method
        else "偏相关 r"
        if "partial" in method
        else "r"
    )
    condition = ""
    if "partial" in method:
        controls = value("控制变量") or "、".join((plan.get("options") or {}).get("covariates") or [])
        if controls:
            condition = f"控制{controls}后，"

    def coefficient(number):
        value = f"{number:.6g}"
        # Rounded endpoints must not turn a near-perfect relationship into ±1.
        return str(number) if abs(float(value)) == 1 and abs(number) < 1 else value

    pieces = [f"{condition}{left}与{right}的{symbol} = {coefficient(r)}"]
    if "partial" in method and value("df") is not None:
        pieces.append(f"df = {value('df')}")
    for label in ["原始 p（未校正）", "Holm 校正 p"]:
        p = value(label)
        if p is not None and str(p).strip() not in {"", "—"}:
            text = str(p).strip()
            pieces.append(
                f"{label} {text}"
                if text.startswith(("<", ">", "≤", "≥"))
                else f"{label} = {text}"
            )
    if not any(" p" in piece for piece in pieces):
        pieces.append("p 值未提供，请查看结果表")
    lo_i, hi_i, label = correlation_interval(table)
    lo = _finite(row[lo_i]) if lo_i is not None and lo_i < len(row) else None
    hi = _finite(row[hi_i]) if hi_i is not None and hi_i < len(row) else None
    if lo is not None and hi is not None and -1 <= lo <= r <= hi <= 1:
        pieces.append(f"{label} CI [{coefficient(lo)}, {coefficient(hi)}]")
    else:
        pieces.append("有效置信区间未提供")
    if n is not None:
        pieces.append(f"该配对有效 N = {n:g}")
    return "，".join(pieces) + "。"


def _experiment_method_note(project, run):
    study = next(
        (s for s in project.get("studies", []) if s["id"] == run.get("study_id")),
        None,
    )
    if not study:
        return ""
    ds = next(
        (d for d in study.get("datasets", []) if d["id"] == run.get("dataset_id")),
        None,
    )
    if not ds:
        return ""
    provenance = run.get("provenance") or run_lineage(project, run)
    chain = provenance.get("chain") or []
    if not chain or chain[0].get("external_import"):
        return ""
    design_id = (
        ds.get("collection_design_id")
        or ds.get("source_design_id")
        or next((c.get("design_id") for c in chain if c.get("design_id")), None)
    )
    if not design_id:
        return ""
    design = next(
        (
            d
            for d in study.get("designs", [])
            if d["id"] == design_id and d.get("engine") == "jspsych_v8"
        ),
        None,
    )
    if not design:
        return ""
    from src.desk.experiment.methods_draft import build_experiment_method_text

    return build_experiment_method_text(design, chain, run)


def _draft_summary(plan, result):
    """Refresh generated wording on read without rewriting saved analyses or manuscripts."""
    summary = result.get("summary", "请根据结果表撰写并核对统计说明。")
    if plan.get("method") == "paired_ttest":
        variables = plan.get("variables", [])
        contrast = " − ".join(variables) if len(variables) == 2 else "两项配对测量"
        return summary.replace("配对样本t检验结果显示，前后测之间存在", f"配对样本t检验结果显示，{contrast}存在").replace(
            "difference between pre- and post-test,", f"difference for {contrast},"
        )
    if plan.get("method") == "two_way_rm_anova":
        from .classical_methods import two_way_rm_summary

        for table in result.get("tables", []):
            if table.get("title") == "双因素重复测量方差分析表":
                try:
                    return two_way_rm_summary(result["n"], table)
                except (KeyError, ValueError, TypeError):
                    break
        return "该记录缺少可核对的自由度或校正结果，请重新运行双因素重复测量方差分析。"
    return summary


def _statistical_method_note(plan, result):
    method = plan.get("method")
    if method == "one_sample_ttest":
        null = (plan.get("options") or {}).get("test_value", 0)
        return f"采用双侧检验，检验值为 {null}。"
    if method == "paired_ttest" and len(plan.get("variables", [])) == 2:
        left, right = plan["variables"]
        return f"以 {left} − {right} 计算配对差值，采用双侧检验。"
    if method != "two_way_rm_anova":
        return ""

    settings = result.get("settings") or plan.get("options") or {}
    a, b = settings.get("factor_a_name", "因素A"), settings.get("factor_b_name", "因素B")
    la, lb = settings.get("factor_a_levels"), settings.get("factor_b_levels")
    notes = []
    if la and lb:
        notes.append(f"两个因素均为被试内因素，{a}（{'、'.join(map(str, la))}）× "
                     f"{b}（{'、'.join(map(str, lb))}），仅纳入各条件均有有效测量的被试。")
        if max(len(la), len(lb)) > 2:
            notes.append("分子自由度大于 1 的效应按 Greenhouse–Geisser（GG）校正自由度和 p 值。")
    removed = (result.get("preprocessing") or {}).get("excluded")
    if removed:
        notes.append(f"排除不完整观测 {removed} 人。")
    for table in result.get("tables", []):
        if table.get("title", "").startswith("交互作用简单效应配对比较"):
            notes.append(f"交互作用达到显著水平（α = .05），在{b}各水平内对{a}进行双侧配对比较，"
                         f"对全部 {len(table['rows'])} 对统一采用 Bonferroni 校正。")
            if any("同时CI" in col for col in table["columns"]):
                notes.append(f"给出均值差的 {100 * settings['confidence']:.10g}% 同时置信区间。")
    return "".join(notes)


def draft_sections(project):
    status = paper_status(project)
    if status["analysis_issues"] or not status["refs"]:
        raise ValueError("请至少选择一项成功且有效的分析。")
    methods, results, by_study = [], [], {}
    described_designs: set[tuple[str, str, str]] = set()
    for run in status["refs"]:
        plan, result = run.get("plan", {}), run.get("result", {})
        variables = "、".join(plan.get("variables", []))
        role = ROLE_LABELS[run.get("citation_role", "supplementary")]
        method_text = f"{run['study_name']}：对{variables}采用{result.get('title', plan.get('method', '统计分析'))}，实际使用 {sample_description(result)}。数据版本 {run.get('version_id', '')}。研究设计、招募、伦理说明及缺失处理理由需由研究者补充。"
        method_text += _statistical_method_note(plan, result)
        exp_key = (run.get("study_id", ""), run.get("dataset_id", ""), run.get("version_id", ""))
        if exp_key not in described_designs:
            exp_note = _experiment_method_note(project, run)
            if exp_note:
                described_designs.add(exp_key)
                method_text = exp_note + "\n" + method_text
        if run["provenance"]["synthetic"]:
            role = SYNTHETIC_LABEL + role
        methods.append(role + " · " + method_text)
        detailed = correlation_result_text(result, plan)
        summary = _draft_summary(plan, result)
        result_text = (
            f"{run['study_name']} · {role} · {result.get('title', '分析结果')}\n{summary}"
            + (f"\n{detailed}" if detailed and detailed != summary else "")
            + f"\n分析记录 {run['id']}。"
        )
        results.append(result_text)
        bucket = by_study.setdefault(run["study_id"], {"methods": [], "results": []})
        bucket["methods"].append(role + " · " + method_text)
        bucket["results"].append(result_text)
    output = {"methods": "\n\n".join(methods), "results": "\n\n".join(results)}
    for sid, parts in by_study.items():
        output.update(
            {chapter_key(sid, key): "\n\n".join(value) for key, value in parts.items()}
        )
    return output


def draft_targets(project, generated):
    """New multi-study drafts get independent chapters without replacing legacy text."""
    if len(project.get("studies", [])) > 1:
        return {
            key: value for key, value in generated.items() if key.startswith("study:")
        }
    return {
        key: value for key, value in generated.items() if not key.startswith("study:")
    }


def _scan_record(record):
    """Represent small computed fractions in scientific notation for the text scan.

    A JSON float such as 0.016291070948440043 contains 18 fractional digits.
    Keep 17 significant digits and the original numeric value in every actual export.
    Never transform text, identifiers, integer values, or user-supplied plan options.
    """

    def scalar(value):
        if type(value) is float and 0 < abs(value) < 1:
            return format(value, ".16e")
        return value

    def mixed_effect_view(value):
        if not isinstance(value, dict):
            return scalar(value)
        fractions = {"p", "p_raw", "p_gg", "partial_eta_squared", "eps_gg"}
        normalized = {
            key: scalar(item) if key in fractions else item for key, item in value.items()
        }
        if isinstance(value.get("eta_interval"), (list, tuple)):
            normalized["eta_interval"] = [scalar(item) for item in value["eta_interval"]]
        return normalized

    result = record["result"].copy()
    if isinstance(result.get("statistics"), dict):
        is_mixed = (record.get("plan") or {}).get("method") == "mixed_anova"
        scan_value = mixed_effect_view if is_mixed else scalar
        result["statistics"] = {k: scan_value(v) for k, v in result["statistics"].items()}
    if isinstance(result.get("tables"), list):
        result["tables"] = [
            {**t, "rows": [[scalar(v) for v in row] for row in t["rows"]]}
            if isinstance(t, dict) and isinstance(t.get("rows"), list) else t
            for t in result["tables"]
        ]
    return {**record, "result": result}


def export_parts(project):
    status = paper_status(project)
    if status["synthetic_blocked"]:
        raise ValueError("引用或手稿含合成演练数据，请移除演练结果并用真实数据重新核对后导出。")
    if not status["drafted"]:
        raise ValueError("请先撰写或生成论文草稿。")
    if status["ambiguous_citations"]:
        raise ValueError("正文含文献引用标记冲突，请核对文献库和正文。")
    if status["issues"]:
        raise ValueError("论文引用含失效结果，重算并核对后再导出。")
    if status["missing_citations"]:
        raise ValueError("正文含未找到的文献标记，请核对文献库。")
    if status["review_required"]:
        raise ValueError("分析引用或文献已变更，请核对手稿后确认。")
    paper = project.get("paper", {})
    entries = literature_entries(project)
    style = paper.get("reference_style", "apa7")
    years = apa_year_labels(entries) if style == "apa7" else {}
    refs = [reference({**entry, "year": years.get(i, entry["year"])}, style)
            for i, entry in enumerate(entries, 1)]
    title = paper.get("title") or project["name"]
    if project.get("synthetic"):
        title = SYNTHETIC_LABEL + title
    index = citation_index(entries)

    def cite(match):
        (i, entry), = index[match.group(1)]
        if style == "gbt7714":
            return f"[{i}]"
        authors = entry.get("authors", [])

        def short(name):
            if re.search(r"[\u4e00-\u9fff]", name):
                return name
            return name.split(",", 1)[0] if "," in name else name.split()[-1]

        names = [short(a.strip()) for a in authors if a.strip()]
        author = names[0] if names else "作者待核对"
        chinese = bool(re.search(r"[\u4e00-\u9fff]", author))
        if len(names) == 2:
            author += ("与" if chinese else " & ") + names[1]
        elif len(names) > 2:
            author += " 等" if chinese else " et al."
        year = years.get(i, entry["year"]) or "年份待核对"
        return f"（{author}，{year}）"

    sections = {
        k: CITATION_MARKER.sub(cite, str(v))
        for k, v in paper.get("sections", {}).items()
    }
    runs = []
    for r in status["refs"]:
        record = {
            k: r.get(k)
            for k in [
                "id",
                "study_id",
                "study_name",
                "dataset_id",
                "version_id",
                "created_at",
                "plan",
            ]
        }
        record["citation_role"] = r.get("citation_role", "supplementary")
        record["provenance"] = run_lineage(project, r)
        record["result"] = {
            k: r["result"][k]
            for k in [
                "title",
                "n",
                "n_range",
                "unit",
                "tables",
                "summary",
                "warnings",
                "method",
                "canonical_method_id",
                "category_modes",
                "group_order_hint",
                "settings",
                "statistics",
                "preprocessing",
                "snapshot_id",
                "versions",
                "precision",
                "schema",
            ]
            if k in r["result"]
        }
        # Keep a newly drafted result and its exported aggregate in agreement.
        # No change to stored runs or the author's saved sections.
        if (record.get("plan") or {}).get("method") in {"two_way_rm_anova", "paired_ttest"}:
            record["result"]["summary"] = _draft_summary(record["plan"], record["result"])
        runs.append(record)
    evidence = [
        {
            k: e.get(k, "")
            for k in (
                "id",
                "key",
                "title",
                "authors",
                "year",
                "journal",
                "volume",
                "issue",
                "pages",
                "doi",
                "url",
                "abstract",
                "evidence",
                "locator",
                "note",
                "source_level",
                "verified",
            )
        }
        for e in entries
    ]
    scan = export_pre_check(
        json.dumps(
            {
                "title": title,
                "sections": sections,
                "references": refs,
                "analyses": [_scan_record(record) for record in runs],
                "literature_evidence": evidence,
            },
            ensure_ascii=False,
            default=str,
        ),
        source="研究交付",
    )
    if not scan.get("safe", False):
        kinds = sorted({f.pattern_type for f in scan.get("findings", [])})
        raise ValueError(
            "导出内容含可能识别个人的信息或凭据（"
            + "、".join(kinds)
            + "），请修改后再试。"
        )
    return {
        "title": title,
        "sections": sections,
        "references": refs,
        "runs": runs,
        "generated_at": now(),
        "project_id": project["id"],
        "studies": [
            {"id": s["id"], "name": s["name"]} for s in project.get("studies", [])
        ],
        "literature_evidence": evidence,
    }


def as_markdown(parts):
    lines = [
        "# " + parts["title"],
        "",
        "本地研究草稿 · 数值、解释和引用须由研究者核对。",
        "",
    ]
    for key, value in ordered_sections(parts["sections"], parts.get("studies", [])):
        if str(value).strip():
            lines += [
                "## " + section_label(key, parts.get("studies", [])),
                "",
                str(value),
                "",
            ]
    for run in parts["runs"]:
        lines += [
            f"## {run['study_name']} · {ROLE_LABELS.get(run.get('citation_role'), '补充分析')} · {run['result'].get('title', '统计结果')}",
            f"分析 {run['id']} · 数据版本 {run.get('version_id', '')}",
            f"实际使用 {sample_description(run['result'])}。",
            "",
        ]
        for table in run["result"].get("tables", []):
            cols = table.get("columns", [])
            lines += ["### " + table.get("title", "结果表"), ""]

            def cell(v):
                return (
                    ("—" if v is None else str(v))
                    .replace("|", "\\|")
                    .replace("\n", " ")
                )

            lines += [
                "| " + " | ".join(map(cell, cols)) + " |",
                "| " + " | ".join("---" for _ in cols) + " |",
            ]
            lines += [
                "| " + " | ".join(map(cell, row)) + " |"
                for row in table.get("rows", [])
            ]
            lines += [""]
        if run.get("provenance"):
            lines += ["### 分析版本与处理记录", "", lineage_text(run["provenance"]), ""]
    for figure in parts.get("figures", []):
        if figure.get("data"):
            lines += [
                "### " + figure["title"],
                "",
                f"![{figure['title']}]({figure['filename']})",
                "",
                figure["source"],
                figure["note"],
                "",
            ]
            if figure.get("pairs"):
                lines += ["变量对应 · " + "；".join(figure["pairs"]), ""]
        elif figure.get("note"):
            lines += [figure["note"], ""]
    if parts["references"]:
        lines += ["## 参考文献", ""] + [
            f"{i + 1}. {r}" for i, r in enumerate(parts["references"])
        ]
    return "\n".join(lines)


def as_docx(parts):
    from docx import Document
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Inches, Mm, Pt, RGBColor

    doc = Document()
    page = doc.sections[0]
    page.page_width, page.page_height = Mm(210), Mm(297)
    page.left_margin = page.right_margin = Mm(21)
    page.top_margin = page.bottom_margin = Mm(22)
    for name in ("Title", "Heading 1", "Caption"):
        s = doc.styles[name]
        s.font.color.rgb = RGBColor(28, 79, 69)
        s.paragraph_format.keep_with_next = True
        s.paragraph_format.space_before = Pt(10)
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(11)
    style.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    doc.add_heading(parts["title"], 0)
    doc.add_paragraph("研究草稿 · 请核对数值、解释及文献来源。")
    for key, value in ordered_sections(parts["sections"], parts.get("studies", [])):
        if str(value).strip():
            doc.add_heading(section_label(key, parts.get("studies", [])), 1)
            for line in str(value).splitlines():
                doc.add_paragraph(line)
    for run in parts["runs"]:
        doc.add_heading(
            f"{run['study_name']} · {ROLE_LABELS.get(run.get('citation_role'), '补充分析')} · {run['result'].get('title', '统计结果')}",
            1,
        )
        doc.add_paragraph(
            f"分析记录 {run['id']} · 数据版本 {run.get('version_id', '')}",
            style="Caption",
        )
        doc.add_paragraph(f"实际使用 {sample_description(run['result'])}。")
        for data in run["result"].get("tables", []):
            cols = data.get("columns", [])
            if not cols:
                continue
            # Split wide matrices into readable groups, repeating the row labels.
            for first in range(1, max(2, len(cols)), 8):
                indexes = [0, *range(first, min(first + 8, len(cols)))]
                suffix = (
                    f"（第 {first + 1}–{indexes[-1] + 1} 列）" if len(cols) > 9 else ""
                )
                doc.add_paragraph(data.get("title", "结果表") + suffix, style="Caption")
                table = doc.add_table(rows=0, cols=len(indexes))
                table.style = "Light Shading Accent 1"
                for i, values in enumerate([cols, *data.get("rows", [])]):
                    row = table.add_row()
                    props = row._tr.get_or_add_trPr()
                    props.append(OxmlElement("w:cantSplit"))
                    if i == 0:
                        props.append(OxmlElement("w:tblHeader"))
                    for c, column in zip(row.cells, indexes):
                        paragraph = c.paragraphs[0]
                        paragraph.paragraph_format.space_after = Pt(2)
                        paragraph.paragraph_format.space_before = Pt(2)
                        paragraph.paragraph_format.keep_with_next = i == 0
                        value = values[column] if column < len(values) else None
                        text = paragraph.add_run("—" if value is None else str(value))
                        text.font.size = Pt(9 if len(indexes) >= 7 else 10)
                        text.font.color.rgb = (
                            RGBColor(28, 79, 69) if i == 0 else RGBColor(34, 46, 51)
                        )
        if run.get("provenance"):
            doc.add_heading("分析版本与处理记录", 2)
            for line in lineage_text(run["provenance"]).splitlines():
                doc.add_paragraph(line)
    for figure in parts.get("figures", []):
        if figure.get("data"):
            doc.add_paragraph(figure["title"], style="Caption")
            doc.add_picture(io.BytesIO(figure["data"]), width=Inches(6.0))
            doc.paragraphs[-1].paragraph_format.keep_with_next = True
            doc.add_paragraph(figure["source"], style="Caption")
            if figure.get("note"):
                doc.add_paragraph(figure["note"])
            if figure.get("pairs"):
                doc.add_paragraph("变量对应 · " + "；".join(figure["pairs"]))
        elif figure.get("note"):
            doc.add_paragraph(figure["note"])
    if parts["references"]:
        doc.add_heading("参考文献", 1)
        for value in parts["references"]:
            doc.add_paragraph(value)
    out = io.BytesIO()
    doc.save(out)
    return out.getvalue()


def export_file(project, fmt):
    parts = export_parts(project)
    if fmt in {"docx", "zip", "html"}:
        from src.desk.publication_figures import figures

        parts["figures"] = figures(parts)
    if fmt == "markdown":
        return (
            as_markdown(parts).encode("utf-8"),
            "text/markdown; charset=utf-8",
            "manuscript.md",
        )
    if fmt == "html":
        body = "<pre>" + html.escape(as_markdown({**parts, "figures": []})) + "</pre>"
        for figure in parts.get("figures", []):
            if figure.get("data"):
                encoded = base64.b64encode(figure["data"]).decode("ascii")
                body += (
                    "<figure><figcaption>"
                    + html.escape(figure["title"])
                    + "</figcaption><img src='data:image/png;base64,"
                    + encoded
                    + "' alt='"
                    + html.escape(figure["title"], quote=True)
                    + "'><p>"
                    + html.escape(figure["source"] + " " + figure["note"])
                    + "</p></figure>"
                )
                if figure.get("pairs"):
                    body += (
                        "<p>变量对应 · "
                        + html.escape("；".join(figure["pairs"]))
                        + "</p>"
                    )
            elif figure.get("note"):
                body += "<p>" + html.escape(figure["note"]) + "</p>"
        return (
            (
                "<!doctype html><html lang='zh-CN'><meta charset='utf-8'><title>研究交付</title><style>body{max-width:1000px;margin:40px auto;padding:20px;font:16px/1.8 sans-serif}pre{white-space:pre-wrap;overflow-wrap:anywhere}img{max-width:100%;height:auto}figure{margin:28px 0}figcaption{font-weight:600}</style>"
                + body
                + "</html>"
            ).encode(),
            "text/html; charset=utf-8",
            "manuscript.html",
        )
    if fmt == "docx":
        return (
            as_docx(parts),
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "manuscript.docx",
        )
    if fmt != "zip":
        raise ValueError("不支持此导出格式。")
    from src.desk.table_download import _csv_cell

    markdown = as_markdown(parts)
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("manuscript.md", markdown)
        z.writestr("manuscript.docx", as_docx(parts))
        z.writestr(
            "analysis-records.json",
            json.dumps(parts["runs"], ensure_ascii=False, indent=2, allow_nan=False),
        )
        z.writestr("references.txt", "\n\n".join(parts["references"]))
        z.writestr(
            "literature-evidence.json",
            json.dumps(
                parts.get("literature_evidence", []),
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            ),
        )
        z.writestr(
            "processing-records.json",
            json.dumps(
                [r.get("provenance", {}) for r in parts["runs"]],
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            ),
        )
        z.writestr(
            "processing-records.txt",
            "\n\n".join(
                lineage_text(r["provenance"])
                for r in parts["runs"]
                if r.get("provenance")
            ),
        )
        for figure in parts.get("figures", []):
            if figure.get("data"):
                z.writestr(figure["filename"], figure["data"])
        manifest = {
            "project_id": parts["project_id"],
            "generated_at": parts["generated_at"],
            "raw_data_included": False,
            "runs": [
                {
                    k: r.get(k)
                    for k in [
                        "id",
                        "study_id",
                        "dataset_id",
                        "version_id",
                        "citation_role",
                    ]
                }
                for r in parts["runs"]
            ],
            "figures": [
                {k: f.get(k) for k in ["filename", "title", "source", "note"]}
                for f in parts.get("figures", [])
                if f.get("data")
            ],
            "code": [],
            "replay": {
                "implementation": "workbench_at_export",
                "verified_against_saved_results": False,
                "input_version_field": "runs[].version_id",
            },
        }
        for i, run in enumerate(parts["runs"], 1):
            for j, table in enumerate(run["result"].get("tables", []), 1):
                data = io.StringIO()
                writer = csv.writer(data)
                writer.writerow([_csv_cell(c) for c in table.get("columns", [])])
                writer.writerows(
                    [[_csv_cell(v) for v in row] for row in table.get("rows", [])]
                )
                z.writestr(
                    f"tables/analysis-{i}-table-{j}.csv", "\ufeff" + data.getvalue()
                )
            for lang in ["python", "r"]:
                try:
                    from src.desk.engine import generate_run_code

                    script = generate_run_code(run, lang)
                    if not isinstance(script, str) or not script.strip():
                        raise ValueError("No usable script was generated")
                    z.writestr(
                        f"code/analysis-{i}." + ("py" if lang == "python" else "R"),
                        script,
                    )
                    manifest["code"].append(
                        {"run_id": run["id"], "language": lang, "status": "generated"}
                    )
                except Exception as exc:  # noqa: BLE001
                    # Per-language failures are explicit in both manifest and notice.
                    z.writestr(
                        f"code/analysis-{i}-{lang}-LIMITATIONS.txt",
                        f"此方法暂未提供可用的{lang}复现代码。请参照 analysis-records.json 参数。{type(exc).__name__}",
                    )
                    manifest["code"].append(
                        {
                            "run_id": run["id"],
                            "language": lang,
                            "status": "unavailable",
                            "reason_type": type(exc).__name__,
                        }
                    )
        z.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
        replay_note = ""
        if any(
            run["plan"].get("method") in {"pearson", "spearman"}
            and (run["plan"].get("options") or {}).get("missing_strategy", "listwise") == "listwise"
            for run in parts["runs"]
        ):
            replay_note = (
                "旧版的 Pearson 或 Spearman 完整观测若含有缺失的逻辑型测量，可能仍逐对计算。"
                "即使旧配对人数相同，当前按共同完整行复算时，人数和系数也可能不同。\n"
            )
        z.writestr(
            "README.txt",
            "研究交付包\n不含原始答卷、逐人诊断或密钥。analysis-records.json 和汇总表保留已采用的结果。\n"
            "复现脚本由导出时的工作台生成，未验证与已保存结果相等。使用同一数据版本，复算也可能与已保存结果不同。\n"
            "请按 manifest.json 中对应分析的 version_id 提供数据，并核对记录的运行依赖及复算结果。\n"
            + replay_note
            + "此包用于研究复核。完整项目恢复请使用项目备份功能。",
        )
    return out.getvalue(), "application/zip", "research-deliverable.zip"

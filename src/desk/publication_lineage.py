"""Research chapters and aggregate processing provenance for manuscripts."""

from __future__ import annotations

import copy
import math

ROLE_LABELS = {"primary": "主要分析", "supplementary": "补充分析"}


def chapter_key(study_id, part):
    return f"study:{study_id}:{part}"


def section_label(key, studies):
    if key.startswith("study:"):
        bits = key.split(":", 2)
        study = next((s for s in studies if s["id"] == bits[1]), None)
        label = {
            "methods": "研究方法",
            "results": "研究结果",
            "discussion": "研究讨论",
        }.get(bits[-1], bits[-1])
        return f"{study['name'] if study else '原研究'} · {label}"
    return {
        "introduction": "引言与研究问题",
        "methods": "研究方法",
        "results": "研究结果",
        "discussion": "总讨论",
        "limitations": "局限与后续研究",
    }.get(key, key)


def ordered_sections(sections, studies):
    keys = ["introduction", "methods", "results"]
    for study in studies:
        keys.extend(
            chapter_key(study["id"], part)
            for part in ("methods", "results", "discussion")
        )
    keys.extend(["discussion", "limitations"])
    keys.extend(key for key in sections if key not in keys)
    return [(key, sections[key]) for key in keys if str(sections.get(key, "")).strip()]


def reference_roles(project):
    """Old references remain supplementary until the researcher assigns a role."""
    paper = project.get("paper", {})
    roles = paper.get("ref_roles", {})
    roles = roles if isinstance(roles, dict) else {}
    return {
        rid: roles.get(rid, "supplementary")
        if roles.get(rid) in ROLE_LABELS
        else "supplementary"
        for rid in paper.get("refs", [])
    }


def _number(value):
    return value if type(value) in (int, float) and math.isfinite(value) else None


def _safe_step(raw):
    step = {k: str(raw[k]) for k in ("step", "unit") if raw.get(k) is not None}
    for key in (
        "original_n",
        "retained_n",
        "output_n",
        "excluded",
        "affected",
        "remaining",
    ):
        if _number(raw.get(key)) is not None:
            step[key] = raw[key]
    return step


def _rules_summary(rules):
    """Only structural processing settings, never row indices or raw cell values."""
    output = {}
    if not isinstance(rules, dict):
        return output
    for key in ("reverse", "scales", "compute"):
        if isinstance(rules.get(key), list):
            permitted = {
                "column",
                "columns",
                "name",
                "items",
                "min",
                "max",
                "operation",
                "method",
                "min_answered",
                "op",
                "score_min",
                "score_max",
                "min_proportion",
            }
            output[key] = [
                {k: copy.deepcopy(v) for k, v in rule.items() if k in permitted}
                for rule in rules[key]
                if isinstance(rule, dict)
            ]
            if key == "scales":
                scales = (rule for rule in rules[key] if isinstance(rule, dict))
                for public, rule in zip(output[key], scales, strict=True):
                    reverse, items = rule.get("reverse"), rule.get("items")
                    if (
                        isinstance(reverse, list)
                        and isinstance(items, list)
                        and all(isinstance(name, str) and name in items for name in reverse)
                    ):
                        public["reverse"] = list(reverse)
    for key in ("questionnaire", "trials", "trial_metrics", "pivot"):
        if isinstance(rules.get(key), dict):
            permitted = {
                "items",
                "duration",
                "duration_unit",
                "min_seconds",
                "max_longstring",
                "completed_only",
                "repeat_policy",
                "completed_column",
                "completed_value",
                "subject",
                "condition",
                "rt",
                "unit",
                "min_rt",
                "max_rt",
                "correct",
                "correct_value",
                "practice",
                "timed_out",
                "status",
                "phase",
                "phase_value",
                "aggregate",
                "trim",
                "threshold",
                "outlier_method",
                "outlier_threshold",
                "exclude_practice",
                "require_correct_for_rt",
                "metrics",
                "differences",
                "value",
                "values",
                "columns",
                "index",
                "aggfunc",
            }
            output[key] = {
                k: copy.deepcopy(v) for k, v in rules[key].items() if k in permitted
            }
            if key == "questionnaire":
                maximum, items = rules[key].get("max_missing"), rules[key].get("items")
                if type(maximum) is int and isinstance(items, list) and 0 <= maximum <= len(items):
                    output[key]["max_missing"] = maximum
    if isinstance(rules.get("rename"), dict):
        output["rename"] = {str(k): str(v) for k, v in rules["rename"].items()}
    if isinstance(rules.get("missing_values"), dict):
        output["missing_code_columns"] = list(map(str, rules["missing_values"]))
    if isinstance(rules.get("filters"), list):
        # A filter may contain an identity value. Preserve operator and variable
        # in the shareable record, while the full rule stays in project backup.
        output["filters"] = [
            {k: str(f[k]) for k in ("column", "op") if k in f}
            for f in rules["filters"]
            if isinstance(f, dict)
        ]
    return output


def run_lineage(project, run):
    study = next(
        (s for s in project.get("studies", []) if s["id"] == run.get("study_id")), {}
    )
    ds = next(
        (d for d in study.get("datasets", []) if d["id"] == run.get("dataset_id")), {}
    )
    versions = {v["id"]: v for v in ds.get("versions", [])}
    chain, cursor, seen, incomplete = [], run.get("version_id"), set(), False
    while cursor:
        if cursor in seen or cursor not in versions:
            incomplete = True
            break
        seen.add(cursor)
        version = versions[cursor]
        summary = (
            version.get("summary") if isinstance(version.get("summary"), dict) else {}
        )
        # Older uploads carried a parent pointer and inherited design fields.
        # Preserve the archived version, but stop the evidence chain at the upload.
        imported = summary.get("kind") == "import"
        item = {
            "version_id": version["id"],
            "parent_version_id": None if imported else version.get("parent_id"),
            "created_at": version.get("created_at"),
            "rows": version.get("rows"),
            "columns": list(version.get("columns", [])),
            "rules": _rules_summary(version.get("rules") or {}),
            "steps": [
                _safe_step(s) for s in summary.get("steps", []) if isinstance(s, dict)
            ],
        }
        meta = version.get("meta") or {}
        if summary.get("synthetic") or meta.get("synthetic"):
            item["synthetic"] = True
        if meta.get("source_type") == "dataset_merge":
            item["parents"] = [
                {k: source.get(k) for k in ("dataset_id", "version_id", "synthetic")}
                for source in meta.get("parents", [])
            ]
        item["counts"] = {
            k: summary[k]
            for k in (
                "original_n",
                "retained_n",
                "output_n",
                "excluded_n",
                "missing_cells",
            )
            if _number(summary.get(k)) is not None
        }
        item["warnings"] = [str(w) for w in summary.get("warnings", [])]
        if summary.get("scoring_missing_as_empty") is True:
            item["scoring_missing_as_empty"] = True
        if summary.get("unit"):
            item["unit"] = str(summary["unit"])
        if isinstance(summary.get("trial_metrics_summary"), dict):
            item["trial_metrics_summary"] = copy.deepcopy(
                summary["trial_metrics_summary"]
            )
        if summary.get("design_id"):
            item["design_id"] = str(summary["design_id"])
        chain.append(item)
        if imported:
            item["external_import"] = True
            for step in chain:
                step.pop("design_id", None)
            break
        cursor = version.get("parent_id")
    chain.reverse()
    # A collection dataset's name often embeds its original task and "本地回收".
    # Keep the project label intact, but don't attribute it to a replacement file.
    dataset_name = ds.get("name", "原数据集")
    if chain and chain[0].get("external_import") and (
        ds.get("collection_design_id") or ds.get("source_design_id")
    ):
        dataset_name = "外部导入数据"
    result = run.get("result") or {}
    return {
        "project_id": project["id"],
        "study_id": run.get("study_id"),
        "study_name": study.get("name", "原研究"),
        "dataset_id": run.get("dataset_id"),
        "dataset_name": dataset_name,
        "version_id": run.get("version_id"),
        "run_id": run["id"],
        "created_at": run.get("created_at"),
        "synthetic": bool(run.get("synthetic") or ds.get("synthetic") or any(
            step.get("synthetic") for step in chain
        )),
        "chain_complete": not incomplete,
        "chain": chain,
        "analysis_preprocessing": {
            k: v
            for k, v in (result.get("preprocessing") or {}).items()
            if k in {"n_before", "n_after", "rows_removed", "description_zh"}
        },
        "software_versions": copy.deepcopy(result.get("versions", {})),
        "snapshot_id": result.get("snapshot_id"),
        "sharing_note": "仅包含版本、规则结构与汇总计数。筛选的具体取值、原始记录及文件路径留在本机项目备份。",
    }


def lineage_text(lineage):
    lines = [
        f"研究 {lineage['study_name']} · 数据集 {lineage['dataset_name']}",
        f"分析 {lineage['run_id']} · 输入版本 {lineage['version_id']}",
    ]
    if lineage.get("synthetic"):
        lines.append("含合成演练数据，不可用于真实研究结论。")
    for i, item in enumerate(lineage["chain"], 1):
        lines.append(f"版本 {i} · {item['version_id']} · {item.get('rows', '未知')} 行")
        for step in item.get("steps", []):
            numbers = [
                f"{label} {step[key]}"
                for key, label in [
                    ("excluded", "排除"),
                    ("affected", "影响"),
                    ("remaining", "剩余"),
                ]
                if key in step
            ]
            lines.append(
                "  "
                + step.get("step", "处理步骤")
                + (" · " + "，".join(numbers) if numbers else "")
            )
    if not lineage["chain_complete"]:
        lines.append("旧版本处理链不完整，以上仅列出已保存记录。")
    lines.append(lineage["sharing_note"])
    return "\n".join(lines)

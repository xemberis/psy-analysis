"""Import a legacy workspace into a separate project without running its code."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import uuid

from src.utils.workspace_frame import unpack_frame
from src.utils.workspace_transfer import MAX_UNPACKED, read_snapshot
from .store import stamp, uid


METHODS = {
    "pearson_corr": "pearson",
    "spearman_corr": "spearman",
    "independent_t": "ttest",
    "paired_t": "paired_ttest",
    "oneway_anova": "anova",
    "linear_regression": "regression",
}


def upgrade_plan(plan, fallback="descriptive"):
    """Translate old variable roles. Retain every source field for manual review."""
    from .engine import catalog, compatibility

    name = plan.get("test_type") or fallback
    if not isinstance(name, str):
        raise ValueError("旧分析的方法编号无效。")
    method = compatibility().get(name) or METHODS.get(name, name)
    spec = next((m for m in catalog() if m["id"] == method), {})

    def cols(key):
        raw = plan.get(key) or []
        return (
            [s for s in raw if isinstance(s, str) and s]
            if isinstance(raw, list)
            else []
        )

    def merge(*lists):
        return list(
            dict.fromkeys(s for part in lists for s in part if isinstance(s, str) and s)
        )

    dv, iv = cols("dependent_vars"), cols("independent_vars")
    groups = merge([plan.get("grouping_var")], iv)[: spec.get("group_count", 0)]
    opts = {}
    fields = {f["key"]: f for f in spec.get("fields", [])}
    for key, f in fields.items():
        source = {
            "confidence": "confidence_level",
            "seed": "bootstrap_seed",
            "weights": "kappa_weights",
            "missing": "missing_strategy",
        }.get(key, key)
        raw = plan.get(source)
        if raw is not None and (
            f["type"] != "select" or any(c["value"] == raw for c in f["choices"])
        ):
            opts[key] = raw
    # A legacy project may carry bounds for unrelated scales. Only the selected
    # measurements have a role in these analyses. The untouched plan is archived below.
    if method in {
        "anova",
        "welch_anova",
        "two_way_anova",
        "repeated_anova",
        "mann_whitney",
        "kruskal_wallis",
        "wilcoxon",
        "friedman",
        "mixed_anova",
    }:
        limits = opts.get("item_ranges")
        if isinstance(limits, dict):
            opts["item_ranges"] = {
                key: copy.deepcopy(limits[key]) for key in dv if key in limits
            }
    variables = dv or cols("scale_items")
    if method == "mixed_anova":
        variables = dv
        if len(dv) >= 2:
            groups = iv or merge([plan.get("grouping_var")])
            opts["data_layout"] = "wide"
            subject = plan.get("subject") or plan.get("subject_col")
            grouping = plan.get("grouping_var")
            if (
                not subject
                and isinstance(grouping, str)
                and grouping not in merge(dv, groups)
            ):
                subject = grouping
            if subject:
                opts["subject"] = subject
        else:
            # Old mixed AnalysisPlan stores between first, within second. Its
            # grouping_var is the participant ID, never a third factor.
            groups = [iv[1], iv[0]] if len(iv) == 2 else []
            opts["data_layout"] = "long"
            subject = (
                plan.get("grouping_var")
                or plan.get("subject")
                or plan.get("subject_col")
            )
            if subject:
                opts["subject"] = subject
    if method in {
        "regression",
        "logistic",
        "ordinal_logistic",
        "multinomial_logistic",
        "hierarchical_regression",
        "hlm",
        "chi_square",
        "fisher_exact",
        "pearson",
        "spearman",
        "paired_ttest",
    }:
        variables = merge(dv, iv)
    if method in {"mediation", "moderation", "serial_mediation", "moderated_mediation"}:
        variables = merge(iv, dv)
    if method == "partial_corr":
        variables = [v for v in merge(dv, iv) if v not in cols("covariates")]
    if method == "test_retest":
        variables = merge([plan.get("time1_col"), plan.get("time2_col")]) or variables
    if method == "cohens_kappa":
        variables = merge([plan.get("rater1_col"), plan.get("rater2_col")]) or variables
    if method in ("icc", "fleiss_kappa"):
        variables = cols("rater_cols") or variables
    if method == "criterion_validity":
        target = plan.get("criterion_col")
        variables = merge(
            [c for c in (cols("scale_items") or variables) if c != target], [target]
        )
    if method == "meta" and isinstance(meta := plan.get("meta_cols"), dict):
        variables = merge([meta.get("effect_col"), meta.get("se_col")]) or merge(dv, iv)
        for k, key in (("effect_type", "effect_type"), ("model", "meta_model")):
            if meta.get(k):
                opts[key] = meta[k]
    waves = plan.get("longitudinal_waves")
    panel = (
        waves[0]
        if isinstance(waves, list) and waves and isinstance(waves[0], dict)
        else {}
    )
    if method == "clpm":
        opts.update(
            x_waves=panel.get("x_waves") or iv,
            y_waves=panel.get("y_waves") or dv,
            random_intercept=name == "ri_clpm" or panel.get("random_intercept", False),
        )
        if all(isinstance(opts[k], list) for k in ("x_waves", "y_waves")):
            variables = merge(opts["x_waves"], opts["y_waves"])
    if method == "lgcm" and panel:
        variables = panel.get("waves") or variables
        opts["time_scores"] = panel.get("time_scores") or []
    if name == "discriminant_fl":
        opts["criterion"] = "fornell_larcker"
    if name == "discriminant_htmt":
        opts["criterion"] = "htmt"
    return dict(
        method=method,
        variables=variables,
        groups=groups,
        options=opts,
        legacy=copy.deepcopy(plan),
    )


def _literature(source):
    """Normalize known metadata only; unrecognized records stay in the archive."""
    from .publication import clean_entry

    lit = source.get("literature_review_state") or {}
    paper = source.get("paper_engine_state") or {}
    groups = [
        ("literature_items", lit.get("literature_items", [])),
        ("user_literature", paper.get("user_literature", [])),
    ]
    entries, rejected, known_ids, known_keys = [], [], set(), set()
    for origin, rows in groups:
        if rows is None:
            continue
        if not isinstance(rows, list):
            rejected.append(
                {
                    "source": origin,
                    "reason": "文献列表格式无法识别",
                    "raw": copy.deepcopy(rows),
                }
            )
            continue
        for index, raw in enumerate(rows):
            archived = {"source": origin, "index": index, "raw": copy.deepcopy(raw)}
            if (
                not isinstance(raw, dict)
                or not isinstance(raw.get("title"), str)
                or not raw["title"].strip()
            ):
                rejected.append(
                    {**archived, "reason": "缺少可识别的文献标题，原记录待人工核对"}
                )
                continue
            fingerprint = json.dumps(raw, sort_keys=True, ensure_ascii=False)
            label = raw.get("id")
            identifier = (
                label
                if isinstance(label, str)
                and re.fullmatch(r"[A-Za-z0-9_-]{1,96}", label)
                else uuid.uuid5(
                    uuid.NAMESPACE_URL, f"psy-legacy:{origin}:{index}:{fingerprint}"
                ).hex
            )
            key = raw.get("key") if isinstance(raw.get("key"), str) else ""
            if identifier in known_ids or (key and key in known_keys):
                rejected.append(
                    {**archived, "reason": "重复的文献编号，原记录保留在迁移档案"}
                )
                continue
            values = {
                k: raw[k]
                for k in (
                    "title",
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
                )
                if isinstance(raw.get(k), str)
            }
            # Do not turn unknown years or completed reading into asserted evidence.
            year = raw.get("year")
            values["year"] = (
                str(year)
                if type(year) is int and year > 0
                else year
                if isinstance(year, str)
                else ""
            )
            authors = raw.get("authors", [])
            if not isinstance(authors, str) and not (
                isinstance(authors, list) and all(isinstance(a, str) for a in authors)
            ):
                authors = []
                values["note"] = (
                    values.get("note", "") + "\n旧作者字段无法识别，请核对原记录。"
                ).strip()
            if not values.get("note") and isinstance(raw.get("notes"), str):
                values["note"] = raw["notes"]
            if values.get("url") and not re.fullmatch(
                r"https?://[^\s]+", values["url"], re.I
            ):
                values.pop("url")
                values["note"] = (
                    values.get("note", "") + "\n旧来源链接无法直接使用，请核对原记录。"
                ).strip()
            values.update(
                id=identifier,
                key=key,
                authors=authors,
                source_level="metadata",
                verified=False,
            )
            try:
                entry = clean_entry(values)
            except ValueError:
                rejected.append(
                    {**archived, "reason": "文献字段超限或无法规范化，原记录待人工核对"}
                )
                continue
            entries.append(entry)
            known_ids.add(identifier)
            if key:
                known_keys.add(key)
    return entries, rejected


def _legacy_result(output):
    tables = []
    saved = output.get("result_tables") or output.get("_saved_tables") or []
    if isinstance(saved, dict):
        saved = [{"title": k, **v} for k, v in saved.items() if isinstance(v, dict)]
    if isinstance(saved, list):
        for t in saved:
            if not isinstance(t, dict):
                continue
            rows = t.get("rows") or t.get("data") or []
            columns = t.get("columns") or []
            if isinstance(rows, list) and rows and isinstance(rows[0], dict):
                if any(not isinstance(row, dict) for row in rows):
                    raise ValueError("旧结果表的数据行格式不一致。")
                columns = list(rows[0])
                rows = [[r.get(c) for c in columns] for r in rows]
            if isinstance(columns, list) and isinstance(rows, list):
                columns = [str(column) for column in columns]
                rows = copy.deepcopy(rows)
                if "index" in t:
                    index = t["index"]
                    if not isinstance(index, list) or len(index) != len(rows):
                        raise ValueError("旧结果表的行名数量与数据行不一致。")
                    if any(
                        value is not None and type(value) not in (str, bool, int, float)
                        for value in index
                    ):
                        raise ValueError("旧结果表的行名格式无效。")
                    name = t.get("index_name")
                    base = (
                        str(name) if name is not None and str(name).strip() else "行名"
                    )
                    label, suffix = base, 2
                    while label in columns:
                        label = f"{base} ({suffix})"
                        suffix += 1
                    columns = [label, *columns]
                    if any(not isinstance(row, list) for row in rows):
                        raise ValueError("旧结果表的数据行格式无效。")
                    rows = [[value, *row] for value, row in zip(index, rows)]
                tables.append(
                    {
                        "title": str(t.get("title", "历史结果表")),
                        "columns": columns,
                        "rows": rows,
                    }
                )
    return {
        "title": output.get("test_name_zh") or "历史分析摘要",
        "n": (output.get("missing_meta") or {}).get("n_after", 0),
        "tables": tables,
        "summary": "从旧项目保留的摘要。完整计算对象未保存，重新生成诊断和图表前需要复算。",
        "warnings": ["历史汇总结果，不代表已在新版重新计算。"],
        "legacy": copy.deepcopy(output),
        "summary_only": True,
    }


def _legacy_text(*values):
    """Choose filled source text without interpreting or rewriting its content."""
    for value in values:
        if isinstance(value, str) and value.strip():
            return value
        if isinstance(value, list) and all(isinstance(item, str) for item in value):
            text = "\n".join(item for item in value if item.strip())
            if text:
                return text
    return ""


def _wizard_paper(project, study, source, name):
    paper = source.get("paper_engine_state") or {}
    wizard = source.get("undergrad_wizard_data")
    wizard = wizard if isinstance(wizard, dict) else {}
    sections = paper.get("generated_sections", {})
    if sections is None:
        sections = {}
    if not isinstance(sections, dict):
        raise ValueError("旧论文段落格式无效。")  # noqa: TRY004
    sections = {
        str(k): value for k, value in sections.items() if isinstance(value, str)
    }
    title = _legacy_text(
        paper.get("title_hint"), paper.get("topic"), wizard.get("title"), name
    )
    question = _legacy_text(
        paper.get("research_questions"),
        paper.get("research_question"),
        wizard.get("research_q"),
        wizard.get("research_question"),
    )
    hypotheses = _legacy_text(
        paper.get("hypotheses"),
        paper.get("hypothesis"),
        wizard.get("hypothesis"),
        wizard.get("hypotheses"),
    )
    introduction = "\n\n".join(text for text in (question, hypotheses) if text)
    candidates = {
        "introduction": _legacy_text(
            paper.get("introduction_text"),
            wizard.get("introduction_text"),
            wizard.get("intro_text"),
            introduction,
        ),
        "methods": _legacy_text(
            paper.get("method_text"), paper.get("procedure"), wizard.get("method_text")
        ),
        "results": _legacy_text(paper.get("result_text"), wizard.get("result_text")),
        "discussion": _legacy_text(
            paper.get("discussion_text"), wizard.get("discussion_text")
        ),
        "limitations": _legacy_text(
            paper.get("limitations_text"), wizard.get("limitations_text")
        ),
    }
    for key, value in candidates.items():
        # A populated study chapter is also an existing manuscript, so filling a
        # generic section must not duplicate or supersede it.
        chapter = f"study:{study['id']}:{key}"
        if value and not _legacy_text(sections.get(key), sections.get(chapter)):
            sections[key] = value
    project["paper"].update(title=title, sections=sections, legacy=copy.deepcopy(paper))
    # Imported wizard text is a draft, not a retrospective preregistration or
    # evidence that the researcher approved a new protocol.
    if (
        question
        or hypotheses
        or _legacy_text(
            wizard.get("title"), paper.get("title_hint"), paper.get("topic")
        )
    ):
        variables, seen = [], set()
        for field, role in (("iv", "自变量"), ("dv", "因变量")):
            value = wizard.get(field)
            if (
                isinstance(value, str)
                and value.strip()
                and len(value) <= 80
                and value not in seen
            ):
                variables.append(
                    {"name": value, "role": role, "unit": "", "definition": ""}
                )
                seen.add(value)
        protocol = {
            "id": uid(),
            "version": 1,
            "title": title if len(title) <= 200 else "旧版研究方案",
            "question": question,
            "hypotheses": hypotheses,
            "sample_rationale": _legacy_text(
                paper.get("sample_rationale"), wizard.get("sample_rationale")
            ),
            "preregistration": _legacy_text(
                paper.get("preregistration"), wizard.get("preregistration")
            ),
            "exclusion_criteria": _legacy_text(
                paper.get("exclusion_criteria"), wizard.get("exclusion_criteria")
            ),
            "variables": variables,
            "literature_refs": [],
            "literature": [],
            "created_at": stamp(),
            "based_on": None,
            "source": "legacy",
            "review_required": True,
        }
        # Oversized source text remains fully preserved in legacy_workspace and
        # the original file. It cannot be silently truncated into a new protocol.
        if all(
            len(protocol[key]) <= 12000
            for key in (
                "question",
                "hypotheses",
                "sample_rationale",
                "preregistration",
                "exclusion_criteria",
            )
        ):
            study["protocols"] = [protocol]
            study["active_protocol_id"] = protocol["id"]


def import_legacy(store, payload: bytes, name: str) -> dict:
    if not isinstance(payload, bytes) or len(payload) > MAX_UNPACKED:
        raise ValueError("旧项目超过 200 MiB，无法导入。")
    raw = read_snapshot(payload)
    # Some historical project exports wrap the workspace with project metadata.
    source = raw.get("workspace", raw)
    if not isinstance(source, dict) or not any(
        k in source
        for k in (
            "_schema",
            "df_b64",
            "undergrad_wizard_data",
            "paper_engine_state",
            "upstream_state",
        )
    ):
        raise ValueError("未识别到旧版项目快照。")
    schema = source.get("_schema", "workspace_v1")
    if schema not in (
        "workspace_v1",
        "workspace_v2",
        "v1",
        "v2",
        "v2.5",
        "v2.9",
        "v3.0",
        "v3.1",
        "v3.2",
        "v3.3",
        "v3.4",
        "v3.5",
    ):
        raise ValueError("旧项目版本未知或高于支持版本，请保留原文件并升级后再试。")
    for key in (
        "plan",
        "analysis_output",
        "paper_engine_state",
        "literature_review_state",
    ):
        if source.get(key) is not None and not isinstance(source[key], dict):
            raise ValueError("旧项目的分析或论文字段格式无效。")
    output = source.get("analysis_output") or {}
    if output.get("missing_meta") is not None and not isinstance(
        output["missing_meta"], dict
    ):
        raise ValueError("旧分析的样本记录格式无效。")
    frame = None
    if source.get("df_b64"):
        if not isinstance(source["df_b64"], str):
            raise ValueError("旧项目数据格式错误。")
        try:
            frame = unpack_frame(source["df_b64"], source.get("df_schema"))
        except Exception as exc:
            raise ValueError("旧项目数据校验失败，原始项目未改变。") from exc
    project = store.create_project(name)
    try:
        study = project["studies"][0]
        study["legacy_workspace"] = {
            k: copy.deepcopy(v) for k, v in source.items() if k != "df_b64"
        }
        study["designs"] = []
        for key in ("questionnaire_design", "experiment_design"):
            if isinstance(source.get(key), dict):
                study["legacy_designs"] = {
                    **study.get("legacy_designs", {}),
                    key: copy.deepcopy(source[key]),
                }
        if frame is not None:
            asset = store.put_frame(project["id"], frame)
            version = {
                "id": uid(),
                "asset": asset,
                "created_at": stamp(),
                "rows": len(frame),
                "columns": list(frame.columns),
                "rules": {},
                "summary": {"source": "legacy"},
            }
            ds = {
                "id": uid(),
                "name": source.get("file_name") or "旧项目数据",
                "versions": [version],
                "active_version_id": version["id"],
            }
            study["datasets"].append(ds)
            study["active_dataset_id"] = ds["id"]
            output = source.get("analysis_output")
            plan = source.get("plan") or {}
            if isinstance(output, dict) and output:
                method = plan.get("test_type", output.get("test_type", "descriptive"))
                study["runs"].append(
                    {
                        "id": uid(),
                        "study_id": study["id"],
                        "dataset_id": ds["id"],
                        "version_id": version["id"],
                        "created_at": stamp(),
                        "status": "success",
                        "plan": upgrade_plan(plan, method),
                        "result": _legacy_result(output),
                        "stale": True,
                        "legacy_summary": True,
                    }
                )
        paper = source.get("paper_engine_state") or {}
        if isinstance(paper, dict):
            _wizard_paper(project, study, source, name)
            ref = paper.get("analysis_ref")
            if (
                isinstance(ref, dict)
                and study["runs"]
                and ref.get("snapshot_id") == output.get("snapshot_id")
                and ref.get("snapshot_id")
            ):
                project["paper"]["refs"] = [study["runs"][0]["id"]]
        project["literature"], rejected = _literature(source)
        if rejected:
            project["legacy_literature_unmapped"] = rejected
        project["migration"] = {
            "source_format": source.get("_schema", "legacy"),
            "imported_at": stamp(),
            "source_sha256": hashlib.sha256(payload).hexdigest(),
            "summary_only": True,
            "notes": [
                "原快照完整保留，旧数据和手写内容未覆盖。",
                "旧版未保存的统计对象需复算。",
            ],
        }
        if rejected:
            project["migration"]["notes"].append(
                f"{len(rejected)} 条文献记录待核对，已保存在迁移档案。"
            )
        saved = store.save(project)
        original = store._dir(project["id"]) / "legacy-original.bin"
        original.write_bytes(payload)
        return saved
    except Exception:
        # This directory was created by this call, and contains no existing user project.
        import shutil

        shutil.rmtree(store._dir(project["id"]))
        raise

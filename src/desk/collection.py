"""Design, local collection export and verified result import."""

from __future__ import annotations

import copy
import json
import uuid


from fastapi import APIRouter, Request
from fastapi.responses import Response

from .offline import clean_design, export_page, receipt_frame, stamp

router = APIRouter()


def study_in(project: dict, sid: str) -> dict:
    study = next((s for s in project["studies"] if s["id"] == sid), None)
    if study is None:
        raise ValueError("研究不存在")
    return study


def _protocol_text(value, name, limit=12000):
    if value is None:
        return ""
    if not isinstance(value, str) or len(value) > limit:
        raise ValueError(f"{name}应为不超过 {limit} 字的文本")
    return value.strip()


@router.post("/projects/{pid}/studies/{sid}/protocols")
def save_protocol(pid: str, sid: str, body: dict, request: Request):
    """Append a confirmed internal protocol snapshot; historical versions are never edited."""
    if body.get("confirmed") is not True:
        raise ValueError("请核对研究方案并确认保存新版本")
    raw = body.get("protocol")
    if not isinstance(raw, dict):
        raise ValueError("研究方案格式无效")
    question = _protocol_text(raw.get("question"), "研究问题", 4000)
    if not question:
        raise ValueError("请填写研究问题")
    protocol = {
        "id": uuid.uuid4().hex,
        "created_at": stamp(),
        "question": question,
        "title": _protocol_text(raw.get("title"), "方案名称", 200) or question[:60],
    }
    for field, label in (
        ("hypotheses", "研究假设"),
        ("sample_rationale", "样本量依据"),
        ("preregistration", "预注册编号或说明"),
        ("exclusion_criteria", "排除标准"),
    ):
        protocol[field] = _protocol_text(raw.get(field), label)
    variables = raw.get("variables", [])
    if not isinstance(variables, list) or len(variables) > 100:
        raise ValueError("变量定义最多 100 条")
    protocol["variables"] = []
    seen = set()
    for row in variables:
        if not isinstance(row, dict):
            raise ValueError("变量定义格式无效")
        variable = {
            key: _protocol_text(row.get(key), label, limit)
            for key, label, limit in (
                ("name", "变量名称", 80),
                ("role", "变量角色", 80),
                ("unit", "变量单位", 80),
                ("definition", "操作定义", 2000),
            )
        }
        if not variable["name"] or variable["name"] in seen:
            raise ValueError("变量名称不能为空且不能重复")
        seen.add(variable["name"])
        protocol["variables"].append(variable)
    references = raw.get("literature_refs", [])
    if (
        not isinstance(references, list)
        or len(references) > 50
        or any(not isinstance(r, str) for r in references)
    ):
        raise ValueError("请选择最多 50 篇项目文献")
    if len(set(references)) != len(references):
        raise ValueError("关联文献不能重复")

    def apply(project):
        from .publication import literature_entries

        study = study_in(project, sid)
        sources = {entry["id"]: entry for entry in literature_entries(project)}
        if any(ref not in sources for ref in references):
            raise ValueError("部分关联文献已移除，请重新核对选择")
        based_on = body.get("based_on")
        versions = study.setdefault("protocols", [])
        if based_on is not None and not any(p["id"] == based_on for p in versions):
            raise ValueError("方案来源版本不属于当前研究")
        protocol["version"] = len(versions) + 1
        protocol["based_on"] = based_on
        protocol["literature_refs"] = references.copy()
        protocol["literature"] = copy.deepcopy([sources[ref] for ref in references])
        if len(json.dumps(protocol, ensure_ascii=False).encode("utf-8")) > 1_000_000:
            raise ValueError("方案证据快照超过 1 MB，请减少本次关联文献")
        versions.append(copy.deepcopy(protocol))
        study["active_protocol_id"] = protocol["id"]

    return request.app.state.service.mutate(pid, body.get("revision"), apply)


@router.post("/projects/{pid}/studies/{sid}/designs")
def save_design(pid: str, sid: str, body: dict, request: Request):
    svc = request.app.state.service
    design = clean_design(body.get("design", {}))

    def apply(project):
        study = study_in(project, sid)
        protocol_id = body.get("protocol_id", study.get("active_protocol_id"))
        if protocol_id is not None:
            if not any(p["id"] == protocol_id for p in study.get("protocols", [])):
                raise ValueError("关联方案版本不属于当前研究")
            design["protocol_id"] = protocol_id
        study.setdefault("designs", []).append(design)

    return svc.mutate(pid, body.get("revision"), apply)


@router.get("/projects/{pid}/studies/{sid}/designs/{did}/offline")
def offline(pid: str, sid: str, did: str, request: Request):
    study = study_in(request.app.state.service.get(pid), sid)
    design = next((d for d in study.get("designs", []) if d["id"] == did), None)
    if design is None:
        raise ValueError("设计版本不存在")
    from .experiment.exporter import PUBLIC_JSPSYCH_FIELDS

    public_fields = {
        "id",
        "version",
        "kind",
        "title",
        "instructions",
        "created_at",
        "items",
        "images",
        "trials",
        "timeout_ms",
        "assignment",
    } | set(PUBLIC_JSPSYCH_FIELDS)
    payload = {key: value for key, value in design.items() if key in public_fields}
    if design.get("kind") == "bundle":
        designs = study.get("designs", [])
        survey = next(
            (d for d in designs if d["id"] == design.get("survey_design_id")), None
        )
        exp = next(
            (d for d in designs if d["id"] == design.get("experiment_design_id")), None
        )
        if survey is None or exp is None:
            raise ValueError("连测包引用的问卷或实验设计版本已缺失")
        payload["survey_design"] = {
            k: v for k, v in survey.items() if k in public_fields
        }
        payload["experiment_design"] = {
            k: v for k, v in exp.items() if k in public_fields
        }
    from .table_download import safe_filename

    page = export_page(pid, sid, payload)
    download_name = safe_filename(f"study-{did[:12]}.html", "study.html")
    return Response(
        page,
        media_type="text/html; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{download_name}"',
            "X-Content-Type-Options": "nosniff",
        },
    )


def _split_bundle_receipts(project, sid, receipts: list[dict]):
    if not isinstance(receipts, list) or not receipts:
        return None
    if len(receipts) > 500:
        raise ValueError("每批需导入 1 至 500 个结果文件")
    schemas = {r.get("schema") for r in receipts if isinstance(r, dict)}
    if "psy-local-bundle-v1" not in schemas:
        return None
    if len(schemas) > 1:
        raise ValueError("连测包结果文件请单独导入，勿与普通单任务结果混放。")
    from .experiment.receipts import reject_pilot_record

    designs = {d["id"]: d for d in study_in(project, sid).get("designs", [])}
    sources = [project["id"], *project.get("collection_source_ids", [])]
    surveys, experiments = [], []
    survey_ids, experiment_ids = set(), set()
    for rec in receipts:
        if not isinstance(rec, dict):
            raise ValueError("连测包结果文件格式不受支持")
        sr, er = rec.get("survey_receipt"), rec.get("experiment_receipt")
        if not isinstance(sr, dict) or not isinstance(er, dict):
            raise ValueError("连测包结果缺少问卷或实验子记录。")
        # Reject the whole bundle before writing even the survey asset.
        for record in (rec, sr, er):
            reject_pilot_record(record)
        bundle_id = rec.get("bundle_id")
        bundle = designs.get(bundle_id) if isinstance(bundle_id, str) else None
        if (not bundle or bundle.get("kind") != "bundle"
                or rec.get("bundle_version", bundle["version"]) != bundle["version"]):
            raise ValueError("找不到当前研究对应的连测包版本。")
        if rec.get("project_id") not in sources or rec.get("study_id") != sid:
            raise ValueError("连测包的项目或研究不一致。")
        for child, kind, schema in ((sr, "survey", "psy-local-v1"), (er, "experiment", "psy-local-v2")):
            design = designs.get(bundle.get(f"{kind}_design_id"))
            if (not design or design.get("kind") != kind or child.get("schema") != schema
                    or child.get("design_id") != design["id"]
                    or child.get("design_version") != design["version"]):
                raise ValueError("连测包与问卷或实验的设计版本不一致。")
            if any(child.get(k) != rec.get(k) for k in ("project_id", "study_id", "participant_id")):
                raise ValueError("连测包与子记录的项目、研究或匿名编号不一致。")
            if not isinstance(child.get("receipt_id"), str) or not child["receipt_id"]:
                raise ValueError("连测包缺少子记录的作答编号。")
        survey_ids.add(sr["receipt_id"])
        experiment_ids.add(er["receipt_id"])
        surveys.append(sr)
        experiments.append(er)
    if not survey_ids.isdisjoint(experiment_ids):
        raise ValueError("连测包问卷和实验不能共用作答编号。")
    return surveys, experiments


def _check_saved_legacy_revisions(svc, project, sid, receipts, summary):
    registry = project.get("collection_versions", {})
    existing = set(project.get("collection_receipts", []))
    design_id = summary["design_id"]
    check = {}
    for record in receipts:
        rid = record["receipt_id"]
        prior = registry.get(rid, {})
        if (rid in existing and prior.get("study_id") == sid
                and prior.get("design_id") == design_id
                and prior.get("design_version") == summary["design_version"]
                and prior.get("record_revision") == record.get("record_revision", 1)):
            check[rid] = record
    if not check:
        return

    study = study_in(project, sid)
    dataset = next((ds for ds in study["datasets"] if ds.get("collection_design_id") == design_id), None)
    if dataset is None:
        return
    vid = dataset.get("collection_version_id", dataset["active_version_id"])
    version = next((v for v in dataset["versions"] if v["id"] == vid), None)
    if not version or (version.get("summary") or {}).get("source") != "local_collection":
        return

    design = next(d for d in study["designs"] if d["id"] == design_id)
    columns = ["collection_status", "duration_ms"]
    is_experiment = design["kind"] == "experiment"
    columns += (["trial_index", "response", "rt_ms"] if is_experiment
                else [item["id"] for item in design["items"]])
    source = svc.store.frame(project["id"], version["asset"])
    if not {"receipt_id", *columns}.issubset(source.columns):
        return
    saved = source.loc[source["receipt_id"].isin(check), ["receipt_id", *columns]]
    if saved.empty:
        return
    new, _, _ = receipt_frame(
        dict(project, collection_receipts=[], collection_versions={}), sid,
        [check[rid] for rid in saved["receipt_id"].unique()],
    )

    def observations(frame):
        if is_experiment:
            frame = frame.sort_values("trial_index")
        return frame.astype(object).where(frame.notna(), None).to_numpy().tolist()

    incoming = new.groupby("receipt_id")
    for rid, prior_rows in saved.groupby("receipt_id"):
        if observations(prior_rows[columns]) != observations(incoming.get_group(rid)[columns]):
            raise ValueError("同一作答编号的相同修订号存在内容冲突，请核对原文件。")


def _prepare_batch(svc, project, sid, receipts):
    """Load saved trial prefixes only for older files or pre-upgrade projects."""
    registry = project.get("collection_versions", {})
    needed = set()
    if isinstance(receipts, list) and len(receipts) <= 500:
        for rec in receipts:
            if not isinstance(rec, dict) or rec.get("schema") != "psy-local-v2":
                continue
            rid = rec.get("receipt_id")
            prior = registry.get(rid) if isinstance(rid, str) else None
            rev = rec.get("record_revision", 1)
            if prior and type(rev) is int and (not prior.get("evidence") or rev < prior.get("record_revision", 1)):
                needed.add(rid)
    if needed:
        from .experiment.receipts import historical_evidence

        registry = registry.copy()
        for ds in study_in(project, sid)["datasets"]:
            if not ds.get("collection_design_id") or not any(
                registry[r].get("design_id") == ds["collection_design_id"] for r in needed
            ):
                continue
            vid = ds.get("collection_version_id", ds["active_version_id"])
            version = next((v for v in ds["versions"] if v["id"] == vid), None)
            if not version:
                continue
            df = svc.store.frame(project["id"], version["asset"])
            if "receipt_id" not in df or "trial_index" not in df:
                continue
            for rid, part in df[df["receipt_id"].isin(needed)].groupby("receipt_id"):
                proof, trials = historical_evidence(part)
                registry[rid] = dict(registry[rid], evidence=proof, _observations=trials)
                needed.remove(rid)
        if needed:
            raise ValueError("原回收表中缺少对应试次，无法排除续答冲突。")
        project = dict(project, collection_versions=registry)
    prepared = receipt_frame(project, sid, receipts)
    if receipts[0]["schema"] == "psy-local-v1":
        _check_saved_legacy_revisions(svc, project, sid, receipts, prepared[2])
    return prepared


def _commit_one_receipt_batch(svc, project, pid, sid, prepared):
    frame, accepted, summary = prepared
    if not accepted:
        return None, summary
    study = study_in(project, sid)
    designs = study.get("designs", [])
    design = next(d for d in designs if d["id"] == summary["design_id"])
    vid, did = uuid.uuid4().hex, uuid.uuid4().hex
    dictionary = {
        i["id"]: {
            "min": i["min"],
            "max": i["max"],
            "reverse": i["reverse"],
            "dimension": i["dimension"],
            "label": i["text"],
        }
        for i in design.get("items", [])
    }
    dataset = next(
        (
            d
            for d in study["datasets"]
            if d.get("collection_design_id") == design["id"]
        ),
        None,
    )
    if dataset:
        collection_version = dataset.get(
            "collection_version_id", dataset["active_version_id"]
        )
        prior = next(
            v for v in dataset["versions"] if v["id"] == collection_version
        )
        previous = svc.store.frame(pid, prior["asset"])
        replaced = {r["receipt_id"] for r in accepted}
        previous = previous.loc[~previous["receipt_id"].isin(replaced)]
        import pandas as pd

        frame = pd.concat([previous, frame], ignore_index=True)
    frame = frame.convert_dtypes()
    asset = svc.store.put_frame(pid, frame)
    version = {
        "id": vid,
        "asset": asset,
        "created_at": stamp(),
        "rows": len(frame),
        "columns": frame.columns.tolist(),
        "rules": {},
        "summary": {
            **summary,
            "dictionary": dictionary,
            "source": "local_collection",
            "notes": ["原始记录含中断状态；分析前请核对纳入规则。"],
        },
    }
    if dataset:
        dataset["versions"].append(version)
        dataset["active_version_id"] = vid
        dataset["collection_version_id"] = vid
        did = dataset["id"]
        for run in study["runs"]:
            if run["dataset_id"] == did:
                run["stale"] = True
    else:
        study["datasets"].append(
            {
                "id": did,
                "name": design["title"] + " · 本地回收",
                "versions": [version],
                "active_version_id": vid,
                "collection_version_id": vid,
                "collection_design_id": design["id"],
                **(
                    {"collection_engine": design["engine"]}
                    if design.get("engine")
                    else {}
                ),
            }
        )
    study["active_dataset_id"] = did
    project["active_study_id"] = sid
    project["collection_receipts"] = list(
        dict.fromkeys(
            [
                *project.get("collection_receipts", []),
                *(r["receipt_id"] for r in accepted),
            ]
        )
    )
    project.setdefault("collection_versions", {}).update(
        {r["receipt_id"]: r for r in accepted}
    )
    return did, summary


def _reused_ids(project, accepted):
    """Warn about distinct sessions sharing a code, not a revision of the same receipt."""
    if not accepted:
        return set()
    incoming = {r["receipt_id"] for r in accepted}
    seen = {
        r["participant_id"] for rid, r in project.get("collection_versions", {}).items()
        if rid not in incoming and r.get("design_id") == accepted[0]["design_id"]
    }
    repeated = set()
    for record in accepted:
        code = record["participant_id"]
        if code in seen:
            repeated.add(code)
        seen.add(code)
    return repeated


@router.post("/projects/{pid}/studies/{sid}/receipts/preview")
def preview_receipts(pid: str, sid: str, body: dict, request: Request):
    svc = request.app.state.service
    project = svc.get(pid)
    raw = body.get("receipts", [])
    split = _split_bundle_receipts(project, sid, raw)
    if split is not None:
        surveys, experiments = split
        _, s_new, s_sum = _prepare_batch(svc, project, sid, surveys)
        _, e_new, e_sum = _prepare_batch(svc, project, sid, experiments)
        repeated = _reused_ids(project, s_new) | _reused_ids(project, e_new)
        accepted = {r["receipt_id"]: r for r in (*s_new, *e_new)}
        pairs = {
            (survey["receipt_id"], experiment["receipt_id"])
            for survey, experiment in zip(surveys, experiments, strict=True)
            if survey["receipt_id"] in accepted or experiment["receipt_id"] in accepted
        }
        registry = project.get("collection_versions", {})

        def was_interrupted(rid):
            record = accepted.get(rid, registry.get(rid, {}))
            return record.get("status") == "interrupted"

        interrupted = sum(
            any(was_interrupted(rid) for rid in pair)
            for pair in pairs
        )
        return {
            "bundle": True,
            **({"reused_participants": len(repeated)} if repeated else {}),
            "accepted": len(pairs),
            "duplicates": len(surveys) - len(pairs),
            "interrupted": interrupted,
            "rows": s_sum["rows"] + e_sum["rows"],
            "survey_rows": s_sum["rows"],
            "experiment_rows": e_sum["rows"],
        }
    _, accepted, summary = _prepare_batch(svc, project, sid, raw)
    if repeated := _reused_ids(project, accepted):
        summary["reused_participants"] = len(repeated)
    return summary


@router.post("/projects/{pid}/studies/{sid}/receipts")
def import_receipts(pid: str, sid: str, body: dict, request: Request):
    svc = request.app.state.service

    def apply(project):
        raw = body.get("receipts", [])
        split = _split_bundle_receipts(project, sid, raw)
        if split is not None:
            surveys, experiments = split
            # Validate both halves before creating either data asset.
            survey_batch = _prepare_batch(svc, project, sid, surveys)
            experiment_batch = _prepare_batch(svc, project, sid, experiments)
            s_did, _ = _commit_one_receipt_batch(svc, project, pid, sid, survey_batch)
            e_did, _ = _commit_one_receipt_batch(svc, project, pid, sid, experiment_batch)
            if not s_did and not e_did:
                raise ValueError("所选连测包结果已经导入，未新增数据")
            return
        prepared = _prepare_batch(svc, project, sid, raw)
        did, _ = _commit_one_receipt_batch(svc, project, pid, sid, prepared)
        if not did:
            raise ValueError("所选结果已经导入，未新增数据")

    with svc.store.receipt_assets(pid):
        return svc.mutate(pid, body.get("revision"), apply)

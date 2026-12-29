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
    page = export_page(pid, sid, payload)
    return Response(
        page,
        media_type="text/html; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="study-{did[:12]}.html"',
            "X-Content-Type-Options": "nosniff",
        },
    )


def _split_bundle_receipts(receipts: list[dict]):
    if not isinstance(receipts, list) or not receipts:
        return None
    schemas = {r.get("schema") for r in receipts if isinstance(r, dict)}
    if "psy-local-bundle-v1" not in schemas:
        return None
    if len(schemas) > 1:
        raise ValueError("连测包结果文件请单独导入，勿与普通单任务结果混放。")
    surveys, experiments = [], []
    for rec in receipts:
        sr, er = rec.get("survey_receipt"), rec.get("experiment_receipt")
        if not isinstance(sr, dict) or not isinstance(er, dict):
            raise ValueError("连测包结果缺少问卷或实验子记录。")
        if sr.get("participant_id") != er.get("participant_id"):
            raise ValueError("连测包内问卷与实验的匿名编号不一致。")
        surveys.append(sr)
        experiments.append(er)
    return surveys, experiments


def _commit_one_receipt_batch(svc, project, pid, sid, receipts):
    frame, accepted, summary = receipt_frame(project, sid, receipts)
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


@router.post("/projects/{pid}/studies/{sid}/receipts/preview")
def preview_receipts(pid: str, sid: str, body: dict, request: Request):
    project = request.app.state.service.get(pid)
    raw = body.get("receipts", [])
    split = _split_bundle_receipts(raw)
    if split is not None:
        surveys, experiments = split
        _, _, s_sum = receipt_frame(project, sid, surveys)
        _, _, e_sum = receipt_frame(project, sid, experiments)
        return {
            "bundle": True,
            "accepted": max(s_sum["accepted"], e_sum["accepted"]),
            "duplicates": max(s_sum["duplicates"], e_sum["duplicates"]),
            "interrupted": max(s_sum["interrupted"], e_sum["interrupted"]),
            "rows": s_sum["rows"] + e_sum["rows"],
            "survey_rows": s_sum["rows"],
            "experiment_rows": e_sum["rows"],
        }
    _, _, summary = receipt_frame(project, sid, raw)
    return summary


@router.post("/projects/{pid}/studies/{sid}/receipts")
def import_receipts(pid: str, sid: str, body: dict, request: Request):
    svc = request.app.state.service

    def apply(project):
        raw = body.get("receipts", [])
        split = _split_bundle_receipts(raw)
        if split is not None:
            surveys, experiments = split
            s_did, _ = _commit_one_receipt_batch(svc, project, pid, sid, surveys)
            e_did, _ = _commit_one_receipt_batch(svc, project, pid, sid, experiments)
            if not s_did and not e_did:
                raise ValueError("所选连测包结果已经导入，未新增数据")
            return
        did, _ = _commit_one_receipt_batch(svc, project, pid, sid, raw)
        if not did:
            raise ValueError("所选结果已经导入，未新增数据")

    return svc.mutate(pid, body.get("revision"), apply)

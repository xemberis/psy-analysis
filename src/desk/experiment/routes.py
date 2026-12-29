"""HTTP routes for jsPsych 8 experiment check, pilot verification and synthetic dry-run."""

from __future__ import annotations

import uuid
from fastapi import APIRouter, Request

from ..collection import study_in
from ..offline import stamp
from .receipts import verify_v2_receipts
from .schema import PARADIGMS, clean_jspsych_design
from .stroop import check_stroop_design, generate_synthetic_stroop_receipts

router = APIRouter()
STUDY = "/projects/{pid}/studies/{sid}"


@router.get("/experiments/paradigms")
def list_paradigms():
    return list(PARADIGMS.values())


@router.post(STUDY + "/experiments/check")
def check_experiment(pid: str, sid: str, body: dict, request: Request):
    study_in(request.app.state.service.get(pid), sid)
    raw = body.get("design", body)
    design = clean_jspsych_design(raw)
    seed = body.get("seed", 2026)
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 0xFFFFFFFF:
        seed = 2026
    return {"design": design, "check": check_stroop_design(design, seed)}


@router.post(STUDY + "/designs/{did}/pilot-receipt")
def verify_pilot_receipt(pid: str, sid: str, did: str, body: dict, request: Request):
    """Validate an in-app pilot run server-side without mutating real collected data."""
    project = request.app.state.service.get(pid)
    study = study_in(project, sid)
    design = next((d for d in study.get("designs", []) if d["id"] == did), None)
    if design is None or design.get("engine") != "jspsych_v8":
        raise ValueError("找不到对应的 jsPsych 实验设计版本")
    receipt = body.get("receipt")
    if not isinstance(receipt, dict):
        raise ValueError("缺少试跑结果记录")
    quick = bool(body.get("quick_pilot", receipt.get("quick_pilot", False)))
    frame, accepted, summary = verify_v2_receipts(
        project,
        sid,
        [receipt],
        allow_synthetic=True,
        ignore_existing=True,
        quick_pilot=quick,
    )
    formal = frame.loc[~frame["practice"]] if len(frame) else frame
    correct_formal = formal.loc[formal["correct"] & ~formal["timed_out"]] if len(formal) else formal
    by_condition = []
    if len(formal):
        for cond, group in formal.groupby("condition", sort=False):
            ok = group.loc[group["correct"] & ~group["timed_out"]]
            by_condition.append(
                {
                    "condition": str(cond),
                    "trials": int(len(group)),
                    "accuracy": round(float(group["correct"].mean()), 4),
                    "mean_rt_ms": round(float(ok["rt_ms"].mean()), 1) if len(ok) else None,
                    "timeouts": int(group["timed_out"].sum()),
                }
            )
    meta = receipt.get("runtime_meta") or {}
    trial_cols = [
        "trial_index",
        "trial_id",
        "block",
        "practice",
        "condition",
        "word_label",
        "ink_color",
        "response",
        "correct_response",
        "outcome",
        "rt_ms",
    ]
    preview_df = frame[trial_cols].head(40).astype(object)
    preview_df = preview_df.where(preview_df.notna(), None)
    return {
        "verified": True,
        "quick_pilot": quick,
        "summary": summary,
        "accepted": accepted[0] if accepted else None,
        "formal_trials": int(len(formal)),
        "formal_accuracy": round(float(formal["correct"].mean()), 4) if len(formal) else None,
        "mean_correct_rt_ms": round(float(correct_formal["rt_ms"].mean()), 1)
        if len(correct_formal)
        else None,
        "by_condition": by_condition,
        "quality": {
            "blur_count": int(meta.get("blur_count", 0)),
            "visibility_hidden_count": int(meta.get("visibility_hidden_count", 0)),
            "estimated_fps": meta.get("estimated_fps"),
        },
        "trials": preview_df.to_dict(orient="records"),
    }


@router.post(STUDY + "/designs/{did}/synthetic-dryrun")
def create_synthetic_dryrun(pid: str, sid: str, did: str, body: dict, request: Request):
    """Create a clearly tagged synthetic dry-run dataset isolated from real receipts."""
    svc = request.app.state.service
    n_participants = body.get("n_participants", 12)
    if (
        isinstance(n_participants, bool)
        or not isinstance(n_participants, int)
        or not 4 <= n_participants <= 60
    ):
        raise ValueError("合成演练人数需为 4 至 60 之间的整数")

    def apply(project):
        study = study_in(project, sid)
        design = next((d for d in study.get("designs", []) if d["id"] == did), None)
        if design is None or design.get("engine") != "jspsych_v8":
            raise ValueError("找不到对应的 jsPsych 实验设计版本")
        receipts = generate_synthetic_stroop_receipts(
            pid, sid, design, n_participants=n_participants
        )
        frame, _, summary = verify_v2_receipts(
            project,
            sid,
            receipts,
            allow_synthetic=True,
            ignore_existing=True,
        )
        frame = frame.convert_dtypes()
        asset = svc.store.put_frame(pid, frame)
        vid, dsid = uuid.uuid4().hex, uuid.uuid4().hex
        version = {
            "id": vid,
            "asset": asset,
            "created_at": stamp(),
            "rows": len(frame),
            "columns": frame.columns.tolist(),
            "rules": {},
            "summary": {
                **summary,
                "source": "synthetic_dryrun",
                "synthetic": True,
                "notes": [
                    "合成演练数据（仅用于验证清洗、分析与论文链路，禁用于真实研究结论）。"
                ],
            },
        }
        study["datasets"].append(
            {
                "id": dsid,
                "name": design["title"] + " · 合成演练（非真实数据）",
                "versions": [version],
                "active_version_id": vid,
                "synthetic": True,
                "source_design_id": design["id"],
                "collection_engine": "jspsych_v8",
            }
        )
        study["active_dataset_id"] = dsid
        project["active_study_id"] = sid

    return svc.mutate(pid, body.get("revision"), apply)


@router.post(STUDY + "/datasets/{did}/remove-synthetic")
def remove_synthetic_dataset(pid: str, sid: str, did: str, body: dict, request: Request):
    """Safely remove a synthetic dry-run dataset once the researcher finishes testing."""
    svc = request.app.state.service

    def apply(project):
        study = study_in(project, sid)
        ds = next((d for d in study["datasets"] if d["id"] == did), None)
        if ds is None:
            raise KeyError("数据集不存在")
        if not ds.get("synthetic"):
            raise ValueError("仅允许一键清理合成演练数据集，真实研究数据不可直接删除。")
        cited = set(project.get("paper", {}).get("refs", []))
        cited_runs = [
            r for r in study["runs"] if r["dataset_id"] == did and r["id"] in cited
        ]
        if cited_runs:
            raise ValueError("该合成演练数据集的分析结果已被论文引用，请先在论文页移除引用后再清理。")
        study["runs"] = [r for r in study["runs"] if r["dataset_id"] != did]
        study["datasets"] = [d for d in study["datasets"] if d["id"] != did]
        if study.get("active_dataset_id") == did:
            study["active_dataset_id"] = (
                study["datasets"][-1]["id"] if study["datasets"] else None
            )

    return svc.mutate(pid, body.get("revision"), apply)

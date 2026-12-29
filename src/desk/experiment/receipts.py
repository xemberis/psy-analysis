"""Server-side ground-truth verification for psy-local-v2 jsPsych experiment receipts."""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING

from .paradigms import allowed_keys_for_design, generate_experiment_schedule

if TYPE_CHECKING:
    import pandas as pd

_ID_RE = re.compile(r"^[A-Za-z0-9_-]{2,80}$")
_RECEIPT_RE = re.compile(r"^[A-Za-z0-9_-]{8,80}$")
_SDT_PARADIGMS = frozenset({"go_nogo", "n_back", "recognition"})


def _score_trial(paradigm: str, expected: dict, response: str | None) -> tuple[bool, bool, str]:
    """Return (correct, timed_out, outcome) strictly from server-side ground truth."""
    if expected.get("phase") == "study":
        return True, False, "study"
    corr_key = expected.get("correct_response")
    is_target = expected.get("is_target")
    if paradigm in _SDT_PARADIGMS or corr_key is None:
        if corr_key is None:
            # Withhold response is correct rejection; pressing a key is false alarm.
            if response is None:
                return True, False, "correct_rejection"
            return False, False, "false_alarm"
        if is_target is True:
            if response == corr_key:
                return True, False, "hit"
            return False, response is None, "miss"
        if is_target is False:
            if response == corr_key:
                return True, False, "correct_rejection"
            if response is None:
                return False, True, "timeout"
            return False, False, "false_alarm"
    timed_out = response is None
    correct = (not timed_out) and (response == corr_key)
    outcome = "timeout" if timed_out else ("correct" if correct else "incorrect")
    return correct, timed_out, outcome


def verify_v2_receipts(
    project: dict,
    sid: str,
    receipts: list[dict],
    *,
    allow_synthetic: bool = False,
    ignore_existing: bool = False,
    quick_pilot: bool = False,
) -> tuple[pd.DataFrame, list[dict], dict]:
    """Verify psy-local-v2 receipts by reconstructing schedule & scoring server-side."""
    study = next((s for s in project["studies"] if s["id"] == sid), None)
    if study is None:
        raise ValueError("研究不存在")
    if not isinstance(receipts, list) or not 1 <= len(receipts) <= 500:
        raise ValueError("每批需导入 1 至 500 个结果文件")

    existing = set() if ignore_existing else set(project.get("collection_receipts", []))
    registry = {} if ignore_existing else project.get("collection_versions", {})
    seen, rows, accepted, duplicate, interrupted = set(), [], [], 0, 0
    batch_identities = {}
    source_design = None
    source_design_obj = None

    def latest_first(record):
        revision = record.get("record_revision", 1) if isinstance(record, dict) else 0
        return revision if type(revision) is int else 0

    for receipt in sorted(receipts, key=latest_first, reverse=True):
        if not isinstance(receipt, dict) or receipt.get("schema") != "psy-local-v2":
            raise ValueError("结果文件格式不受支持（应为 psy-local-v2）")
        is_synthetic = bool(receipt.get("synthetic", False))
        if is_synthetic and not allow_synthetic:
            raise ValueError("该文件为合成演练数据，不能作为真实被试数据导入。")
        allowed_projects = {project["id"], *project.get("collection_source_ids", [])}
        if (
            receipt.get("project_id") not in allowed_projects
            or receipt.get("study_id") != sid
        ):
            raise ValueError("结果属于其他项目或研究，请切换到原研究")
        did, version = receipt.get("design_id"), receipt.get("design_version")
        design = next(
            (
                d
                for d in study.get("designs", [])
                if d["id"] == did and d["version"] == version
            ),
            None,
        )
        if design is None or design.get("engine") != "jspsych_v8":
            raise ValueError("找不到结果对应的 jsPsych 实验设计版本")
        if source_design and source_design != (did, version):
            raise ValueError("不同设计版本请分别导入，以便核对试次与规则")
        source_design = (did, version)
        source_design_obj = design

        rid = receipt.get("receipt_id")
        participant = receipt.get("participant_id")
        if not isinstance(rid, str) or not _RECEIPT_RE.fullmatch(rid):
            raise ValueError("结果缺少有效作答编号")
        if not isinstance(participant, str) or not _ID_RE.fullmatch(participant):
            raise ValueError("结果缺少有效匿名参与者编号（仅允许字母、数字、下划线和短横线）")

        seed = receipt.get("seed")
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 0xFFFFFFFF:
            raise ValueError("结果缺少有效的随机化种子，无法在服务端核验试次序列")

        identity = (participant, seed)
        if rid in seen:
            if batch_identities[rid] != identity:
                raise ValueError("同一作答编号的参与者或随机序列种子不一致")
            duplicate += 1
            continue
        seen.add(rid)
        batch_identities[rid] = identity

        record_revision = receipt.get("record_revision", 1)
        if (
            isinstance(record_revision, bool)
            or not isinstance(record_revision, int)
            or not 1 <= record_revision <= 100000
        ):
            raise ValueError("作答记录修订号无效")

        prior = registry.get(rid)
        if prior and (
            prior.get("participant_id") != participant
            or prior.get("seed") != seed
            or any(
                prior.get(key, value) != value
                for key, value in (
                    ("study_id", sid),
                    ("design_id", did),
                    ("design_version", version),
                )
            )
        ):
            raise ValueError("同一作答编号的匿名参与者、随机种子或研究版本不一致")
        if rid in existing and (
            not prior
            or prior.get("status") == "completed"
            or record_revision <= prior.get("record_revision", 1)
        ):
            duplicate += 1
            continue

        status = receipt.get("status")
        if status not in {"completed", "interrupted"}:
            raise ValueError("结果缺少完成或中断状态")
        duration = receipt.get("duration_ms")
        if (
            isinstance(duration, bool)
            or not isinstance(duration, (int, float))
            or not math.isfinite(duration)
            or not 0 <= duration <= 86400000
        ):
            raise ValueError("作答时长无效")

        meta = receipt.get("runtime_meta") or {}
        if not isinstance(meta, dict):
            raise ValueError("运行环境质控信息格式无效")
        blur_count = meta.get("blur_count", 0)
        vis_hidden = meta.get("visibility_hidden_count", 0)
        est_fps = meta.get("estimated_fps")
        if (
            isinstance(blur_count, bool)
            or not isinstance(blur_count, int)
            or blur_count < 0
            or isinstance(vis_hidden, bool)
            or not isinstance(vis_hidden, int)
            or vis_hidden < 0
        ):
            raise ValueError("切屏或失焦计数无效")
        if est_fps is not None and (
            isinstance(est_fps, bool)
            or not isinstance(est_fps, (int, float))
            or not math.isfinite(est_fps)
            or not 1 <= est_fps <= 500
        ):
            est_fps = None

        use_quick = bool(quick_pilot or receipt.get("quick_pilot", False))
        expected_schedule = generate_experiment_schedule(design, seed, quick_pilot=use_quick)
        records = receipt.get("trials")
        if not isinstance(records, list) or not records or len(records) > len(expected_schedule):
            raise ValueError("实验试次记录为空或数量超出设计上限")
        if status == "completed" and len(records) != len(expected_schedule):
            raise ValueError("完成的实验缺少试次记录")

        allowed_keys = allowed_keys_for_design(design)
        paradigm = design["paradigm"]
        default_timeout = design.get("timeout_ms", 2000)
        base = {
            "participant_id": participant,
            "receipt_id": rid,
            "collection_status": status,
            "duration_ms": float(duration),
            "design_id": did,
            "design_version": version,
            "engine": "jspsych_v8",
            "paradigm": paradigm,
            "blur_count": blur_count,
            "visibility_hidden_count": vis_hidden,
            "estimated_fps": float(est_fps) if est_fps is not None else None,
            "synthetic": is_synthetic,
        }

        for n, trial in enumerate(records):
            expected = expected_schedule[n]
            if not isinstance(trial, dict):
                raise ValueError("实验试次格式无效")
            if (
                trial.get("trial_index") != expected["trial_index"]
                or trial.get("trial_id") != expected["trial_id"]
                or trial.get("stimulus_id") != expected["stimulus_id"]
            ):
                raise ValueError("实验试次标识或呈现顺序与随机种子重建结果不一致")

            raw_resp = trial.get("response")
            response = raw_resp.lower() if isinstance(raw_resp, str) else None
            if raw_resp is not None and not isinstance(raw_resp, str):
                raise ValueError("实验反应按键格式无效")
            if response is not None and allowed_keys and response not in allowed_keys:
                raise ValueError("实验按键不在当前设计允许范围内")

            trial_timeout = expected.get("timeout_ms", default_timeout)
            rt = trial.get("rt_ms")
            if expected.get("phase") == "study":
                rt_val = float(rt) if isinstance(rt, (int, float)) and math.isfinite(rt) else 0.0
            elif response is None:
                if rt is None:
                    rt_val = float(trial_timeout)
                elif (
                    isinstance(rt, bool)
                    or not isinstance(rt, (int, float))
                    or not math.isfinite(rt)
                    or not (trial_timeout - 50 <= rt <= trial_timeout + 500)
                ):
                    raise ValueError("未反应试次的超时时长与设计不一致")
                else:
                    rt_val = float(rt)
            else:
                if (
                    isinstance(rt, bool)
                    or not isinstance(rt, (int, float))
                    or not math.isfinite(rt)
                    or not 0 <= rt <= trial_timeout + 250
                ):
                    raise ValueError("实验反应时超出合法范围")
                rt_val = float(rt)

            correct, timed_out, outcome = _score_trial(paradigm, expected, response)

            rows.append(
                {
                    **base,
                    "block": expected["block"],
                    "phase": expected.get("phase", "practice" if expected["practice"] else "formal"),
                    "trial_index": expected["trial_index"],
                    "trial_id": expected["trial_id"],
                    "stimulus_id": expected["stimulus_id"],
                    "condition": expected["condition"],
                    "congruency": expected.get("congruency", expected["condition"]),
                    "word_label": expected.get("word_label", expected.get("display_text", "")),
                    "ink_color": expected.get("color_label", "默认"),
                    "practice": expected["practice"],
                    "response": response,
                    "correct_response": expected.get("correct_response"),
                    "correct": correct,
                    "outcome": outcome,
                    "rt_ms": rt_val,
                    "timed_out": timed_out,
                }
            )

        interrupted += int(status == "interrupted")
        accepted.append(
            {
                "receipt_id": rid,
                "participant_id": participant,
                "status": status,
                "record_revision": record_revision,
                "study_id": sid,
                "design_id": did,
                "design_version": version,
                "seed": seed,
            }
        )

    summary = {
        "accepted": len(accepted),
        "duplicates": duplicate,
        "interrupted": interrupted,
        "rows": len(rows),
        "design_id": source_design[0] if source_design else None,
        "design_version": source_design[1] if source_design else None,
        "engine": "jspsych_v8",
        "paradigm": source_design_obj["paradigm"] if source_design_obj else None,
        "design_title": source_design_obj["title"] if source_design_obj else None,
        "design_contract": source_design_obj.get("design_contract") if source_design_obj else None,
        "synthetic": bool(allow_synthetic and receipts and receipts[0].get("synthetic")),
    }
    import pandas as pd

    return pd.DataFrame(rows), accepted, summary

"""Server-side ground-truth verification for psy-local-v2 jsPsych experiment receipts."""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import TYPE_CHECKING

from .paradigms import allowed_keys_for_design, generate_experiment_schedule

if TYPE_CHECKING:
    import pandas as pd

_ID_RE = re.compile(r"^[A-Za-z0-9_-]{2,80}$")
_RECEIPT_RE = re.compile(r"^[A-Za-z0-9_-]{8,80}$")
_SDT_PARADIGMS = frozenset({"go_nogo", "n_back", "recognition"})


def _score_trial(design: dict, expected: dict, response: str | None) -> tuple[bool, bool, str]:
    """Return (correct, timed_out, outcome) strictly from server-side ground truth."""
    paradigm = design["paradigm"]
    if expected.get("phase") == "study":
        return True, False, "study"
    # In a two-key task silence is not a choice of the negative alternative.
    if response is None and (paradigm == "recognition" or
                             (paradigm == "n_back" and design.get("nontarget_key"))):
        return False, True, "timeout"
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


def reject_pilot_record(receipt: dict) -> None:
    if any(receipt.get(k, False) is not False for k in ("pilot", "quick_pilot")):
        raise ValueError("试跑记录不能导入正式回收，请使用正式实验包采集数据。")


def _digest(values):
    return hashlib.sha256(json.dumps(values, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _observations(rows):
    return [
        [int(r["trial_index"]), r["trial_id"], r["stimulus_id"], r["response"],
         float(r["rt_ms"]) if r["response"] is not None else None,
         float(r["wait_ms"]) if r["response"] is None and r.get("wait_ms") is not None else None]
        for r in rows
    ]


def _revision_proof(trials, answers, first):
    # Keep only fingerprints in the project registry, never a second copy of responses.
    return {
        "length": len(trials),
        "trials": _digest(trials),
        "answers": {k: _digest(int(v)) for k, v in answers.items()},
        "quality": _digest([
            float(first["duration_ms"]), int(first.get("blur_count", 0)),
            int(first.get("visibility_hidden_count", 0)),
            float(first["estimated_fps"]) if first.get("estimated_fps") is not None else None,
        ]),
    }


def historical_evidence(frame):
    """Reconstruct evidence from the original collection table for pre-upgrade records."""
    clean = frame.sort_values("trial_index").astype(object)
    records = clean.where(clean.notna(), None).to_dict("records")
    answers = {k: v for k, v in records[0].items() if k.startswith("survey_") and v is not None}
    trials = _observations(records)
    return _revision_proof(trials, answers, records[0]), trials


def _check_extension(old, new, new_trials):
    previous, current = old.get("evidence"), new["evidence"]
    if not previous:
        raise ValueError("缺少原作答核对依据，无法排除续答冲突，请先恢复原始回收表。")
    if old.get("record_revision", 1) == new.get("record_revision", 1):
        if previous != current or old["status"] != new["status"]:
            raise ValueError("同一作答编号的相同修订号存在内容冲突，请核对原文件。")
        return
    if (old["status"] == "completed" or previous["length"] > current["length"]
            or previous["trials"] != _digest(new_trials[:previous["length"]])
            or not previous["answers"].items() <= current["answers"].items()):
        raise ValueError("续答记录冲突，不能缩短记录、改写已有试次或替换已完成的作答。")


def verify_v2_receipts(
    project: dict,
    sid: str,
    receipts: list[dict],
    *,
    allow_synthetic: bool = False,
    ignore_existing: bool = False,
    pilot: bool = False,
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
    rows, accepted, duplicate, interrupted = [], [], 0, 0
    latest = {}
    source_design = None
    source_design_obj = None

    def latest_first(record):
        revision = record.get("record_revision", 1) if isinstance(record, dict) else 0
        return revision if type(revision) is int else 0

    for receipt in sorted(receipts, key=latest_first, reverse=True):
        if not isinstance(receipt, dict) or receipt.get("schema") != "psy-local-v2":
            raise ValueError("结果文件格式不受支持（应为 psy-local-v2）")
        # A file cannot opt itself into a shorter schedule on a collection path.
        if not pilot:
            reject_pilot_record(receipt)
            if quick_pilot:
                raise ValueError("快速试跑仅限试跑核验入口")
        if pilot and receipt.get("quick_pilot", quick_pilot) is not quick_pilot:
            raise ValueError("试跑模式与结果记录不一致")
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
        if design is None or design.get("engine") != "jspsych_v8" or design.get("kind", "experiment") != "experiment":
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

        expected_schedule = generate_experiment_schedule(design, seed, quick_pilot=quick_pilot)
        records = receipt.get("trials")
        if not isinstance(records, list) or not records or len(records) > len(expected_schedule):
            raise ValueError("实验试次记录为空或数量超出设计上限")
        if status == "completed" and len(records) != len(expected_schedule):
            raise ValueError("完成的实验缺少试次记录")

        allowed_keys = allowed_keys_for_design(design)
        paradigm = design["paradigm"]
        default_timeout = design.get("timeout_ms", 2000)
        single_key = paradigm == "go_nogo" or (paradigm == "n_back" and not design.get("nontarget_key"))
        if receipt.get("paradigm", paradigm) != paradigm:
            raise ValueError("作答记录的范式与实验设计不一致")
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

        answers = {}
        if paradigm == "custom_blocks":
            from .custom_blocks import verified_stage_answers

            answers = verified_stage_answers(design, expected_schedule, receipt)
            base.update(answers)

        verified = []
        for n, trial in enumerate(records):
            expected = expected_schedule[n]
            if not isinstance(trial, dict):
                raise ValueError("实验试次格式无效")
            if (
                type(trial.get("trial_index")) is not int
                or trial.get("trial_index") != expected["trial_index"]
                or trial.get("trial_id") != expected["trial_id"]
                or trial.get("stimulus_id") != expected["stimulus_id"]
            ):
                raise ValueError("实验试次标识或呈现顺序与随机种子重建结果不一致")

            if "response" not in trial:
                raise ValueError("试次缺少反应字段，不能按未按键计分")
            raw_resp = trial["response"]
            response = raw_resp.lower() if isinstance(raw_resp, str) else None
            if raw_resp is not None and not isinstance(raw_resp, str):
                raise ValueError("实验反应按键格式无效")
            capture_any_key = single_key or (
                paradigm == "custom_blocks" and expected["correct_response"] is None
            )
            if (response is not None and allowed_keys and response not in allowed_keys
                    and not (capture_any_key and response == "other")):
                raise ValueError("实验按键不在当前设计允许范围内")

            trial_timeout = expected.get("timeout_ms", default_timeout)
            rt = trial.get("rt_ms")
            if expected.get("phase") == "study":
                if response is not None or (rt is not None and rt != design["study_duration_ms"]):
                    raise ValueError("再认学习阶段不应有按键，呈现时长应与设计一致")
                rt_val = float(design["study_duration_ms"])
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
                    or not 0 <= rt <= trial_timeout
                ):
                    raise ValueError("实验反应时超出合法范围")
                rt_val = float(rt)

            correct, timed_out, outcome = _score_trial(design, expected, response)

            verified.append(
                {
                    **base,
                    "block": expected["block"],
                    **({"stage_id": expected["stage_id"]} if paradigm == "custom_blocks" else {}),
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
                    # A response deadline is not an observed response latency.
                    "rt_ms": rt_val if response is not None else None,
                    "wait_ms": rt_val if response is None else None,
                    "timed_out": timed_out,
                }
            )

        trials = _observations(verified)
        entry = {
            "receipt_id": rid, "participant_id": participant, "status": status,
            "record_revision": record_revision, "study_id": sid, "design_id": did,
            "design_version": version, "seed": seed,
            "evidence": _revision_proof(trials, answers, base),
        }
        # Every submitted revision is checked, including duplicates. The input
        # is sorted newest first, so compare consecutive versions per receipt.
        repeated = rid in latest
        if repeated:
            newer, newer_trials = latest[rid]
            if (newer["participant_id"], newer["seed"]) != (participant, seed):
                raise ValueError("同一作答编号的参与者或随机序列种子不一致")
            _check_extension(entry, newer, newer_trials)
        latest[rid] = entry, trials
        if prior:
            if record_revision >= prior.get("record_revision", 1):
                _check_extension(prior, entry, trials)
            elif "_observations" in prior:
                _check_extension(entry, prior, prior["_observations"])
        if repeated or (rid in existing and (not prior or record_revision <= prior.get("record_revision", 1))):
            duplicate += 1
            continue
        interrupted += int(status == "interrupted")
        rows.extend(verified)
        accepted.append(entry)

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

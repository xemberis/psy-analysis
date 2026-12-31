"""Self-contained local collection pages and their deliberately narrow data contract."""

from __future__ import annotations

import base64
import copy
import html
import io
import json
import math
import re
import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_IMAGE_BYTES = 256 * 1024
MAX_IMAGES_BYTES = 2 * 1024 * 1024
_IMAGE_ID_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}")
_DATA_URI_RE = re.compile(r"data:image/(png|jpeg);base64,([A-Za-z0-9+/=]+)")
_ITEM_ID_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,39}")
_RECEIPT_ID_RE = re.compile(r"[A-Za-z0-9_-]{8,80}")
_PARTICIPANT_SURVEY_RE = re.compile(r"[A-Za-z0-9_-]{2,80}")
_PARTICIPANT_EXP_RE = re.compile(r"[A-Za-z0-9_-]{8,80}")


def clean_images(value) -> list[dict]:
    if not isinstance(value, list) or len(value) > 20:
        raise ValueError("图片素材最多 20 张")
    images, seen, total = [], set(), 0
    for image in value:
        if not isinstance(image, dict):
            raise ValueError("图片素材格式无效")  # noqa: TRY004 - Request validation uses the shared 400 handler.
        identifier, data = image.get("id"), image.get("data")
        if (
            not isinstance(identifier, str)
            or not _IMAGE_ID_RE.fullmatch(identifier)
            or identifier in seen
        ):
            raise ValueError("图片编号需以字母开头且不能重复")
        if not isinstance(data, str) or len(data) > MAX_IMAGE_BYTES * 4 // 3 + 100:
            raise ValueError("单张图片不能超过 256 KB")
        matched = _DATA_URI_RE.fullmatch(data)
        if not matched:
            raise ValueError("只支持本地 PNG 或 JPEG 图片")
        try:
            raw = base64.b64decode(matched[2], validate=True)
            if len(raw) > MAX_IMAGE_BYTES:
                raise ValueError("单张图片不能超过 256 KB")
            with Image.open(io.BytesIO(raw)) as check:
                if check.format != {"png": "PNG", "jpeg": "JPEG"}[matched[1]]:
                    raise ValueError("图片实际格式与声明不一致")
                if (
                    min(check.size) <= 0
                    or max(check.size) > 2048
                    or check.width * check.height > 4_000_000
                ):
                    raise ValueError(
                        "图片尺寸应不超过 2048 像素，且总像素不超过 400 万"
                    )
                check.verify()
            with Image.open(io.BytesIO(raw)) as source:
                transposed = ImageOps.exif_transpose(source)
                plain = None
                try:
                    plain = transposed.convert(
                        "RGBA" if matched[1] == "png" else "RGB"
                    )
                    output = io.BytesIO()
                    plain.save(
                        output,
                        format="PNG" if matched[1] == "png" else "JPEG",
                        **({"quality": 95} if matched[1] == "jpeg" else {}),
                    )
                    encoded = output.getvalue()
                    width, height = plain.size
                finally:
                    if plain is not None and plain is not transposed and plain is not source:
                        plain.close()
                    if transposed is not source:
                        transposed.close()
        except (
            UnidentifiedImageError,
            OSError,
            SyntaxError,
            base64.binascii.Error,
            Image.DecompressionBombError,
        ) as exc:
            raise ValueError("图片无法完整解码，请重新选择 PNG 或 JPEG") from exc
        if len(encoded) > MAX_IMAGE_BYTES:
            raise ValueError("图片标准化后超过 256 KB，请先缩小尺寸")
        total += len(encoded)
        if total > MAX_IMAGES_BYTES:
            raise ValueError("一个设计内的图片总量不能超过 2 MB")
        seen.add(identifier)
        images.append(
            {
                "id": identifier,
                "name": str(image.get("name", identifier))[:120],
                "mime": "image/" + matched[1],
                "width": width,
                "height": height,
                "data": "data:image/"
                + matched[1]
                + ";base64,"
                + base64.b64encode(encoded).decode("ascii"),
            }
        )
    return images


def stamp():
    return datetime.now(timezone.utc).isoformat()


_SURVEY_SYSTEM_COLUMNS = frozenset({
    "participant_id", "receipt_id", "collection_status", "duration_ms",
    "design_id", "design_version",
})


def check_survey_ids(items: list[dict]) -> None:
    conflicts = [
        str(item["id"]) for item in items
        if str(item["id"]).casefold() in _SURVEY_SYSTEM_COLUMNS
    ]
    if conflicts:
        raise ValueError(
            "问卷题号与回收系统字段冲突：" + "、".join(conflicts)
            + "。请改用 Q1 等题号后另存新版本。旧作答请保留原文件，核对题号映射后再处理。"
        )


def clean_design(value: dict) -> dict:
    if not isinstance(value, dict):
        raise ValueError("研究设计应为对象")  # noqa: TRY004 - Request validation uses the shared 400 handler.
    d = value
    kind = d.get("kind", "survey")
    if kind not in {"survey", "experiment"}:
        raise ValueError("请选择问卷或反应实验")
    if kind == "experiment" and d.get("engine") == "jspsych_v8":
        from .experiment.schema import clean_jspsych_design

        return clean_jspsych_design(copy.deepcopy(d))
    title = str(d.get("title", "")).strip()
    if not title or len(title) > 200:
        raise ValueError("请填写不超过 200 字的设计名称")
    result = {
        "id": uuid.uuid4().hex,
        "version": uuid.uuid4().hex,
        "kind": kind,
        "title": title,
        "instructions": str(d.get("instructions", "请根据真实情况完成任务。"))[:5000],
        "created_at": stamp(),
    }
    if kind == "survey":
        rows = d.get("items", [])
        if not isinstance(rows, list) or not 1 <= len(rows) <= 250:
            raise ValueError("问卷需包含 1 至 250 道题目")
        items, seen = [], set()
        for i, item in enumerate(rows):
            if not isinstance(item, dict):
                raise ValueError("题目格式无效")  # noqa: TRY004 - Request validation uses the shared 400 handler.
            key = str(item.get("id", f"Q{i + 1}"))
            text = str(item.get("text", "")).strip()
            lo, hi = item.get("min", 1), item.get("max", 5)
            if not _ITEM_ID_RE.fullmatch(key) or key in seen:
                raise ValueError("题号需以字母开头，且不得重复")
            if not text or len(text) > 2000:
                raise ValueError("题干不能为空且需在 2000 字以内")
            if type(lo) is not int or type(hi) is not int or not 0 <= lo < hi <= 10:
                raise ValueError("量尺上下界需为 0 至 10 的整数")
            seen.add(key)
            items.append(
                {
                    "id": key,
                    "text": text,
                    "min": lo,
                    "max": hi,
                    "reverse": bool(item.get("reverse", False)),
                    "dimension": str(item.get("dimension", "总分"))[:80],
                }
            )
        check_survey_ids(items)
        result["items"] = items
    else:
        trials = d.get("trials", [])
        if not isinstance(trials, list) or not 2 <= len(trials) <= 1000:
            raise ValueError("实验需包含 2 至 1000 个文字试次")
        timeout = d.get("timeout_ms", 3000)
        if type(timeout) is not int or not 300 <= timeout <= 60000:
            raise ValueError("试次超时需为 300 至 60000 毫秒")
        result["timeout_ms"] = timeout
        result["images"] = clean_images(d.get("images", []))
        image_ids = {image["id"] for image in result["images"]}
        assignment = d.get("assignment", {"mode": "within"})
        if (
            not isinstance(assignment, dict)
            or not isinstance(assignment.get("mode", "within"), str)
            or assignment.get("mode", "within")
            not in {"within", "participant", "fixed", "random"}
        ):
            raise ValueError("组别分配方式无效")
        mode, groups = assignment.get("mode", "within"), assignment.get("groups", [])
        if mode != "within":
            if (
                not isinstance(groups, list)
                or not 2 <= len(groups) <= 12
                or any(
                    not isinstance(g, str) or not g.strip() or len(g) > 60
                    for g in groups
                )
                or len(set(groups)) != len(groups)
            ):
                raise ValueError("被试间设计需填写 2 至 12 个不重复的组别")
            if mode == "fixed" and assignment.get("fixed_group") not in groups:
                raise ValueError("请选择研究者固定指定的组别")
            if mode == "random" and assignment.get("fixed_group") not in (None, ""):
                raise ValueError("随机分配不能同时固定指定组别")
        else:
            groups = []
        result["assignment"] = {
            "mode": mode,
            "groups": groups,
            "fixed_group": assignment.get("fixed_group") if mode == "fixed" else None,
        }
        if mode == "random":
            result["assignment"]["algorithm"] = "uint32-rejection-v1"
        result["trials"] = []
        for item in trials:
            if not isinstance(item, dict):
                raise ValueError("试次格式无效")  # noqa: TRY004 - Request validation uses the shared 400 handler.
            stimulus, condition = (
                str(item.get("stimulus", "")).strip(),
                str(item.get("condition", "条件一")),
            )
            key = str(item.get("key", "f")).lower()
            image_id, group = item.get("image_id") or None, item.get("group") or None
            if image_id is not None and (
                not isinstance(image_id, str) or image_id not in image_ids
            ):
                raise ValueError("试次引用的图片不存在")
            if group is not None and group not in groups:
                raise ValueError("试次的被试组别不在设计组别列表中")
            if (
                (not stimulus and not image_id)
                or len(stimulus) > 200
                or not condition
                or len(condition) > 100
                or key not in {"f", "j"}
            ):
                raise ValueError("请填写刺激和条件，正确按键仅支持 F 或 J")
            result["trials"].append(
                {
                    "stimulus": stimulus,
                    "condition": condition,
                    "key": key,
                    "practice": bool(item.get("practice", False)),
                    "image_id": image_id,
                    "group": group,
                }
            )
        if mode != "within" and any(
            not any(not t["group"] or t["group"] == group for t in result["trials"])
            for group in groups
        ):
            raise ValueError(
                "每个组别至少应包含一个适用试次；留空的试次组别表示各组共有"
            )
    return result


def export_page(pid: str, sid: str, design: dict) -> str:
    if design.get("kind") == "survey":
        check_survey_ids(design["items"])
    if design.get("engine") == "jspsych_v8":
        from .experiment.exporter import export_jspsych_offline_html

        return export_jspsych_offline_html(pid, sid, design)
    config = {"project_id": pid, "study_id": sid, "design": design}
    payload = (
        json.dumps(config, ensure_ascii=False)
        .replace("<", "\\u003c")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )
    template = (
        __import__("pathlib").Path(__file__).with_name("offline_page.html")
    ).read_text(encoding="utf-8")
    return template.replace("__CONFIG_JSON__", payload, 1).replace(
        "__TITLE_TEXT__", html.escape(design["title"]), 1
    )


def _assignment_fields(design, receipt):
    assignment = design.get("assignment", {"mode": "within"})
    mode = assignment.get("mode", "within")
    group = receipt.get("assigned_group")
    draw = receipt.get("assignment_draw")
    algorithm = receipt.get("assignment_algorithm")
    if mode == "within":
        if group not in (None, "") or receipt.get("assignment_method") not in (
            None,
            "",
            "within",
        ):
            raise ValueError("被试内设计不应包含被试间组别或其他分配方式")
        group = None
    else:
        if (
            receipt.get("assignment_method") != mode
            or group not in assignment["groups"]
        ):
            raise ValueError("结果文件的组别或分配方式与设计不一致")
        if mode == "fixed" and group != assignment["fixed_group"]:
            raise ValueError("结果组别与研究者固定指定的组别不一致")
    if mode == "random":
        count = len(assignment["groups"])
        limit = (2**32 // count) * count
        if (
            type(draw) is not int
            or not 0 <= draw < limit
            or algorithm != "uint32-rejection-v1"
        ):
            raise ValueError("随机分配缺少有效的抽取记录")
        if group != assignment["groups"][draw % count]:
            raise ValueError("随机抽取记录与实际组别不一致")
    elif draw is not None or algorithm not in (None, ""):
        raise ValueError("非随机设计不能带入随机分配记录")
    return {
        "assigned_group": group,
        "assignment_method": mode,
        "assignment_draw": draw,
        "assignment_algorithm": algorithm,
    }


def _legacy_observations(receipt, survey_item_ids):
    """Compare the stored observations, ignoring export-only timestamps and labels."""

    def timing(value):
        if type(value) in {int, float} and abs(value) <= 86400000:
            return float(value)
        return value

    duration = timing(receipt.get("duration_ms"))
    if survey_item_ids is not None:
        observations = receipt.get("answers")
        if isinstance(observations, dict):
            observations = {
                item: value for item, value in observations.items()
                if value is not None or item not in survey_item_ids
            }
    else:
        observations = receipt.get("trials")
        if isinstance(observations, list):
            observations = [
                [trial.get("index"), trial.get("response"), timing(trial.get("rt_ms"))]
                if isinstance(trial, dict) else trial
                for trial in observations
            ]
    return json.dumps([receipt.get("status"), duration, observations], sort_keys=True)


def receipt_frame(
    project: dict, sid: str, receipts: list[dict]
) -> tuple[pd.DataFrame, list[dict], dict]:
    study = next((s for s in project["studies"] if s["id"] == sid), None)
    if study is None:
        raise ValueError("研究不存在")
    if not isinstance(receipts, list) or not 1 <= len(receipts) <= 500:
        raise ValueError("每批需导入 1 至 500 个结果文件")
    schemas = {
        r.get("schema") for r in receipts if isinstance(r, dict) and r.get("schema")
    }
    if "psy-local-v2" in schemas:
        if len(schemas) > 1:
            raise ValueError("不同协议版本的结果文件请分别导入，勿混用旧版与 jsPsych 结果")
        from .experiment.receipts import verify_v2_receipts

        return verify_v2_receipts(project, sid, receipts)
    existing = set(project.get("collection_receipts", []))
    registry = project.get("collection_versions", {})
    rows, accepted, duplicate, interrupted = [], [], 0, 0
    batch_identities = {}
    batch_revisions = {}
    source_design = None

    def latest_first(record):
        revision = record.get("record_revision", 1) if isinstance(record, dict) else 0
        return revision if type(revision) is int else 0

    for receipt in sorted(receipts, key=latest_first, reverse=True):
        if not isinstance(receipt, dict) or receipt.get("schema") != "psy-local-v1":
            raise ValueError("结果文件格式不受支持")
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
        if design is None:
            raise ValueError("找不到结果对应的设计版本")
        if source_design and source_design != (did, version):
            raise ValueError("不同设计版本请分别导入，以便核对量尺与试次")
        if not source_design and design["kind"] == "survey":
            check_survey_ids(design["items"])
            survey_item_ids = {i["id"] for i in design["items"]}
        source_design = (did, version)
        rid, participant = receipt.get("receipt_id"), receipt.get("participant_id")
        if not isinstance(rid, str) or not _RECEIPT_ID_RE.fullmatch(rid):
            raise ValueError("结果缺少有效作答编号")
        # Bundled surveys share the exact jsPsych ID, including its leading zeros.
        participant_re = (
            _PARTICIPANT_SURVEY_RE if design["kind"] == "survey" else _PARTICIPANT_EXP_RE
        )
        if not isinstance(participant, str) or not participant_re.fullmatch(participant):
            raise ValueError("结果缺少有效匿名参与者编号")
        assignment_fields = (
            _assignment_fields(design, receipt)
            if design["kind"] == "experiment"
            else {}
        )
        identity = (participant, tuple(assignment_fields.items()))
        record_revision = receipt.get("record_revision", 1)
        if type(record_revision) is not int or not 1 <= record_revision <= 100000:
            raise ValueError("作答记录修订号无效")
        revision_key = (rid, record_revision)
        if rid in batch_identities:
            if batch_identities[rid] != identity:
                raise ValueError("同一作答编号的参与者或分组记录不一致")
            same_revision = batch_revisions.setdefault(revision_key, receipt)
            if same_revision is not receipt:
                item_ids = survey_item_ids if design["kind"] == "survey" else None
                if _legacy_observations(same_revision, item_ids) != _legacy_observations(
                    receipt, item_ids
                ):
                    raise ValueError("同一作答编号的相同修订号存在内容冲突，请核对原文件。")
            duplicate += 1
            continue
        batch_identities[rid] = identity
        batch_revisions[revision_key] = receipt
        prior = registry.get(rid)
        if prior and (
            prior.get("participant_id") != participant
            or any(
                prior.get(key, value) != value
                for key, value in (
                    ("study_id", sid),
                    ("design_id", did),
                    ("design_version", version),
                )
            )
        ):
            raise ValueError("同一作答编号的匿名参与者或研究版本不一致")
        if prior and any(
            prior.get(key, value) != value for key, value in assignment_fields.items()
        ):
            raise ValueError("同一作答记录不能更换组别、分配方式或随机抽取记录")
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
            type(duration) not in {int, float}
            or not math.isfinite(duration)
            or not 0 <= duration <= 86400000
        ):
            raise ValueError("作答时长无效")
        base = {
            "participant_id": participant,
            "receipt_id": rid,
            "collection_status": status,
            "duration_ms": duration,
            "design_id": did,
            "design_version": version,
        }
        if design["kind"] == "survey":
            answers = receipt.get("answers")
            if not isinstance(answers, dict) or set(answers) - survey_item_ids:
                raise ValueError("问卷答案包含未知题号")
            for item in design["items"]:
                answer = answers.get(item["id"])
                if answer is not None and (
                    type(answer) is not int or not item["min"] <= answer <= item["max"]
                ):
                    raise ValueError(f"题目 {item['id']} 的答案超出量尺")
                if status == "completed" and answer is None:
                    raise ValueError("完成的问卷含未作答题目")
                base[item["id"]] = answer
            rows.append(base)
        else:
            assigned_group = assignment_fields["assigned_group"]
            base.update(assignment_fields)
            applicable = [
                t
                for t in design["trials"]
                if not t.get("group") or t["group"] == assigned_group
            ]
            records = receipt.get("trials")
            if not isinstance(records, list) or len(records) > len(applicable):
                raise ValueError("实验试次记录无效")
            if status == "completed" and len(records) != len(applicable):
                raise ValueError("完成的实验缺少试次")
            if not records:
                raise ValueError("实验尚无有效试次记录")
            for n, trial in enumerate(records):
                expected = applicable[n]
                if not isinstance(trial, dict) or trial.get("index") != n:
                    raise ValueError("实验试次顺序不一致")
                response, rt = trial.get("response"), trial.get("rt_ms")
                if (
                    response not in (None, "f", "j")
                    or type(rt) not in {int, float}
                    or not math.isfinite(rt)
                    or not 0 <= rt <= design["timeout_ms"] + 250
                ):
                    raise ValueError("实验按键或反应时无效")
                if response is None and rt < design["timeout_ms"] - 1:
                    raise ValueError("未反应试次的超时时长不一致")
                rows.append(
                    {
                        **base,
                        "trial_index": n,
                        "condition": expected["condition"],
                        "stimulus": expected["stimulus"],
                        "image_id": expected.get("image_id"),
                        "stimulus_type": "image"
                        if expected.get("image_id")
                        else "text",
                        "practice": expected["practice"],
                        "response": response,
                        "rt_ms": rt,
                        "correct": response == expected["key"],
                        "timed_out": response is None,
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
                "assigned_group": base.get("assigned_group"),
                **assignment_fields,
            }
        )
    summary = {
        "accepted": len(accepted),
        "duplicates": duplicate,
        "interrupted": interrupted,
        "rows": len(rows),
        "design_id": source_design[0] if source_design else None,
        "design_version": source_design[1] if source_design else None,
    }
    import pandas as pd

    return pd.DataFrame(rows), accepted, summary

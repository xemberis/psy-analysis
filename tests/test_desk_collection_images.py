import base64
import io
import json
import re

import pytest
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from src.desk import offline
from src.desk.offline import clean_design, clean_images, export_page, receipt_frame


def material(fmt="PNG", size=(12, 12), identifier="face1"):
    image = Image.new("RGB", size, (10, 70, 60))
    output = io.BytesIO()
    metadata = PngInfo()
    metadata.add_text("private_description", "researcher@example.org")
    image.save(output, format=fmt, **({"pnginfo": metadata} if fmt == "PNG" else {}))
    return {
        "id": identifier,
        "name": "本地图片",
        "data": "data:image/"
        + ("png" if fmt == "PNG" else "jpeg")
        + ";base64,"
        + base64.b64encode(output.getvalue()).decode(),
    }


def design(mode="participant"):
    return clean_design(
        {
            "kind": "experiment",
            "title": "图片分组任务",
            "images": [material()],
            "timeout_ms": 500,
            "assignment": {
                "mode": mode,
                "groups": ["实验组", "控制组"],
                "fixed_group": "控制组",
            },
            "trials": [
                {"condition": "练习", "stimulus": "准备", "key": "f", "practice": True},
                {
                    "condition": "图片",
                    "stimulus": "",
                    "image_id": "face1",
                    "key": "f",
                    "group": "实验组",
                },
                {
                    "condition": "文字",
                    "stimulus": "中性文字",
                    "key": "j",
                    "group": "控制组",
                },
            ],
        }
    )


def collection(d, group="实验组"):
    p = {"id": "project1", "studies": [{"id": "study1", "designs": [d]}]}
    r = {
        "schema": "psy-local-v1",
        "project_id": "project1",
        "study_id": "study1",
        "design_id": d["id"],
        "design_version": d["version"],
        "participant_id": "participant-001",
        "receipt_id": "receipt-001",
        "duration_ms": 1000,
        "status": "completed",
        "assigned_group": group,
        "assignment_method": d["assignment"]["mode"],
        "trials": [
            {"index": 0, "response": "f", "rt_ms": 130},
            {"index": 1, "response": "f", "rt_ms": 200},
        ],
    }
    return p, r


@pytest.mark.parametrize("fmt", ["PNG", "JPEG"])
def test_images_decoded_reencoded_and_metadata_removed(fmt):
    item = clean_images([material(fmt)])[0]
    raw = base64.b64decode(item["data"].split(",", 1)[1])
    with Image.open(io.BytesIO(raw)) as image:
        assert image.format == fmt and image.size == (12, 12)
        assert "private_description" not in image.info
    assert b"researcher@example.org" not in raw


@pytest.mark.parametrize(
    "image",
    [
        {"id": "bad", "data": "https://example.org/image.png"},
        {"id": "bad", "data": "data:image/svg+xml;base64,PHN2Zz4="},
        {"id": "bad", "data": "data:image/png;base64,ZmFrZQ=="},
        {"id": "bad", "data": "data:image/png;base64," + "a" * 350000},
        {"id": "bad", "data": material()["data"].replace("image/png", "image/jpeg")},
        material(size=(2049, 1)),
    ],
)
def test_unsafe_or_large_images_rejected(image):
    with pytest.raises(ValueError):
        clean_images([image])


def test_total_image_limit(monkeypatch):
    one = clean_images([material()])[0]
    size = len(base64.b64decode(one["data"].split(",")[1]))
    monkeypatch.setattr(offline, "MAX_IMAGES_BYTES", size + 1)
    with pytest.raises(ValueError, match="总量"):
        clean_images([material(identifier="one"), material(identifier="two")])


def test_participant_group_filters_trials_and_records_actual_image():
    d = design()
    p, r = collection(d)
    frame, accepted, _ = receipt_frame(p, "study1", [r])
    assert frame["assigned_group"].tolist() == ["实验组", "实验组"]
    assert frame["assignment_method"].tolist() == ["participant", "participant"]
    assert frame["stimulus_type"].tolist() == ["text", "image"]
    assert frame.iloc[1]["image_id"] == "face1"
    assert frame["condition"].tolist() == ["练习", "图片"]
    assert accepted[0]["assigned_group"] == "实验组"
    p, r = collection(d, "控制组")
    frame, _, _ = receipt_frame(p, "study1", [r])
    assert frame["condition"].tolist() == ["练习", "文字"]
    assert "中性文字" in frame["stimulus"].tolist()


def test_fixed_group_and_method_cannot_be_changed():
    d = design("fixed")
    p, r = collection(d)
    with pytest.raises(ValueError, match="固定指定"):
        receipt_frame(p, "study1", [r])
    r["assigned_group"] = "控制组"
    assert len(receipt_frame(p, "study1", [r])[0]) == 2
    r["assignment_method"] = "random"
    with pytest.raises(ValueError, match="分配方式"):
        receipt_frame(p, "study1", [r])


def test_offline_image_embedded_and_group_provenance_present():
    d = design()
    page = export_page("project1", "study1", d)
    config = json.loads(
        re.search(
            r'id="study-config" type="application/json">(.*?)</script>', page, re.S
        ).group(1)
    )
    assert config["design"]["images"][0]["data"].startswith("data:image/png;base64,")
    assert config["design"]["assignment"]["mode"] == "participant"
    assert "不属于随机分配" in page
    assert "https://" not in page

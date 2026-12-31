"""Regression tests for jsPsych 8 route hardening and Excel numeric key parsing."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.desk.api import create_app
from src.desk.experiment.stimuli import parse_stimulus_upload


def test_parse_stimulus_upload_handles_float_numeric_keys_and_blanks():
    """Pandas parses mixed numeric keys + empty cells as float64 (1.0, 2.0, NaN)."""
    csv_bytes = (
        "word,condition,correct_key\n"
        "红,一致,1\n"
        "蓝,不一致,2\n"
        "绿,一致,\n"
    ).encode("utf-8")
    parsed = parse_stimulus_upload(csv_bytes, "stimuli.csv", "stroop")
    assert parsed["count"] == 3
    assert parsed["stimuli"][0]["correct_key"] == "1"
    assert parsed["stimuli"][1]["correct_key"] == "2"
    assert "correct_key" not in parsed["stimuli"][2]


def test_bundle_design_rejected_by_experiment_only_endpoints(tmp_path):
    """Saved bundle shares engine='jspsych_v8' but kind='bundle' and must not be treated as an experiment."""
    origin = "http://127.0.0.1:8766"
    app = create_app(tmp_path / "desk", origin=origin, ticket="audit")
    with TestClient(app, base_url=origin) as client:
        client.headers.update({"Origin": origin, "X-Psy-Client": "desktop"})
        client.post("/v1/session", headers={"X-Psy-Ticket": "audit"}, json={}).raise_for_status()
        proj = client.post("/v1/projects", json={"name": "Hardening"}).json()
        pid = proj["id"]
        sid = proj["active_study_id"]
        rev = proj["revision"]
        base = f"/v1/projects/{pid}/studies/{sid}"

        # Create a survey design
        r_survey = client.post(
            f"{base}/designs",
            json={
                "revision": rev,
                "design": {
                    "kind": "survey",
                    "title": "前测问卷",
                    "items": [{"id": "q1", "text": "状态", "scale": 5}],
                },
            },
        )
        assert r_survey.status_code == 200, r_survey.text
        proj = r_survey.json()
        rev = proj["revision"]
        survey_id = proj["studies"][0]["designs"][-1]["id"]

        # Create a jsPsych experiment design
        r_exp = client.post(
            f"{base}/designs",
            json={
                "revision": rev,
                "design": {
                    "kind": "experiment",
                    "engine": "jspsych_v8",
                    "paradigm": "stroop",
                    "title": "Stroop",
                },
            },
        )
        assert r_exp.status_code == 200, r_exp.text
        proj = r_exp.json()
        rev = proj["revision"]
        exp_id = proj["studies"][0]["designs"][-1]["id"]

        # Create a session bundle linking survey + experiment
        r_bundle = client.post(
            f"{base}/bundles",
            json={
                "revision": rev,
                "title": "连测包",
                "survey_design_id": survey_id,
                "experiment_design_id": exp_id,
            },
        )
        assert r_bundle.status_code == 200, r_bundle.text
        proj = r_bundle.json()
        rev = proj["revision"]
        bundle_id = proj["studies"][0]["designs"][-1]["id"]

        # Experiment-only endpoints must reject bundle_id cleanly with 4xx (not 200/500).
        r_zip = client.get(f"{base}/designs/{bundle_id}/jspsych-project")
        assert 400 <= r_zip.status_code < 500

        r_pilot = client.post(
            f"{base}/designs/{bundle_id}/pilot-receipt",
            json={"receipt": {"design_id": bundle_id}},
        )
        assert 400 <= r_pilot.status_code < 500

        r_dry = client.post(
            f"{base}/designs/{bundle_id}/synthetic-dryrun",
            json={"revision": rev, "n_participants": 4},
        )
        assert 400 <= r_dry.status_code < 500

        # Valid experiment ZIP download succeeds with sanitized Content-Disposition header.
        r_ok_zip = client.get(f"{base}/designs/{exp_id}/jspsych-project")
        assert r_ok_zip.status_code == 200
        cd = r_ok_zip.headers.get("content-disposition", "")
        assert cd.startswith('attachment; filename="jspsych-project-')
        assert cd.endswith('.zip"')

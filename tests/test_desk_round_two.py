"""Cross-cutting contracts between legacy settings, contribution modules and the service."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.analysis.method_catalog import canonical_id_map
from src.desk.api import create_app
from src.desk.engine import analyze, catalog, compatibility
from src.desk.migration import upgrade_plan
from src.desk.service import _levels


def test_saved_plan_and_default_language_do_not_start_legacy_ui_or_tokenizer():
    # Collection imports Streamlit and jieba in the pytest process. Start with
    # the same clean module state as a Windows worker.
    script = """
import sys
from config.settings import get_output_language
from src.parser.intent_resolver import AnalysisPlan
from src.utils.i18n import t
assert AnalysisPlan('pearson').test_type == 'pearson'
assert get_output_language() == 'zh' and t('descriptive') == '描述性统计'
assert 'streamlit' not in sys.modules and 'jieba' not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-B", "-X", "utf8", "-c", script],
        cwd=Path(__file__).resolve().parents[1],
        timeout=45,
        check=True,
    )


def test_each_legacy_name_has_a_concrete_workbench_route():
    routes = compatibility()
    assert set(routes) == set(canonical_id_map())
    entries = catalog()
    ids = {x["id"] for x in entries}
    assert len(ids) == len(entries)
    # 这两项是工作台原生方法，历史目录中没有旧名称需要迁移。
    native_only = {"sdt", "two_way_rm_anova"}
    assert native_only <= ids
    assert native_only.isdisjoint(canonical_id_map())
    assert set(routes.values()) == (ids - native_only) | {"item_review"}
    assert routes["ai_item_review"] == "item_review"
    assert routes["mgcfa"] == "measurement_invariance"
    for m in entries:
        fields = m["fields"]
        assert len({field["key"] for field in fields}) == len(fields)
        for field in fields:
            assert field["type"] in ("number", "json", "select")
            if field["type"] == "select":
                assert str(field["default"]) in [
                    str(c["value"]) for c in field["choices"]
                ]


def test_migrate_original_predictor_order_and_model_settings():
    spec = {
        "test_type": "multiple_regression",
        "dependent_vars": ["y"],
        "independent_vars": ["x", "z"],
    }
    out = upgrade_plan(spec)
    assert out["method"] == "regression" and out["variables"] == ["y", "x", "z"]
    assert out["groups"] == [] and out["legacy"] == spec
    out = upgrade_plan(
        {
            **spec,
            "test_type": "mediation",
            "bootstrap_seed": 21,
            "n_bootstrap": 500,
            "confidence_level": 0.90,
        }
    )
    assert out["variables"] == ["x", "z", "y"]
    assert out["options"] == {"seed": 21, "n_bootstrap": 500, "confidence": 0.9}
    out = upgrade_plan(
        {
            **spec,
            "test_type": "ri_clpm",
            "independent_vars": ["x1", "x2", "x3"],
            "dependent_vars": ["y1", "y2", "y3"],
        }
    )
    assert out["options"]["random_intercept"] is True
    assert out["variables"] == ["x1", "x2", "x3", "y1", "y2", "y3"]
    out = upgrade_plan(
        dict(
            test_type="independent_t_test", dependent_vars=["score"], grouping_var="arm"
        )
    )
    assert out["groups"] == ["arm"] and out["variables"] == ["score"]


def test_consistent_signed_comparisons_and_no_implicit_reference_in_auto():
    df = pd.DataFrame({"group": ["A"] * 3 + ["B"] * 3, "x": range(1, 7)})
    spec = dict(
        method="known_groups_validity", variables=["x"], groups=["group"], options={}
    )
    for frame in [df, df.iloc[::-1].reset_index(drop=True)]:
        result = analyze(frame, spec)
        assert result["statistics"]["effect_size"] == pytest.approx(-3)
        assert result["settings"]["group_order"] == ["A", "B"]
    for method in ["multinomial_logistic", "logistic"]:
        plan = dict(method=method, variables=["group", "x"], groups=[])
        with pytest.raises(ValueError, match="参照类别"):
            _levels(df, plan)
        plan["options"] = dict(reference_category="A")
        assert _levels(df, plan) == _levels(df.iloc[::-1], plan)


def test_question_review_is_bound_to_questionnaire_and_never_includes_answers(tmp_path):
    origin = "http://127.0.0.1:8457"
    with TestClient(
        create_app(tmp_path, origin=origin, ticket="local"),
        base_url=origin,
        headers={"X-Psy-Client": "desktop"},
    ) as c:
        assert c.post(
            "/v1/session", headers={"X-Psy-Ticket": "local"}, json={}
        ).is_success
        assert (
            c.get("/v1/methods/compatibility").json()["mgcfa"]
            == "measurement_invariance"
        )
        p = c.post("/v1/demo", json={}).json()
        study = "/v1/projects/" + p["id"] + "/studies/" + p["active_study_id"]
        items = [
            dict(id=f"Q{i}", text="我总是不能不紧张", min=1, max=7, dimension="压力")
            for i in [1, 2]
        ]
        p = c.post(
            study + "/designs",
            json=dict(
                revision=p["revision"],
                design=dict(title="量表", kind="survey", items=items),
            ),
        ).json()
        design = p["studies"][0]["designs"][0]
        args = dict(design_id=design["id"], construct="压力", role="measurement")
        base = study + "/item-review"
        report = c.post(base + "/preview", json=args).json()
        assert "S001" not in report["prompt"] and "睡眠时长" not in report["prompt"]
        assert len(report["rows"][1]["flags"]) == 3
        args.update(
            revision=p["revision"], fingerprint=report["fingerprint"], source="合成评阅"
        )
        ratings = dict(
            fingerprint=report["fingerprint"],
            role="measurement",
            items=[
                dict(item_idx=1, relevance=3),
                dict(item_idx=2, relevance=2, suggestion="改写"),
            ],
        )
        for bad in [
            dict(fingerprint="wrong"),
            dict(role="applied"),
            dict(items=ratings["items"][:1]),
            dict(items=ratings["items"] * 2),
        ]:
            assert (
                c.post(base, json={**args, "ratings": {**ratings, **bad}}).status_code
                == 422
            )
        saved = c.post(base, json={**args, "ratings": ratings})
        assert saved.is_success, saved.text[:200]
        record = saved.json()["studies"][0]["item_reviews"][0]
        assert (
            record["rows"][1]["suggestion"] == "改写" and record["source"] == "合成评阅"
        )
        assert not saved.json()["studies"][1].get("item_reviews")


def test_two_factor_repeated_and_scale_estimators_on_known_structure():
    """Balanced orthogonal sums of squares and a two-factor synthetic scale."""
    import numpy as np

    gen = np.random.default_rng(711)
    u, v = gen.normal(size=(2, 120))
    data = pd.DataFrame(
        {
            f"x{i}": (u if i < 3 else v) + gen.normal(scale=0.4, size=120)
            for i in range(6)
        }
    )
    items = list(data)
    data["a"] = ["low", "high"] * 60
    data["b"] = ["yes", "yes", "no", "no"] * 30
    data["y"] = 2 * (data.a == "high") + 1 * (data.b == "yes") + data.x0

    def run(method, variables, groups=None):
        result = analyze(
            data,
            {
                "method": method,
                "variables": variables,
                "groups": groups or [],
                "options": {},
            },
        )
        assert result["n"] == 120
        return result

    design = run("two_way_anova", ["y"], ["a", "b"])
    ss_a = 60 * ((data.groupby("a")["y"].mean() - data.y.mean()) ** 2).sum()
    residual = data.y - data.groupby(["a", "b"])["y"].transform("mean")
    expected = ss_a / (residual.dot(residual) / 116)
    table = design["tables"][0]
    assert table["rows"][0][table["columns"].index("F")] == pytest.approx(expected)
    wide = data[items[:3]].to_numpy()
    time_ss = 120 * np.square(wide.mean(axis=0) - wide.mean()).sum()
    centered = wide - wide.mean(axis=1, keepdims=True) - wide.mean(axis=0) + wide.mean()
    repeated = run("repeated_anova", items[:3])["tables"][0]
    assert repeated["rows"][0][repeated["columns"].index("F")] == pytest.approx(
        time_ss * 119 / np.square(centered).sum(), abs=0.00051
    )
    half_r = np.corrcoef(data[items[::2]].sum(axis=1), data[items[1::2]].sum(axis=1))[
        0, 1
    ]
    assert run("split_half", items)["statistics"]["estimate"] == pytest.approx(
        2 * half_r / (1 + half_r)
    )
    factors = run("efa", items)
    table = next(t for t in factors["tables"] if t["title"] == "因素载荷")
    loads = np.abs(np.array([r[1:] for r in table["rows"]], dtype=float))
    assert loads.shape == (6, 2) and np.all(loads.max(axis=1) > 0.7)
    labels = loads.argmax(axis=1)
    assert len(set(labels[:3])) == len(set(labels[3:])) == 1
    assert labels[0] != labels[3]

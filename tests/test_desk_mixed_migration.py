"""Legacy split-plot plans retain roles and equivalent recomputation."""

import copy
import json

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.desk.engine import analyze, catalog
from src.desk.migration import upgrade_plan


def samples():
    wide = pd.DataFrame(
        {
            "id": [f"anonymous-{i}" for i in range(12)],
            "group": ["A"] * 6 + ["B"] * 6,
            "pre": [5, 7, 4, 6, 8, 9, 4, 6, 5, 8, 7, 9],
            "post": [6, 9, 7, 8, 11, 10, 8, 9, 9, 12, 12, 13],
        }
    )
    return wide, wide.melt(id_vars=["id", "group"], var_name="time", value_name="score")


def interaction_f():
    a, b = np.array([1, 2, 3, 2, 3, 1], float), np.array([4, 3, 4, 4, 5, 4], float)
    residual = ((a - a.mean()) ** 2).sum() + ((b - b.mean()) ** 2).sum()
    return (b.mean() - a.mean()) ** 2 / ((residual / 10) * (1 / 6 + 1 / 6))


def test_legacy_wide_and_long_roles_preserved_without_touching_source():
    wide = {
        "test_type": "mixed_anova",
        "dependent_vars": ["pre", "post"],
        "independent_vars": ["group"],
        "confidence_level": 0.95,
        "missing_strategy": "listwise",
    }
    long = {
        "test_type": "mixed_anova",
        "dependent_vars": ["score"],
        "independent_vars": ["group", "time"],
        "grouping_var": "id",
        "confidence_level": 0.95,
        "missing_strategy": "listwise",
    }
    originals = copy.deepcopy([wide, long])
    w, l = upgrade_plan(wide), upgrade_plan(long)
    assert w["variables"] == ["pre", "post"] and w["groups"] == ["group"]
    assert w["options"]["data_layout"] == "wide"
    assert l["variables"] == ["score"] and l["groups"] == ["time", "group"]
    assert l["options"]["subject"] == "id" and l["options"]["data_layout"] == "long"
    assert [wide, long] == originals
    assert w["legacy"] == wide and l["legacy"] == long


def test_migrated_layouts_match_independent_change_score_interaction():
    wide, long = samples()
    before = [wide.copy(deep=True), long.copy(deep=True)]
    wp = upgrade_plan(
        {
            "test_type": "mixed_anova",
            "dependent_vars": ["pre", "post"],
            "independent_vars": ["group"],
        }
    )
    lp = upgrade_plan(
        {
            "test_type": "mixed_anova",
            "dependent_vars": ["score"],
            "independent_vars": ["group", "time"],
            "grouping_var": "id",
        }
    )
    participant_means = wide[["pre", "post"]].mean(axis=1)
    between = stats.ttest_ind(
        participant_means[wide["group"] == "A"],
        participant_means[wide["group"] == "B"],
        equal_var=True,
    )
    for result in [analyze(wide, wp), analyze(long, lp)]:
        effect = next(v for k, v in result["statistics"].items() if "×" in k)
        assert result["n"] == 12
        assert effect["F"] == pytest.approx(interaction_f(), rel=1e-12)
        assert effect["p"] == pytest.approx(
            stats.f.sf(interaction_f(), 1, 10), rel=1e-12
        )
        assert result["statistics"]["group"]["F"] == pytest.approx(
            between.statistic**2, rel=1e-12
        )
        within = next(
            v for k, v in result["statistics"].items() if k != "group" and "×" not in k
        )
        # Balanced design: mean change 3, within-group residual SS 6, 10 df.
        assert within["F"] == pytest.approx(12 * 3**2 / (6 / 10), rel=1e-12)
        assert "anonymous-" not in json.dumps(result)
        json.dumps(result, allow_nan=False)
    for current, original in zip([wide, long], before):
        pd.testing.assert_frame_equal(current, original)


def test_mixed_catalog_describes_both_selection_layouts():
    entry = next(m for m in catalog() if m["id"] == "mixed_anova")
    fields = {f["key"]: f for f in entry["fields"]}
    assert {c["value"] for c in fields["data_layout"]["choices"]} == {
        "auto",
        "wide",
        "long",
    }
    assert entry["layouts"]["wide"]["group_count"] == 1
    assert entry["layouts"]["long"]["group_count"] == 2
    assert not fields["subject"].get("required")


@pytest.mark.parametrize("grouping", ["group", "id"])
def test_wide_legacy_grouping_field_does_not_replace_between_factor(grouping):
    plan = upgrade_plan(
        {
            "test_type": "mixed_anova",
            "dependent_vars": ["pre", "post"],
            "independent_vars": ["group"],
            "grouping_var": grouping,
        }
    )
    assert plan["groups"] == ["group"]
    assert plan["options"].get("subject") == ("id" if grouping == "id" else None)
    wide, _ = samples()
    assert analyze(wide, plan)["n"] == 12


@pytest.mark.parametrize(
    "options,variables,groups",
    [
        ({"data_layout": "long"}, ["score"], ["time", "group"]),
        ({"data_layout": "wide"}, ["score"], ["group"]),
        ({"data_layout": "other"}, ["score"], ["time", "group"]),
    ],
)
def test_ambiguous_or_inconsistent_roles_fail(options, variables, groups):
    _, long = samples()
    with pytest.raises(ValueError):
        analyze(
            long,
            {
                "method": "mixed_anova",
                "variables": variables,
                "groups": groups,
                "options": options,
            },
        )


def test_wide_subject_ids_are_optional_but_duplicates_are_not_pooled():
    wide, _ = samples()
    p = {
        "method": "mixed_anova",
        "variables": ["post", "pre"],
        "groups": ["group"],
        "options": {"data_layout": "wide", "subject": "id"},
    }
    out = analyze(wide, p)
    assert out["settings"]["within_order"] == ["post", "pre"]
    assert out["settings"]["data_layout"] == "wide"
    duplicate = pd.concat([wide, wide.iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError, match="一行"):
        analyze(duplicate, p)


@pytest.mark.parametrize(
    "layout,variables,groups",
    [
        ("wide", ["pre", "post"], ["time", "group"]),
        ("long", ["score"], ["group"]),
        ("long", ["pre", "post"], ["time", "group"]),
    ],
)
def test_service_selection_guard_rejects_roles_for_the_other_layout(
    layout, variables, groups
):
    from src.desk.service import _check_plan

    with pytest.raises(ValueError):
        _check_plan(
            {
                "method": "mixed_anova",
                "variables": variables,
                "groups": groups,
                "options": {"data_layout": layout, "subject": "id"},
            },
            ["pre", "post", "time", "score", "group", "id"],
        )


def test_migration_preserves_mean_imputation_confidence_seed_and_selected_bounds():
    wide, _ = samples()
    wide.loc[0, "post"] = np.nan
    source = {
        "test_type": "mixed_anova",
        "dependent_vars": ["pre", "post"],
        "independent_vars": ["group"],
        "missing_strategy": "mean_imputation",
        "confidence_level": 0.9,
        "n_bootstrap": 20,
        "bootstrap_seed": 17,
        "item_ranges": {"pre": [0, 20], "post": [0, 20], "unrelated": [1, 5]},
    }
    migrated = upgrade_plan(source)
    assert migrated["options"]["missing_strategy"] == "mean_imputation"
    assert migrated["options"]["confidence"] == 0.9
    assert migrated["options"]["seed"] == 17
    assert migrated["options"]["item_ranges"] == {"pre": [0, 20], "post": [0, 20]}
    out = analyze(wide, migrated)
    filled = wide.fillna({"post": wide["post"].mean()})
    ref = analyze(
        filled,
        {
            "method": "mixed_anova",
            "variables": ["pre", "post"],
            "groups": ["group"],
            "options": {},
        },
    )
    effect = out["statistics"]["测量条件 × group"]
    assert effect["F"] == pytest.approx(
        ref["statistics"]["测量条件 × group"]["F"], rel=1e-12
    )
    assert effect["bootstrap_valid"] == 20
    assert effect["eta_interval"][0] <= effect["eta_interval"][1]
    assert out["preprocessing"]["missing_details"]["imputed_cells"] == {"post": 1}
    assert out["statistics"] == analyze(wide, migrated)["statistics"]


@pytest.mark.parametrize("layout", ["wide", "long"])
def test_incomplete_subjects_are_consistent_between_layouts(layout):
    wide, long = samples()
    if layout == "wide":
        data = wide.copy()
        data.loc[0, "post"] = np.nan
        plan = {
            "method": "mixed_anova",
            "variables": ["pre", "post"],
            "groups": ["group"],
            "options": {"data_layout": "wide"},
        }
    else:
        data = long.copy()
        data.loc[(data["id"] == "anonymous-0") & (data["time"] == "post"), "score"] = (
            np.nan
        )
        plan = {
            "method": "mixed_anova",
            "variables": ["score"],
            "groups": ["time", "group"],
            "options": {"subject": "id", "data_layout": "long"},
        }
    result = analyze(data, plan)
    assert result["n"] == 11
    assert result["preprocessing"]["excluded"] == 1


@pytest.mark.parametrize("layout", ["wide", "long"])
def test_actual_legacy_copy_restores_raw_frame_and_queues_correct_layout(
    tmp_path, layout
):
    from src.desk.service import DeskService
    from src.utils.workspace_frame import pack_frame

    wide, long = samples()
    frame = wide if layout == "wide" else long
    old = {
        "test_type": "mixed_anova",
        "dependent_vars": ["pre", "post"] if layout == "wide" else ["score"],
        "independent_vars": ["group"] if layout == "wide" else ["group", "time"],
    }
    if layout == "long":
        old["grouping_var"] = "id"
    encoded, schema = pack_frame(frame)
    payload = json.dumps(
        {
            "_schema": "v3.5",
            "df_b64": encoded,
            "df_schema": schema,
            "plan": old,
            "analysis_output": {"test_type": "mixed_anova", "snapshot_id": "old-mixed"},
        }
    ).encode()
    svc = DeskService(tmp_path / "desk")
    try:
        project = svc.store.import_legacy(payload, "混合设计迁移")
        study = project["studies"][0]
        ds = study["datasets"][0]
        version = ds["versions"][0]
        record = next(r for r in study["runs"] if r.get("legacy_summary"))
        assert record["stale"] is True
        migrated = record["plan"]
        pd.testing.assert_frame_equal(
            svc.store.frame(project["id"], version["asset"]), frame
        )
        # Exercise the real service boundary and its group-count validation.
        queued = svc.run(
            project["id"],
            project["revision"],
            study["id"],
            ds["id"],
            version["id"],
            migrated,
            "new-mixed",
        )
        assert (
            queued["studies"][0]["runs"][-1]["plan"]["options"]["data_layout"] == layout
        )
        result = analyze(frame, migrated)
        assert result["n"] == 12
        assert study["legacy_workspace"]["plan"] == old
    finally:
        svc.close()

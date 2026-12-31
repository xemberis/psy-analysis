"""Desk entry, reporting convention, and the independent R download."""

import json
import os
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.linalg import hadamard

from src.desk.engine import analyze, generate_code
from src.desk.r_reference import export_csv

PLAN = {
    "method": "mixed_anova",
    "variables": ["score"],
    "groups": ["wave", "arm"],
    "options": {"subject": "编号"},
}


def design(threshold=False):
    h = hadamard(8)
    z = h[:, 1:5] * [1.0, 1.0, 1.0, 10.0 if threshold else 1.0] + 3 * h[:, 5:6]
    if threshold:
        # The inversion sets the uncorrected F(3,42) upper tail to .03.
        residual = z - z.mean(axis=1, keepdims=True)
        delta = np.sqrt(stats.f.isf(.03, 3, 42) * np.square(residual).sum() / 42 * 3 / 16)
        shift = np.array([-delta, 0., 0., delta])
        matrix = np.vstack([z + shift, z - shift])
    else:
        matrix = np.vstack([z, z + [-4., 0., 4., 8.]])
    frame = pd.DataFrame(matrix, columns=["M1", "M2", "M3", "M4"])
    frame["编号"] = ["01", "1", "NA"] + [f"synthetic{i}" for i in range(3, 16)]
    frame["arm"] = ["02"] * 8 + ["2"] * 8
    data = frame.melt(id_vars=["编号", "arm"], var_name="wave", value_name="score")
    data["private"] = np.nan
    return data


def test_desk_uses_residual_covariance_for_both_effects():
    result = analyze(design(), PLAN)
    assert result["n"] == 16 and result["preprocessing"]["rows_after"] == 64
    assert result["settings"]["group_order"] == ["02", "2"]
    base = result["statistics"]["arm"]
    assert base["p_gg"] is None and not base["adjusted"]
    interaction = result["statistics"]["wave × arm"]
    assert interaction["F"] == pytest.approx(280 / 3)
    assert interaction["partial_eta_squared"] == pytest.approx(20 / 23)
    assert not interaction["adjusted"]
    assert result["preprocessing"]["sphericity"]["eps_gg"] == pytest.approx(1)
    for name in ("wave", "wave × arm"):
        row = result["statistics"][name]
        assert row["eps_gg"] == pytest.approx(1)
        assert row["p_gg"] == pytest.approx(stats.f.sf(280 / 3, 3, 42), abs=1e-25)
        assert row["p"] == pytest.approx(row["p_gg"], abs=1e-25)
    assert len(result["tables"][2]["rows"]) == 4
    assert "synthetic" not in json.dumps(result, allow_nan=False)


def test_report_uses_the_corrected_interaction_before_followup():
    frame = design(True)
    result = analyze(frame, PLAN)
    row = result["statistics"]["wave × arm"]
    assert row["p_raw"] == pytest.approx(.03)
    assert row["adjusted"] and row["p"] == row["p_gg"] > .05
    assert row["p"] == pytest.approx(stats.f.sf(row["F"], row["df1"], row["df2"]))
    assert result["statistics"]["wave"]["eps_gg"] == row["eps_gg"]
    assert "GG 校正后" in result["summary"] and len(result["tables"]) == 2
    matrix = result["tables"][0]
    assert matrix["rows"][2][matrix["columns"].index("报告 p")] == row["p"]
    shuffled = analyze(frame.sample(frac=1, random_state=7), PLAN)
    assert shuffled["statistics"]["wave × arm"]["p"] == pytest.approx(row["p"])


def test_does_not_change_design_by_dropping_a_whole_group():
    d = design()
    bad = d.iloc[[0, 1]].copy()
    bad["编号"] = ["other1", "other2"]
    bad["arm"] = "excluded"
    with pytest.raises(ValueError, match="组别丢失"):
        analyze(pd.concat([d, bad], ignore_index=True), PLAN)
    with pytest.raises(ValueError, match="至少.*两名"):
        analyze(d.loc[(d.arm == "2") | (d["编号"] == "01")], PLAN)


@pytest.mark.parametrize("threshold", [True, False])
def test_replay_from_selected_columns_in_base_r(tmp_path, threshold):
    rscript = os.environ.get("PSY_RSCRIPT") or shutil.which("Rscript")
    if not rscript:
        pytest.skip("Independent R is not available")
    df = design(threshold)
    result = analyze(df, PLAN)
    payload = export_csv(df, PLAN)
    assert b"private" not in payload
    (tmp_path / "data.csv").write_bytes(payload)
    source = generate_code(PLAN, "r")
    assert "synthetic" not in source
    script = tmp_path / "check.R"
    script.write_text(source + """
stopifnot(identical(answer$groups,c("02","2")), all(answer$counts==8))
write.csv(answer$result, "actual.csv", row.names=FALSE)
cat(nrow(answer$pairs), file="pair-count")
""", encoding="utf8")
    proc = subprocess.run([rscript, "--vanilla", str(script)], cwd=tmp_path, capture_output=True,
                          timeout=30, env={**os.environ, "LANGUAGE": "en"})
    assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")[-900:]
    raw = pd.read_csv(tmp_path / "actual.csv")
    assert raw.term.tolist() == ["between", "within", "interaction"]
    for key, answer in zip(["arm", "wave", "wave × arm"], raw.itertuples(index=False)):
        actual = result["statistics"][key]
        for field, target in [
            ("F", answer.f), ("p_raw", answer.p), ("p", answer.report_p),
            ("df1", answer.report_df1), ("df2", answer.report_df2),
            ("partial_eta_squared", answer.eta),
        ]:
            assert actual[field] == pytest.approx(target, rel=1e-9, abs=1e-12)
    assert int((tmp_path / "pair-count").read_text()) == (0 if threshold else 4)


def test_reference_csv_and_unicode_names_work_in_ascii_locale(tmp_path):
    rscript = os.environ.get("PSY_RSCRIPT") or shutil.which("Rscript")
    if not rscript:
        pytest.skip("Independent R is not available")
    names = ['量表 "甲" (X)', "波次🐋"]
    plan = {"method": "pearson", "variables": names, "groups": [], "options": {}}
    data = pd.DataFrame({names[0]: [1., 2., 3., 4., 5.], names[1]: [2., 1., 4., 3., 5.]})
    (tmp_path / "data.csv").write_bytes(export_csv(data, plan))
    source = generate_code(plan, "r")
    script = tmp_path / "check.R"
    script.write_text(source + "\nstopifnot(abs(results[[1]]$estimate-.8)<1e-12)\n", encoding="utf8")
    env = {**os.environ, "LC_ALL": "C", "LANGUAGE": "en"}
    result = subprocess.run([rscript, "--vanilla", str(script)], cwd=tmp_path, env=env,
                            capture_output=True, timeout=15)
    assert result.returncode == 0, result.stderr.decode(errors="replace")[-600:]


@pytest.mark.parametrize("impute", [False, True], ids=["complete", "impute"])
def test_wide_mixed_replays_exported_design_and_paper(tmp_path, impute):
    import io
    import zipfile

    from src.desk.publication import export_file
    from tests.test_desk_categorical_reference import _run
    from tests.test_desk_experiment_statistics import manuscript

    frame = design(not impute).pivot(index=["编号", "arm"], columns="wave", values="score")
    frame = frame.reset_index().sort_values("arm", ascending=False, kind="stable")
    waves = ["M4", "M2", "M1", "M3"]
    options = {"data_layout": "wide"}
    if impute:
        options.update(subject="编号", missing_strategy="mean_imputation",
                       item_ranges={"M2": [-40, 40]}, n_bootstrap=12, seed=17,
                       confidence=.90)
        frame.loc[frame.index[0], "M2"] = 999
    else:
        frame.loc[len(frame)] = ["omit-me", "02", 1., 2., 3., None]
    plan = dict(method="mixed_anova", variables=waves, groups=["arm"], options=options)
    result = analyze(frame, plan)
    assert result["n"] == 16
    assert result["preprocessing"]["excluded"] == (0 if impute else 1)
    if impute:
        assert result["preprocessing"]["missing_details"]["imputed_cells"] == {"M2": 1}
    assert result["settings"]["within_order"] == waves
    assert result["settings"]["group_order"] == ["2", "02"]
    project = manuscript(plan, result)
    package = export_file(project, "zip")[0]
    with zipfile.ZipFile(io.BytesIO(package)) as exported:
        code = exported.read("code/analysis-1.R").decode()
        record = json.loads(exported.read("analysis-records.json"))[0]
    assert record["result"]["statistics"] == result["statistics"]
    assert code == generate_code(plan, "r")
    data = export_csv(frame, plan)
    assert ("编号".encode() in data) is impute
    _run(tmp_path, code, data, """
stopifnot(identical(answer$groups,c("2","02")), all(answer$counts==8))
stopifnot(identical(answer$waves,c("M4","M2","M1","M3")))
write.csv(answer$result,"effects.csv",row.names=FALSE)
write.csv(answer$pairs,"pairs.csv",row.names=FALSE)
""")
    effects = pd.read_csv(tmp_path / "effects.csv")
    for label, values in zip(["arm", "测量条件", "测量条件 × arm"], effects.itertuples(), strict=True):
        expected = result["statistics"][label]
        for field, replayed in [
            ("F", values.f), ("p_raw", values.p), ("p", values.report_p),
            ("df1", values.report_df1), ("df2", values.report_df2),
            ("partial_eta_squared", values.eta),
        ]:
            assert expected[field] == pytest.approx(replayed, rel=1e-9, abs=1e-20)
        assert values.valid == (12 if impute else 0)
        if impute:
            assert expected["eta_interval"] == pytest.approx([values.lower, values.upper])
    if impute:
        pairs = pd.read_csv(tmp_path / "pairs.csv")
        assert len(pairs) == 4
        assert pairs["diff"].tolist() == pytest.approx([row[3] for row in result["tables"][2]["rows"]])
    else:
        assert result["statistics"]["测量条件 × arm"]["p_raw"] < .05
        assert result["statistics"]["测量条件 × arm"]["p"] > .05
        assert len(result["tables"]) == 2


def test_mixed_csv_masks_nonfinite_labels_and_r_keeps_complete_subjects(tmp_path):
    from tests.test_desk_categorical_reference import _run

    frame = design()
    frame["arm"] = frame["arm"].astype(object)
    extra = frame.iloc[[0]].copy()
    extra["arm"] = np.inf
    extra["编号"] = "excluded-number"
    frame = pd.concat([frame, extra], ignore_index=True)
    fit = analyze(frame, PLAN)
    assert fit["n"] == 16 and fit["preprocessing"]["rows_after"] == 64
    csv_data = export_csv(frame, PLAN)
    _run(tmp_path, generate_code(PLAN, "r"), csv_data, """
stopifnot(identical(answer$groups,c("02","2")), all(answer$counts==8))
stopifnot(all(answer$result$n==16), nrow(answer$pairs)==4)
""")
    assert b'"inf"' not in csv_data


def test_wide_mixed_preserves_effects_when_group_name_matches_within_caption():
    frame = design().pivot(index=["编号", "arm"], columns="wave", values="score").reset_index()
    plan = dict(method="mixed_anova", variables=["M1", "M2", "M3", "M4"], groups=["arm"])
    reference = analyze(frame, plan)
    fit = analyze(frame.rename(columns={"arm": "测量条件"}), {**plan, "groups": ["测量条件"]})
    effects = fit["statistics"]
    assert len(effects) == 3
    assert effects["测量条件"] == reference["statistics"]["arm"]
    assert effects["组内测量条件"] == reference["statistics"]["测量条件"]
    assert effects["组内测量条件 × 测量条件"] == reference["statistics"]["测量条件 × arm"]
    assert [row[0] for row in fit["tables"][0]["rows"]] == list(effects)


@pytest.mark.parametrize("identifier", ["999999999999999999", 999999999999999999])
def test_mixed_paper_still_blocks_nested_identifying_text_or_integers(identifier):
    from src.desk.publication import export_file
    from tests.test_desk_experiment_statistics import manuscript

    result = analyze(design(True), PLAN)
    effect = result["statistics"]["wave × arm"]
    effect["details"] = {"synthetic_identifier": identifier}
    project = manuscript(PLAN, result)
    with pytest.raises(ValueError, match="识别个人.*id_card"):
        export_file(project, "zip")


@pytest.mark.parametrize("duplicate", [True, False], ids=["duplicate-id", "one-complete"])
def test_wide_mixed_r_rejects_invalid_participant_counts(tmp_path, duplicate):
    from tests.test_desk_t_reference import _rscript

    frame = design().pivot(index=["编号", "arm"], columns="wave", values="score").reset_index()
    plan = dict(method="mixed_anova", variables=["M1", "M2", "M3", "M4"],
                groups=["arm"], options={"subject": "编号"})
    if duplicate:
        frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
        python_error, r_error = "同一被试", "anyDuplicated"
    else:
        remove = frame.index[frame["arm"] == "02"][1:]
        frame.loc[remove, "M2"] = np.nan
        python_error, r_error = "至少.*两名", "tabulate"
    with pytest.raises(ValueError, match=python_error):
        analyze(frame, plan)
    (tmp_path / "data.csv").write_bytes(export_csv(frame, plan))
    source = tmp_path / "check.R"
    source.write_text(generate_code(plan, "r"), encoding="utf8")
    result = subprocess.run([_rscript(), "--vanilla", str(source)], cwd=tmp_path,
                            capture_output=True, timeout=20)
    assert result.returncode != 0
    assert r_error in result.stderr.decode(errors="replace")

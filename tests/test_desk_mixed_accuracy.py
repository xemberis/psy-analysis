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

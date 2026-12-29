"""A planned partial correlation is one test, with a joint sample for both residuals."""

import numpy as np
import pandas as pd
import pytest
from scipy.linalg import hadamard

from src.desk.engine import analyze, generate_code, generate_run_code
from src.desk.publication import draft_sections
from src.desk.r_reference import export_csv
from tests.test_desk_categorical_reference import _run
from tests.test_desk_paper_round2 import project, reviewed


def _sample():
    h = hadamard(16).astype(float)
    # The two targets have orthogonal residual components and r=.559804... by construction.
    r = .5598040659602415
    return pd.DataFrame({
        "X": h[:, 1], "Y": r*h[:, 1] + np.sqrt(1-r*r)*h[:, 2],
        "Z": h[:, 3], "W": h[:, 4], "unselected": np.nan,
    })


def _plan(**kwargs):
    return {
        "method": "partial_corr", "variables": ["X", "Y"], "groups": [],
        "options": {"covariates": ["Z"], "confidence": .99, **kwargs},
    }


def test_single_hypothesis_and_paper_output(tmp_path):
    frame, spec = _sample(), _plan()
    result = analyze(frame, spec)
    stat = result["statistics"]
    assert stat["r"] == pytest.approx(.5598040659602415)
    assert stat["p_value"] == pytest.approx(.03)
    assert stat["df"] == 13
    assert stat["ci_lower"] == pytest.approx(-.11057608108181712)
    assert stat["ci_upper"] == pytest.approx(.8800807382253619)
    table = next(t for t in result["tables"] if t["title"] == "逐对相关结果")
    assert "Holm 校正 p" not in table["columns"]
    assert len(table["rows"]) == 1
    assert table["rows"][0][:3] == ["X", "Y", 16]
    assert table["rows"][0][4:6] == ["0.0300", "*"]
    p = project()
    run = p["studies"][0]["runs"][0]
    run.update(plan=spec, result=result)
    p["paper"]["refs"] = [run["id"]]
    text = draft_sections(reviewed(p))["results"]
    assert text.count("控制Z后") == 1 and "99% CI" in text and "df = 13" in text
    data = export_csv(frame, spec)
    assert b"unselected" not in data and b'"W"' not in data
    _run(tmp_path, generate_run_code(run, "r"), data,
         "near(answer$p_value,.03); near(answer$df,13); near(answer$ci_lower,-.11057608108181712)")


@pytest.mark.parametrize("missing", ["listwise", "pairwise", "mean_imputation"])
def test_export_does_not_combine_residuals_from_different_people(tmp_path, missing):
    frame = _sample()
    frame.loc[0, "Z"] = np.nan
    frame.loc[1, "Y"] = np.nan
    spec = _plan(covariates=["W", "Z"], missing_strategy=missing)
    impute = missing == "mean_imputation"
    if impute:
        frame.loc[2, "X"] = 999.
        spec["options"]["item_ranges"] = {"X": [-2, 2]}
    result = analyze(frame, spec)
    meta, stat = result["preprocessing"], result["statistics"]
    n = 16 if impute else 14
    assert result["n"] == meta["n_after"] == n
    assert stat["df"] == n - 4
    assert meta["rows_removed"] == 16 - n
    assert result["settings"]["covariates"] == ["W", "Z"]
    if impute:
        assert meta["imputed_cells"] == {"X": 1, "Y": 1, "Z": 1}
        assert meta["oob_intercepted"] == {"X": 1}
        assert any("低估" in note for note in result["warnings"])
    _run(tmp_path, generate_code(spec, "r"), export_csv(frame, spec),
         f"near(answer$n,{n}); near(answer$df,{n-4}); near(answer$imputed,{3 if impute else 0}); "
         f"near(ans,{stat['r']}); near(answer$p_value,{stat['p_value']}); "
         f"near(answer$ci_upper,{stat['ci_upper']})")


def test_control_permutation_units_and_row_order():
    frame = _sample()
    spec = _plan(covariates=["W", "Z"])
    normal = analyze(frame, spec)["statistics"]
    frame["W"] *= 1e-12
    frame["Z"] *= 1e12
    scaled = analyze(frame.iloc[::-1], _plan(covariates=["Z", "W"]))["statistics"]
    assert scaled == pytest.approx(normal, abs=1e-12)
    assert scaled["df"] == 12


def test_one_residual_df_does_not_invent_an_interval(tmp_path):
    spec = _plan()
    frame = pd.DataFrame({"X": [2, 1, 3, 4], "Y": [2, 5, 3, 4], "Z": [0, 1, 1, 0]})
    result = analyze(frame, spec)
    fit = result["statistics"]
    assert fit["df"] == 1
    assert fit["ci_lower"] is None and fit["ci_upper"] is None
    assert "有效置信区间未提供" in result["summary"]
    _run(tmp_path, generate_code(spec, "r"), export_csv(frame, spec),
         f"near(answer$p_value,{fit['p_value']}); stopifnot(is.na(answer$ci_lower))")


@pytest.mark.parametrize("bad", ["constant_control", "explained", "collinear", "too_few"])
def test_unestimable_partial_rejected(bad):
    frame = _sample()
    if bad == "constant_control":
        frame["Z"] = 1
    elif bad == "explained":
        frame["X"] = 3 * frame["Z"] + frame["W"] + 7
    elif bad == "collinear":
        frame["Z"] = frame["W"] * 17
    else:
        frame = frame.iloc[:4]
    with pytest.raises(ValueError, match="共同有效样本不足|没有剩余变异|共线"):
        analyze(frame, _plan(covariates=["W", "Z"]))


@pytest.mark.parametrize("language", ["r", "python"])
def test_historical_matrix_record_gets_replay_note(language):
    matrix = {"title": "逐对相关结果", "rows": [["X", "Y"], ["X", "Z"], ["Y", "Z"]]}
    old = {"plan": _plan(), "result": {"tables": [matrix]}}
    assert "旧版全矩阵" in generate_run_code(old, language)
    assert len(matrix["rows"]) == 3

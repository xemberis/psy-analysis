"""Finite complete-case HTMT and validated Fornell-Larcker inputs."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.analysis.runner import _run_discriminant_htmt
from src.analysis.validity import discriminant_htmt as htmt, discriminant_fornell_larcker as fl
from src.desk.measurement_methods import analyze
from src.output.interpretation import _interpret_validity


FACTORS = {"A": ["w", "x"], "B": ["y", "z"]}


def blocks(r=.8502):
    x = np.tile([1., -1., 1., -1.], 6)
    y = np.tile([1., 1., -1., -1.], 6)
    t = r*x + np.sqrt(1-r*r)*y
    return pd.DataFrame({"w": x, "x": -x, "y": t, "z": -t})


def desk(df, **options):
    return analyze(df, {"method": "discriminant_validity", "variables": list(df),
                        "options": options})


def matrix(r):
    return pd.DataFrame([[1, r], [r, 1]], index=["A","B"], columns=["A","B"])


@pytest.mark.parametrize("r", [np.nan, np.inf, 1.1, False, 0.1j])
def test_fl_invalid_correlation_never_passes(r):
    with pytest.raises(ValueError):
        fl({"A": .6, "B": .5}, matrix(r))


@pytest.mark.parametrize("ave", [np.nan, -1, 1.1, True, np.inf])
def test_fl_invalid_ave_never_passes(ave):
    with pytest.raises(ValueError):
        fl({"A": ave, "B": .5}, matrix(.1))


def test_fl_checks_full_matrix_and_factor_sets():
    mats = [matrix(.2), matrix(.2), matrix(.2), matrix(.2)]
    mats[0].iat[0, 1] = .81
    mats[1].iat[1, 1] = .4
    mats[2].index = ["A","A"]
    mats[3].columns = ["A","A"]
    for mat in mats:
        with pytest.raises(ValueError):
            fl({"A": .6, "B": .5}, mat)
    with pytest.raises(ValueError):
        fl({"A": .6}, matrix(.2))
    corr = pd.DataFrame([[1,.7,.7],[.7,1,-.7],[.7,-.7,1]],
                        columns=list("ABC"), index=list("ABC"))
    with pytest.raises(ValueError):
        fl(dict.fromkeys("ABC", .9), corr)


def test_fl_signed_equality_and_reordered_axes():
    r = fl({"A": .64, "B": .49}, matrix(-.7).loc[["B","A"]])
    assert r.fornell_larcker_pass is False
    assert "|r|" in r.warning and "不大于" in _interpret_validity(r)
    assert fl({"B":.49, "A":.64}, matrix(-.699999)).fornell_larcker_pass is True


def test_fl_desk_does_not_coerce_boolean():
    with pytest.raises(ValueError):
        desk(pd.DataFrame(), criterion="fornell_larcker", ave={"A":.5, "B":.5},
             factor_correlations=matrix(False).to_dict())


@pytest.mark.parametrize("bad", [np.nan, np.inf, -1, 0, 1.1, True])
def test_htmt_invalid_threshold(bad):
    with pytest.raises(ValueError):
        htmt(blocks(), FACTORS, bad)


@pytest.mark.parametrize("reason", ["constant", "no_data", "single", "reused", "zero", "unknown"])
def test_htmt_incomplete_or_undefined_is_an_error(reason):
    df, fs = blocks(), dict(FACTORS)
    if reason == "constant":
        df["x"] = 3
    if reason == "no_data":
        df["x"] = np.nan
    if reason == "single":
        fs["A"] = ["w"]
    if reason == "reused":
        fs["B"] = ["w", "z"]
    if reason == "zero":
        df["x"] = np.tile([1., 1., -1., -1.], 6)
    if reason == "unknown":
        fs["B"] = ["y", "u"]
    with pytest.raises(ValueError):
        htmt(df, fs)
    out = {"errors": []}
    _run_discriminant_htmt(df, SimpleNamespace(factor_structure=fs), out)
    assert out["errors"] and "result" not in out


@pytest.mark.parametrize("r,limit,passed", [(.8502, .85, False), (.8502, .9, True), (.8999, .9, True)])
def test_htmt_no_rounding_before_threshold_and_renderer(r, limit, passed, monkeypatch):
    from src.ui import renderers
    df = blocks(r)
    v = htmt(df, FACTORS, limit)
    assert v.main_value == pytest.approx(r, abs=1e-13)
    assert v.fornell_larcker_pass is passed
    assert f"{limit:g}" in _interpret_validity(v)
    marks = []
    monkeypatch.setattr(renderers, "st", SimpleNamespace(
        metric=lambda name, value, **kw: marks.append((value,kw["delta"])),
        dataframe=lambda *a, **kw: None, warning=lambda *a: None, caption=lambda *a: None))
    renderers._render_validity(v)
    assert float(marks[0][0]) == pytest.approx(r)
    assert ("通过" in marks[0][1]) is passed and f"{limit:g}" in marks[0][1]


@pytest.mark.parametrize("scale", [1., 1e-230, -1e240])
def test_htmt_units_and_complete_rows_agree_with_adapter(scale):
    df = blocks(.5) * scale
    df.loc[0,"w"] = np.inf
    df.loc[1,"x"] = np.nan
    df.index = [0]*len(df)
    v = htmt(df, FACTORS)
    assert v.n_cases == 22 and v.warning
    expected = abs(np.corrcoef(blocks(.5).iloc[2:][["w","y"]].to_numpy().T)[0,1])
    assert v.main_value == pytest.approx(expected)
    out = desk(df, factor_structure=FACTORS)
    assert out["n"] == 22 and out["preprocessing"]["excluded_n"] == 2
    assert out["tables"][0]["rows"][0][2] == v.main_value
    json.dumps(out, allow_nan=False)
    with pytest.raises(ValueError):
        desk(df, factor_structure=FACTORS, missing="error")

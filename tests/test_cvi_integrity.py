"""Expert ratings, exact denominators and consistency across CVI consumers."""
from decimal import Decimal
from types import SimpleNamespace
import json

import numpy as np
import pandas as pd
import pytest

from src.analysis.runner import _run_cvi
from src.analysis.validity import content_validity_index
from src.desk.measurement_methods import analyze
from src.output.interpretation import _interpret_validity


def desk(data):
    return analyze(data, {"method": "cvi", "variables": list(data)})


@pytest.mark.parametrize("value", [0, 700, 3.5, True, np.bool_(False), 3 + 2j, np.inf, pd.NA,
                                   "3.0000000000000000001", Decimal("4.0000000000000001"),
                                   " ", "x", pd.Timestamp("2026-01-01")])
def test_cvi_invalid_cell_never_becomes_an_expert_vote(value):
    frame = pd.DataFrame([[value, 4, 4]], columns=list("abc"), index=["item"], dtype=object)
    with pytest.raises(ValueError, match="评分"):
        content_validity_index(frame)
    with pytest.raises(ValueError):
        desk(frame)
    out = {"errors": []}
    _run_cvi(frame, SimpleNamespace(expert_ratings=frame), out)
    assert out["errors"] and "result" not in out


def test_cvi_numeric_row_labels_and_precise_kappa():
    data = pd.DataFrame([[1, 2, 3], [3, 4, 4], [4, 1, 3]], columns=list("abc"))
    original = data.copy(deep=True)
    out = {"errors": []}
    _run_cvi(data, SimpleNamespace(expert_ratings=None, dependent_vars=list(data)), out)
    assert not out["errors"]
    r = out["result"]
    assert r.main_value == 2 / 3
    assert r.detail["I-CVI"].tolist() == [1 / 3, 1, 2 / 3]
    assert r.detail["Pc"].tolist() == [3 / 8, 1 / 8, 3 / 8]
    assert r.detail["修正κ*"].tolist() == pytest.approx([-1/15, 1, 7/15])
    assert "0" in r.warning and "2" in r.warning
    pd.testing.assert_frame_equal(data, original)


def test_cvi_repeated_item_names_do_not_merge_separate_rows():
    data = pd.DataFrame([[" 4 ", "3.0", 4], [1, Decimal("2.0"), "1"]], index=["Q", "Q"])
    r = content_validity_index(data)
    assert r.detail["I-CVI"].tolist() == [1, 0]
    assert r.main_value == .5
    assert "第 2 行" in r.warning


def test_cvi_repeated_expert_columns_rejected():
    with pytest.raises(ValueError, match="专家"):
        content_validity_index(pd.DataFrame([[4, 4, 4]], columns=["a", "a", "b"]))


def test_cvi_item_warning_not_lost_to_rounding():
    raw = pd.DataFrame([[4]*46 + [1]*13], index=["q"])
    r = content_validity_index(raw)
    assert r.detail.at[0, "I-CVI"] == 46 / 59
    assert "q" in r.warning and r.detail.at[0, "评估"] != "优秀"


def test_cvi_scale_does_not_round_up_across_threshold(monkeypatch):
    from src.ui import renderers

    raw = np.full((201, 10), 4)
    raw.ravel()[:202] = 1
    df = pd.DataFrame(raw, columns=list("abcdefghij"))
    r = content_validity_index(df)
    assert r.main_value == 1808/2010
    assert "0.900<" not in r.warning and "优秀" not in _interpret_validity(r)
    marks = []
    monkeypatch.setattr(renderers, "st", SimpleNamespace(
        metric=lambda label, v, **kw: marks.append(float(v)), caption=lambda *a: None,
        dataframe=lambda *a, **kw: None, warning=lambda *a: None))
    renderers._render_validity(r)
    assert marks[0] < .9
    result = desk(df)
    assert result["statistics"]["s_cvi_ave"] == r.main_value
    assert result["statistics"]["s_cvi_ua"] == 180 / 201
    assert result["preprocessing"]["missing"] == "error"
    assert any("I-CVI" in message for message in result["warnings"])
    json.dumps(result, allow_nan=False)


def test_cvi_exact_scale_threshold_passes():
    df = pd.DataFrame([[4]*9 + [1]] * 7)
    r = content_validity_index(df)
    assert r.main_value == .9 and not r.warning


def test_cvi_large_combination_finite():
    raw = pd.DataFrame([[4]*550 + [1]*550], index=["Q"])
    r = content_validity_index(raw)
    assert .023 < r.detail.at[0, "Pc"] < .025
    assert .48 < r.detail.at[0, "修正κ*"] < .5

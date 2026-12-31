"""Imported standardized loadings, with an independent two-factor reference."""

import io
from types import SimpleNamespace

import pandas as pd
import pytest

from src.desk.engine import analyze
from src.desk.publication import sample_description
from src.desk.tables import parse_upload


CSV = b"factor,item,loading\nF1,001,0.8\nF1,1,0.6\nF1,2,0.7\nF2,3,0.9\nF2,4,0.5\nF2,5,0.4\n"
PLAN = {"method": "ave_cr", "variables": ["factor", "item", "loading"],
        "options": {"input_mode": "loadings", "missing": "listwise"}}


def _read(payload=CSV):
    return parse_upload(payload, "loadings.csv", {"text_columns": ["item"]})[0]


def _factor_rows(result):
    table = result["tables"][0]
    return {row[0]: dict(zip(table["columns"], row, strict=True)) for row in table["rows"]}


def test_imported_two_factor_loadings_use_the_documented_formulas_and_unit():
    df = _read()
    snapshot = df.copy(deep=True)
    assert df["item"].tolist()[:2] == ["001", "1"]
    result = analyze(df, PLAN)
    factors = _factor_rows(result)
    assert list(factors) == ["F1", "F2"]
    assert factors["F1"]["AVE"] == pytest.approx(1.49 / 3)
    assert factors["F1"]["CR"] == pytest.approx(4.41 / 5.92)
    assert factors["F2"]["AVE"] == pytest.approx(1.22 / 3)
    assert factors["F2"]["CR"] == pytest.approx(3.24 / 5.02)
    assert factors["F2"]["√AVE"] == pytest.approx((1.22 / 3) ** 0.5)
    assert result["n"] == 6 and sample_description(result) == "6 题项载荷"
    assert "6 条题项载荷" in result["summary"]
    assert result["settings"]["missing"] == result["preprocessing"]["missing"] == "error"
    assert "整表" in result["preprocessing"]["note"]
    assert "不是原模型被试数" in " ".join(result["warnings"])
    # The two label columns have distinct roles, even if one label is reused.
    alternate = _read(CSV.replace(b"F2,3,", b"F2,F1,"))
    assert _factor_rows(analyze(alternate, PLAN)) == factors
    pd.testing.assert_frame_equal(df, snapshot)


@pytest.mark.parametrize(("payload", "match"), [
    (CSV.replace(b"F2,3,", b"F2, 001 ,"), "题项.*重复"),
    (CSV.replace(b"F1,001,", b"F1 ,001,").replace(b"F1,1,", b"F1 ,1,") + b"F1,6,0.4\n",
     "因子名.*空白"),
    (CSV.replace(b"F1,001,0.8", b"F1,001,"), "载荷必须完整"),
])
def test_imported_labels_and_missing_loadings_do_not_silently_change_factors(payload, match):
    with pytest.raises(ValueError, match=match):
        analyze(_read(payload), PLAN)


def test_excel_boolean_cell_is_not_a_zero_loading():
    from openpyxl import Workbook

    book = Workbook()
    for row in [
        ["factor", "item", "loading"], ["F1", "q1", 0.8], ["F1", "q2", False],
        ["F2", "q3", 0.9], ["F2", "q4", 0.5],
    ]:
        book.active.append(row)
    payload = io.BytesIO()
    book.save(payload)
    df, _ = parse_upload(payload.getvalue(), "loadings.xlsx", {"text_columns": ["loading"]})
    assert df["loading"].iloc[1] == "False"
    with pytest.raises(ValueError, match="布尔|实数|有限"):
        analyze(df, PLAN)
    assert analyze(df.assign(loading=[0.8, 0.0, 0.9, 0.5]), PLAN)["n"] == 4


def test_invalid_csv_loading_in_a_nullable_text_column_is_rejected():
    payload = CSV.replace(b"F1,1,0.6", b"F1,1,unknown")
    df, _ = parse_upload(payload, "loadings.csv", {"text_columns": ["item", "loading"]})
    assert df["loading"].iloc[1] == "unknown"
    with pytest.raises(ValueError, match="标准化载荷必须有限"):
        analyze(df, PLAN)


@pytest.mark.parametrize("invalid", [False, 0.3 + 0.4j])
def test_programmatic_loading_must_be_a_real_measurement(invalid):
    with pytest.raises(ValueError, match="实数"):
        analyze(_read().assign(loading=[0.8, 0.6, 0.7, 0.9, 0.5, invalid]), PLAN)


def test_raw_item_mode_applies_the_same_formula_to_fit_loadings_and_counts_people(monkeypatch):
    from src.analysis import cfa

    loads = _read()
    names = loads["item"].tolist()
    factors = {"F1": names[:3], "F2": names[3:]}
    rows = pd.DataFrame({name: [*range(50), None] for name in names})
    fit_loadings = loads.set_axis(["潜在变量", "观测变量", "标准载荷"], axis=1)

    def known_fit(frame, structure):
        assert len(frame) == 50 and structure == factors
        return SimpleNamespace(is_fallback=False, converged=True, loadings=fit_loadings,
                               ave_per_factor={"F1": 1.49 / 3}, warnings=[])

    monkeypatch.setattr(cfa, "confirmatory_factor_analysis", known_fit)
    result = analyze(rows, {"method": "ave_cr", "variables": names,
                            "options": {"input_mode": "items", "factor_structure": factors}})
    assert result["n"] == 50 and sample_description(result) == "50 被试"
    assert result["preprocessing"]["excluded_n"] == 1
    assert result["preprocessing"]["missing"] == "listwise"
    assert _factor_rows(result) == _factor_rows(analyze(loads, PLAN))

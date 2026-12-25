"""Inspector regressions on synthetic mixed and sparse columns."""

import pandas as pd
import pytest

from src.data.inspector import infer_column_type, inspect_dataframe


@pytest.mark.parametrize("values,expected", [
    (pd.Series([], dtype="float64"), "numeric"),
    (pd.Series([None, None], dtype="string"), "numeric"),
    (pd.Series([1, None, 1, 2], dtype="Int64"), "categorical_binary"),
    (pd.Series([True, None, False], dtype="boolean"), "categorical_binary"),
    (pd.Series([1, 2, 3] * 20 + [None]), "numeric"),
    (pd.Series([1, 2, 3] * 21 + [None]), "categorical_multi"),
    (pd.Series(["甲", "乙", "丙"] * 6 + ["丁", None]), "text_free"),
    (pd.Series(["甲", "乙", "丙"] * 6 + ["甲", "乙", None]), "categorical_multi"),
    (pd.Series(["01", None, "02"] * 20), "numeric"),
    (pd.Series(pd.to_datetime(["2026-01-01", None])), "datetime"),
])
def test_column_inference_and_missingness_use_the_same_observed_values(values, expected):
    before = values.copy()
    info = inspect_dataframe(pd.DataFrame({"x": values}))["x"]
    assert infer_column_type(values) == info["type"] == expected
    assert info["n_unique"] == values.nunique()
    assert info["n_missing"] == values.isna().sum()
    assert info["missing_rate"] == (round(values.isna().mean(), 4) if len(values) else 0.0)
    if expected.startswith("categorical"):
        assert info["unique_values"] == sorted(map(str, values.dropna().unique()))
    pd.testing.assert_series_equal(before, values)


def test_numeric_text_is_converted_once_for_classification_and_descriptives(monkeypatch):
    table = pd.DataFrame({"x": ["1", None, "1.5", "2"]})
    calls = []
    original = pd.to_numeric

    def traced(*args, **kwargs):
        calls.append(len(args[0]))
        return original(*args, **kwargs)

    monkeypatch.setattr(pd, "to_numeric", traced)
    info = inspect_dataframe(table)["x"]
    assert calls == [3]
    assert (info["mean"], info["std"], info["min"], info["max"]) == (1.5, 0.5, 1.0, 2.0)

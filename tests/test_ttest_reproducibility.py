"""Compare each t-test entry point and saved artifact with the same synthetic analysis."""
import io
import json

import pandas as pd
import pytest
from openpyxl import load_workbook
from scipy import stats

from src.analysis.result_card import build_card_from_output
from src.analysis.runner import run_analysis, export_snapshot
from src.analysis.ttest import independent_ttest, one_sample_ttest, paired_ttest
from src.output import formatter
from src.output.apa_tables import ttest_result_table
from src.output.html_report import build_analysis_html
from src.output.interpretation import generate_interpretation
from src.output.result_tables import analysis_tables, excel_tables, csv_tables
from src.output.wizard_draft import result_paragraph, sample_note
from src.paper_writer.section_writers import _format_statistical_result
from src.parser.intent_resolver import AnalysisPlan
from src.utils.pipeline_recipe import decode_recipe, encode_recipe
from src.utils.workspace import _serialize_analysis_output, _deserialize_analysis_output


def _frame():
    return pd.DataFrame({
        "group": ["A"] * 5 + ["B"] * 5 + [None],
        "score": [0, 1, 5, 8, 9, 2, 3, 4, 5, 6, 10],
        "after": [1, 3, 7, 9, 12, 5, 4, 5, 7, 7, 12],
    })


@pytest.mark.parametrize("level", [0.9, 0.95, 0.975, 0.99])
@pytest.mark.parametrize("kind", ["independent_ttest", "paired_ttest", "one_sample_ttest"])
def test_recipe_runner_and_downloads_use_same_level_and_direction(kind, level, tmp_path, monkeypatch):
    frame = _frame()
    plan = AnalysisPlan(kind, ["score"], confidence_level=level)
    label = f"{100 * level:g}%"
    if kind == "independent_ttest":
        plan.independent_vars = ["group"]
        direct = independent_ttest(frame, "score", "group", confidence=level)
        expected = stats.ttest_ind(frame.score[:5], frame.score[5:10], equal_var=not direct.is_welch)
        order, n = "A − B", 10
    elif kind == "paired_ttest":
        plan.dependent_vars.append("after")
        direct = paired_ttest(frame, "score", "after", confidence=level)
        expected = stats.ttest_rel(frame.score, frame.after)
        order, n = "score − after", 11
    else:
        plan.test_value = 7
        direct = one_sample_ttest(frame, "score", 7, confidence=level)
        expected = stats.ttest_1samp(frame.score, 7)
        order, n = "score − 7", 11

    loaded = decode_recipe(encode_recipe([plan]))[0]
    output = run_analysis(frame, loaded)
    result = output["result"]
    # SciPy 单样本返回均值区间。此处报告均值减参照值的区间。
    offset = plan.test_value if kind == "one_sample_ttest" else 0
    expected_ci = tuple(v - offset for v in expected.confidence_interval(confidence_level=level))
    assert result.confidence_label == label
    assert result.comparison == order
    assert (result.ci_lower, result.ci_upper) == pytest.approx(expected_ci, abs=0.00051)
    assert result.effect_size_ci_lower == direct.effect_size_ci_lower
    assert result.effect_size_ci_upper == direct.effect_size_ci_upper
    assert result.n_input == 11 and result.n_used == n
    assert output["missing_meta"]["n_after"] == 11

    card = build_card_from_output(output)
    assert label in card.to_markdown() and order in card.apa_text
    if kind == "one_sample_ttest":
        assert "检验值(7)" in card.apa_text
    if kind == "paired_ttest":
        assert "Cohen's dz" in card.apa_text and f"{n} 对完整测量" in sample_note(output)
    if kind == "independent_ttest":
        assert "实际使用 10 行" in sample_note(output)
        assert f"t({result.df:g})" in card.apa_text
    for language in ("en", "zh"):
        monkeypatch.setattr(formatter, "get_output_language", lambda: language)
        assert label in formatter.format_result_summary(output)
    assert label in _format_statistical_result(result, kind)
    assert label in result_paragraph(output)
    apa = ttest_result_table(result)
    assert f"均值差 {label} CI" in apa.columns and order in apa.note
    assert apa.rows[-1]["df"] == f"{result.df:g}"
    if kind == "one_sample_ttest":
        assert apa.rows[1]["N"] == "-" and apa.rows[1]["SD"] == "-"
    html = build_analysis_html(output)
    assert label in html and order in html and "检验样本记录" in html
    path = tmp_path / "record.json"
    export_snapshot(output, str(path))
    snap = json.loads(path.read_text(encoding="utf-8"))
    assert snap["plan"]["confidence_level"] == level
    assert snap["result"]["n_used"] == n

    tables = analysis_tables(output)
    book = load_workbook(io.BytesIO(excel_tables(tables)))
    sample = list(book["检验样本记录"].values)
    assert sample[1][:4] == (11, 11 - n, 0, n)
    for title in ("t 检验结果", "效应量"):
        sheet = list(book[title].values)
        assert sheet[1][sheet[0].index("置信水平")] == label
    restored = _deserialize_analysis_output(json.loads(json.dumps(_serialize_analysis_output(output), default=str)))
    assert csv_tables(analysis_tables(restored)) == csv_tables(tables)


def test_paired_text_matches_first_minus_second_even_if_columns_are_reversed():
    frame = _frame()
    for columns, direction in ((["score", "after"], "低于"), (["after", "score"], "高于")):
        output = run_analysis(frame, AnalysisPlan("paired_ttest", columns))
        assert output["result"].comparison == " − ".join(columns)
        assert f"第一列测量均值显著{direction}第二列" in generate_interpretation(output)


def test_group_and_measurement_exclusions_are_disjoint_and_complete_pairs_count_once():
    frame = _frame()
    frame["score"] = frame["score"].astype(object)
    frame.loc[[0, 10], "score"] = "invalid"
    frame.loc[[0, 2], "after"] = None
    independent = independent_ttest(frame, "score", "group").sample_record()
    assert independent == {"进入检验": 11, "缺少分组": 1, "测量缺失或非数值": 1, "实际使用": 9, "单位": "行"}
    paired = paired_ttest(frame, "score", "after").sample_record()
    assert paired == {"进入检验": 11, "缺少分组": 0, "测量缺失或非数值": 3, "实际使用": 8, "单位": "完整配对"}


def test_result_card_retains_zero_statistics_and_small_rounded_p_values():
    frame = pd.DataFrame({"x": [-3, 0, 1, 2]})
    output = run_analysis(frame, AnalysisPlan("one_sample_ttest", ["x"], test_value=0))
    card = build_card_from_output(output)
    assert "t(3) = 0.000" in card.apa_text and card.effect_sizes[0]["value"] == 0.0
    output["result"].p_value = 0.0
    assert "p < .001" in build_card_from_output(output).apa_text


@pytest.mark.parametrize("level", [True, 0, 1, 2, -.5, float("nan")])
def test_invalid_confidence_never_falls_back_to_default_interval(level):
    with pytest.raises(ValueError, match="置信水平"):
        one_sample_ttest(_frame(), "score", 0, confidence=level)

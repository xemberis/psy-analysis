from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.analysis.factor_analysis import EFAResult, exploratory_factor_analysis
from src.analysis.result_card import build_card_from_output
from src.output.interpretation import _interpret_efa
from src.output.reasoning import generate_reasoning
from src.paper_writer.defense_qa import generate_defense_qa
from src.paper_writer.section_writers import _format_statistical_result


def output(result):
    return {"test_type": "efa", "result": result}


def answers(result):
    items = generate_defense_qa(None, dict(output(result), kmo=.95, n_factors=8), {"sample_size": 600})
    assert {"effect", "assumption", "method", "data", "infer"} <= {item.category for item in items}
    return "\n".join(q.answer for q in items)


def data():
    rng = np.random.default_rng(68)
    x = rng.normal(size=(128, 6)) + rng.normal(size=(128, 1))
    return pd.DataFrame(x, columns=list("abcdef"))


def test_direct_real_output_reaches_card_and_answers():
    df = data()
    result = exploratory_factor_analysis(df, list(df), 2)
    card = build_card_from_output(output(result))
    percent = 100 * result.variance_explained.iloc[-1]["累计比例"]
    assert f"{percent:.1f}%" in card.apa_text
    assert "KMO" in card.apa_text and "Bartlett" in card.apa_text
    answer = answers(result)
    assert "128" in answer and "2 个因素" in answer and "600" not in answer
    assert "三种方法一致" not in answer and "G*Power" not in answer
    assert "效应量 = 0.000" not in answer and "方便抽样" not in answer


def test_non_significant_is_not_told_it_passed():
    r = EFAResult(kmo=.81, bartlett_p=.23, bartlett_chi2=4.5, bartlett_df=3,
                  n_cases=120, n_items=4, n_factors=1)
    trace = generate_reasoning(output(r))
    for steps in [trace.data_requirements, trace.assumption_checks]:
        assert not next(x for x in steps if x.name.startswith("Bartlett")).passed
    assert "数据适合进行因素分析" not in _interpret_efa(r)
    text = answers(r)
    assert "不显著" in text and "0.230" in text and "0.81" in text
    assert "p<.001" not in text and "拒绝零假设" not in text


@pytest.mark.parametrize("k,p", [(.59996, .04996), (.6, .05), (.80001, 0.)])
def test_before_rounding(monkeypatch, k, p):
    import factor_analyzer.factor_analyzer as lib
    monkeypatch.setattr(lib, "calculate_kmo", lambda _: (None, k))
    monkeypatch.setattr(lib, "calculate_bartlett_sphericity", lambda _: (35., p))
    d = data()
    r = exploratory_factor_analysis(d, list(d), 2)
    assert r.kmo == k and r.bartlett_p == p
    trace = generate_reasoning(output(r))
    for group in [trace.data_requirements, trace.assumption_checks]:
        assert next(x for x in group if x.name.startswith("KMO")).passed == (k >= .6)
        assert next(x for x in group if x.name.startswith("Bartlett")).passed == (p < .05)
    for text in [answers(r), build_card_from_output(output(r)).apa_text, _interpret_efa(r),
                 _format_statistical_result(r, "efa")]:
        assert "Bartlett" in text
        if k < .6:
            assert "0.59996" in text and "0.04996" in text
        if p == 0:
            assert "p < .001" in text


def test_absent_and_invalid_diagnostics():
    for r in [None, SimpleNamespace(kmo=float("nan"), bartlett_p=-1)]:
        text = "\n".join(q.answer for q in generate_defense_qa(None, output(r), {}))
        assert "未提供" in text and "3 个因素" not in text and "p<.001" not in text
        req = generate_reasoning(output(r)).data_requirements
        assert all(not step.passed for step in req)


def test_missing_estimate_does_not_become_numeric_fallback(monkeypatch):
    import factor_analyzer.factor_analyzer as lib
    monkeypatch.setattr(lib, "calculate_kmo", lambda _: (None, np.nan))
    def broken(_):
        raise ValueError("synthetic failure")
    monkeypatch.setattr(lib, "calculate_bartlett_sphericity", broken)
    df = data()
    r = exploratory_factor_analysis(df, list(df), 2)
    assert r.bartlett_p is None and r.kmo is None
    assert "未" in r.warning
    assert "不显著" not in answers(r)
    assert "未" in _interpret_efa(r)


def test_heywood_suppresses_percentage_in_card():
    r = EFAResult(n_factors=2, heywood_warning="异常", variance_explained=pd.DataFrame({
        "因素": ["因素1", "因素2", "合计"], "解释方差比例": [.5, .2, .7]}))
    card = build_card_from_output(output(r))
    assert "70.0%" not in card.apa_text
    assert any("共同" in w for w in card.warnings)


def test_saved_dictionary_alias_zero_and_missing_are_distinct():
    out = {"test_type": "exploratory_factor_analysis", "result": {
        "kmo": 0., "bartlett_p": 0., "n_cases": 99, "n_items": 4, "n_factors": 2}}
    text = "\n".join(q.answer for q in generate_defense_qa(None, out, {}))
    assert "KMO = 0.0" in text and "p < .001" in text and "2 个因素" in text
    trace = generate_reasoning(out)
    assert [item.passed for item in trace.data_requirements] == [False, True, False]
    assert [item.passed for item in trace.assumption_checks][:2] == [False, True]
    assert "p < .001" in build_card_from_output(out).apa_text

"""Actual moderation fits, recorded results and the exported defense handbook."""
import numpy as np
import pandas as pd
import pytest

from src.analysis.runner import run_analysis
from src.analysis.result_card import build_card_from_output
from src.output.interpretation import generate_interpretation
from src.paper_writer.defense_qa import generate_defense_qa, render_qa_as_markdown
from src.parser.intent_resolver import AnalysisPlan


def example(binary, level=.90):
    x, w, c, e = np.random.default_rng(8319).normal(size=(4, 49))
    w = np.where(w < 0, 0., 1.) if binary else np.exp(w * 2)
    y = .21*x + .02*w - .19*x*w + .3*c + e
    frame = pd.DataFrame({"时间": x, "环境": np.where(w == 0, "A类", "B类") if binary else w,
                          "结果": y, "年龄": c})
    frame.loc[0, "结果"] = np.nan
    plan = AnalysisPlan("moderation", ["结果"], ["时间", "环境"], covariates=["年龄"],
                        confidence_level=level)
    output = run_analysis(frame, plan)
    assert output["result"] is not None
    return plan, output


def handbook(plan, output):
    items = generate_defense_qa(plan, output, {"test_type": "moderation", "iv": "旧列",
                                             "sample_size": 900, "dv": "旧结果"})
    assert {"method", "effect", "data", "infer"} <= {q.category for q in items}
    return render_qa_as_markdown(items)


@pytest.mark.parametrize("level", [.90, .95, .99])
@pytest.mark.parametrize("binary", [False, True])
def test_actual_settings(level, binary):
    plan, out = example(binary, level)
    result = out["result"]
    text = handbook(plan, out)
    for key in ["时间", "环境", "结果", "年龄", "N = 48", f"{100*level:g}%",
                "ΔR²", f"{result.interaction_b:.4f}"]:
        assert key in text
    for key in ["边缘显著", "n ≥ 100", "旧列", "旧结果", "900 人", "待补充"]:
        assert key not in text
    for _, s in result.simple_slopes.iterrows():
        assert s["环境的水平"] in text and f'{s["简单斜率"]:.4f}' in text
    if binary:
        assert "二分类" in text and "±1SD" not in text and "Johnson" not in text
    else:
        assert "观测下界" in text and "逐点" in text
        assert f'{result.jn_result["n_significant"]}/48' in text
    if level != .95:
        assert "95%" not in text


@pytest.mark.parametrize("level,cut", [(.90,.1), (.95,.05), (.99,.01)])
def test_exact_boundary_and_one_step_below(level, cut):
    plan, out = example(True, level)
    r = out["result"]
    r.interaction_p = cut
    r.interaction_ci = None
    r.simple_slopes["p"] = cut
    assert "未达显著" in build_card_from_output(out).apa_text
    assert "未达显著" in handbook(plan, out)
    assert "⭐" not in generate_interpretation(out)
    r.interaction_p = np.nextafter(cut, 0.)
    assert "未达显著" not in build_card_from_output(out).apa_text
    assert "交互项显著" in handbook(plan, out)
    assert f"p < {cut:g}" in handbook(plan, out)


@pytest.mark.parametrize("missing", [None, {}, {"interaction_p": True, "interaction_b": 0.1},
                                      {"interaction_b": float("nan"), "interaction_p": .007}])
def test_missing_statistics(missing):
    text = handbook(None, {"test_type": "moderation", "result": missing})
    assert "未提供" in text and "交互项显著" not in text
    assert "边缘显著" not in text and "95%" not in text and "900" not in text


def test_serialized_result_and_bad_row():
    plan, out = example(True)
    r = out["result"]
    fields = {k: v for k, v in vars(r).items() if k not in ("coef_table", "warning")}
    fields["model_summary"] = list(reversed(r.model_summary.to_dict("records")))
    fields["simple_slopes"] = list(reversed(r.simple_slopes.to_dict("records")))
    fields["simple_slopes"][0]["简单斜率"] = float("nan")
    fields["interaction_ci"] = [4., 3.]
    text = handbook(plan, dict(out, result=fields))
    assert "N = 48" in text and "A类" in text and "不完整" in text
    assert "nan" not in text and "[4.000, 3.000]" not in text


def test_mismatched_intervals_do_not_get_relabeled():
    plan, out = example(True, .99)
    result = out["result"]
    result.simple_slopes.loc[0, "置信水平"] = "90%"
    result.interaction_ci = [3., 2.]
    result.r2_change = True
    text = handbook(plan, out)
    assert "不完整" in text and "A类" not in text and "B类" in text
    assert "ΔR²" not in text
    card = build_card_from_output(out)
    assert "CI " not in card.apa_text and "ΔR²" not in card.apa_text

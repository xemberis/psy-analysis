"""Exercise real reliability plans, exported computations and displayed intervals."""
import contextlib
import io
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from scipy.stats import pearsonr

from src.analysis import reliability, scale_stats
from src.analysis.result_card import build_card_from_output
from src.analysis.runner import run_analysis, chart_frame
from src.output.apa_tables import reliability_table
from src.output.code_exporter import generate_reproducible_code
from src.output.formatter import format_result_summary
from src.output.interpretation import generate_interpretation
from src.output.result_tables import result_tables
from src.output.wizard_draft import result_paragraph
from src.parser.intent_resolver import AnalysisPlan
from src.ui import renderers


def scores():
    rng = np.random.default_rng(7099)
    x = rng.normal(size=(81, 1)) + rng.normal(size=(81, 5))
    return pd.DataFrame(x, columns=list("abcde"))


def plan_for(method, level=.99, count=0):
    items = ["b", "a"] if method == "test_retest" else list("abcde")
    return AnalysisPlan(method, dependent_vars=items, n_bootstrap=count, bootstrap_seed=0,
                        confidence_level=level, missing_strategy="pairwise")


@pytest.mark.parametrize("method", ["cronbach_alpha", "split_half", "test_retest", "omega"])
def test_confidence_survives_every_display(method, monkeypatch):
    frame = scores()
    plan = plan_for(method, .99, 12 if method == "omega" else 0)
    output = run_analysis(frame, plan)
    r = output["result"]
    assert r.has_interval and r.confidence_level == .99
    if method == "omega":
        assert (r.bootstrap_valid, r.bootstrap_requested, r.bootstrap_seed) == (12, 12, 0)
    elif method == "cronbach_alpha":
        ref = scale_stats.alpha_feldt(frame.to_numpy(), .99)
        assert r.estimate == pytest.approx(ref[0], abs=1e-12)
        assert (r.ci_lower, r.ci_upper) == pytest.approx(ref[1:], abs=.000501)
    else:
        if method == "test_retest":
            fit = pearsonr(frame.b, frame.a)
            ref = fit.confidence_interval(.99)
        else:
            fit = pearsonr(frame[["a","c","e"]].sum(axis=1), frame[["b","d"]].sum(axis=1))
            ref = [2*v/(1+v) for v in fit.confidence_interval(.99)]
        assert (r.ci_lower, r.ci_upper) == pytest.approx(ref, abs=.000501)
    card = build_card_from_output(output)
    for text in (generate_interpretation(output), format_result_summary(output),
                 card.to_markdown(), card.apa_text, result_paragraph(output)):
        assert "99% CI" in text and "95% CI" not in text
    table = reliability_table(r)
    assert "99% CI" in table.columns and table.rows[0]["99% CI"] != "-"
    assert result_tables(r)["信度结果"].iloc[0]["置信水平"] == "99%"
    ui = Mock()
    ui.columns.side_effect = lambda n: [ui] * n
    monkeypatch.setattr(renderers, "st", ui)
    renderers._render_reliability(r)
    assert "99% CI" in str(ui.metric.call_args_list)


@pytest.mark.parametrize("method", ["mcdonalds_omega", "mcdonald_omega", "omega"])
def test_omega_routes_preserve_zero_draws_and_seed(method):
    r = run_analysis(scores(), plan_for(method))["result"]
    assert r.test_type == "mcdonald_omega"
    assert (r.bootstrap_seed, r.bootstrap_requested, r.bootstrap_valid) == (0, 0, 0)
    assert not r.has_interval
    # Independent R stats::factanal reference from the paired synthetic validation is
    # checked separately. These aliases must all run the same single-factor fit.
    assert 0 < r.estimate < 1


@pytest.mark.parametrize("method,command", [
    ("cronbach_alpha", "Alpha(x)"), ("split_half", "rowSums("),
    ("test_retest", "cor.test("), ("mcdonalds_omega", "factanal("),
])
def test_python_export_executes_the_requested_analysis(tmp_path, method, command):
    frame = scores()
    frame.loc[0, "b"] = np.nan
    frame["unused"] = 1.
    frame.loc[1, "unused"] = np.nan
    plan = plan_for(method, .9, 7)
    plan.missing_strategy = "listwise"
    output = run_analysis(frame, plan)
    r = output["result"]
    path = tmp_path / "input.csv"
    frame.to_csv(path, index=False)
    code = generate_reproducible_code(plan, output, file_name=str(path))
    assert command in code["r"] and "level <- 0.9" in code["r"]
    env = {}
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        exec(code["python"], env)
    assert len(env["x"]) == r.n_cases == 79
    if method != "cronbach_alpha":
        assert "pg.cronbach_alpha" not in code["python"] and "Alpha(" not in code["r"]
    if method == "mcdonalds_omega":
        actual = env["result"]
        assert (actual.estimate, actual.ci_lower, actual.ci_upper) == pytest.approx(
            (r.estimate, r.ci_lower, r.ci_upper), abs=1e-10)
    elif method == "cronbach_alpha":
        assert env["alpha"] == pytest.approx(r.estimate, abs=1e-12)
        assert env["ci"] == pytest.approx([r.ci_lower, r.ci_upper], abs=1e-12)
    else:
        a = env["values"]
        if method == "split_half":
            a = 2*a/(1+a)
        assert a == pytest.approx([r.estimate, r.ci_lower, r.ci_upper], abs=.000501)


def test_retest_explicit_columns_and_finite_pair_filtering():
    df = scores()
    df.loc[2,"a"] = np.inf
    plan = AnalysisPlan("test_retest", time1_col="a", time2_col="c", confidence_level=.90,
                        missing_strategy="pairwise")
    out = run_analysis(df, plan)
    assert out["result"].n_cases == 80
    assert len(chart_frame(df, out)) == 80
    assert "items = ['a', 'c']" in generate_reproducible_code(plan)["python"]


@pytest.mark.parametrize("method", ["cronbach_alpha", "test_retest", "split_half", "omega"])
def test_invalid_level_is_never_silently_replaced(method):
    out = run_analysis(scores(), plan_for(method, 1))
    assert out.get("result") is None and out["errors"]


def test_omega_fails_closed_on_invalid_and_partial_fits(monkeypatch):
    frame = scores()
    frame["b"] = frame["a"]
    with pytest.raises(ValueError, match="共线"):
        reliability.mcdonald_omega(frame, list(frame), n_bootstrap=0)
    with pytest.raises(ValueError, match="非负"):
        reliability.mcdonald_omega(frame, list(frame), n_bootstrap=-1)
    fit = Mock(side_effect=[(.8, False), (.7, False), (.9, False), ValueError(), ValueError()])
    monkeypatch.setattr(scale_stats, "omega_fit", fit)
    r = reliability.mcdonald_omega(scores(), list(frame), n_bootstrap=4)
    assert r.bootstrap_valid == 2 and "2/4" in r.warning and not r.has_interval


def test_thresholds_use_unrounded_coefficient(monkeypatch):
    import pingouin as pg
    monkeypatch.setattr(pg, "cronbach_alpha", lambda data: (.6996, np.array([.4, .8])))
    frame = scores()
    r = reliability.cronbach_alpha(frame, ["a","b"])
    assert r.alpha == .7 and r.estimate < .7
    card = build_card_from_output({"test_type":"cronbach_alpha", "result":r})
    assert "未达到" in card.plain_language_summary
    assert "偏低" in generate_interpretation({"result": r})

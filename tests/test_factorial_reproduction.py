"""Two fixed factors. Test numeric targets, real application routing and both download paths."""

import io
import shutil
import subprocess
import zipfile
from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.analysis.anova import two_way_anova
from src.analysis.result_card import build_card_from_output
from src.analysis.runner import run_analysis
from src.output.apa_tables import anova_result_table
from src.output.code_exporter import generate_reproducible_code
from src.output.formatter import _format_anova
from src.output.interpretation import generate_interpretation
from src.output.zip_exporter import build_deliverable_zip
from src.paper_writer.draft_bundle import PaperDraftBundle, PaperSection
from src.paper_writer.research_deliverable import ResearchDeliverableBundle
from src.parser.intent_resolver import AnalysisPlan

A, B, Y = "Class:1", "O'Brien", 'Measure "x"'


def data():
    return pd.DataFrame([(f"a{a}", f"b{b}", 8*a*b+r)
                         for a in (0, 1) for b in (0, 1) for r in (-1, 0, 1)], columns=[A, B, Y])


def test_relabel_never_changes_a_type_iii_main_effect():
    d = data()
    other = d.iloc[::-1].copy()
    other[B] = other[B].map({"b0": "z", "b1": "a"})
    for block in (d, other):
        r = two_way_anova(block, Y, A, B, confidence=.99)
        assert r.confidence_level == .99
        assert r.table["效应"].tolist() == ["A", "B", "AB", "error"]
        assert list(r.table["SS"]) == pytest.approx([48, 48, 48, 8])
        for row in r.table.iloc[:3].to_dict(orient="records"):
            assert row["F"] == pytest.approx(48)
            assert row["p"] == pytest.approx(stats.f.sf(48, 1, 8))
            assert row["ηp²"] == pytest.approx(6/7)
            assert row["置信区间"] == "[0.246, 0.924]"


def test_unequal_counts_independent_sum_contrast_fits():
    from statsmodels.formula.api import ols
    from statsmodels.stats.anova import anova_lm
    d = pd.concat([data(), data().iloc[[1, 2, 4, 5, 7, 7, 8]]], ignore_index=True)
    d.columns = ["a", "b", "y"]
    expected = anova_lm(ols("y ~ C(a, Sum)*C(b, Sum)", data=d).fit(), typ=3).iloc[1:]
    result = two_way_anova(d, "y", "a", "b")
    np.testing.assert_allclose(result.table.SS, expected.sum_sq, atol=1e-11)
    assert list(result.table["df"]) == [1, 1, 1, 15]


@pytest.mark.parametrize("policy", ["pairwise", "listwise", "mean_imputation", "drop_column"])
@pytest.mark.parametrize("lang", ["r", "python"])
def test_exported_scripts_and_paper_archive(tmp_path, monkeypatch, policy, lang):
    monkeypatch.chdir(tmp_path)
    d = data()
    d["aux"] = 1.
    d.loc[0, "aux"] = np.nan
    if policy == "mean_imputation":
        d.loc[3, Y] = 300
    d.loc[len(d)] = [" ", "b0", 12, 9.]
    plan = AnalysisPlan("factorial_anova", [Y], [A, B], missing_strategy=policy,
                        item_ranges={Y: (-2, 12)}, confidence_level=.99)
    out = run_analysis(d, plan)
    assert plan.test_type == "factorial_anova"
    assert out["test_type"] == "two_way_anova"
    r = out["result"]
    assert r.confidence_level == .99
    card = build_card_from_output(out)
    assert "99% CI" in card.apa_text and len(card.effect_sizes) == 3
    assert card.provenance["factorial_settings"]["missing_strategy"] == policy
    assert "99% CI" in anova_result_table(r).columns
    assert "99% CI" in _format_anova(r)
    assert "交互效应" in generate_interpretation(out)
    d.to_csv("data.csv", index=False)
    code = generate_reproducible_code(plan, out)[lang]
    assert "src.analysis" not in code
    if policy == "mean_imputation":
        paper = PaperDraftBundle(title="Study", source="test", sections={
            "results": PaperSection(name="results", markdown="results", source="test")})
        bundle = ResearchDeliverableBundle(project_id="test", title="Study", paper_bundle=paper,
                                           analysis_cards=[asdict(card)])
        with zipfile.ZipFile(io.BytesIO(build_deliverable_zip(bundle, mode="full"))) as z:
            filename = "reproduce/analysis." + ("py" if lang == "python" else "R")
            assert z.read(filename).decode() == code
    if lang == "python":
        state = {}
        exec(compile(code, "<download>", "exec"), state)
        main, comp = state["answer"], state["pairs"]
    else:
        exe = shutil.which("Rscript")
        if not exe:
            pytest.skip("Rscript unavailable")
        path = tmp_path / "check.R"
        path.write_text(code + '\nwrite.csv(answer,"main.csv",row.names=FALSE)\n'
                        'write.csv(pairs,"pairs.csv",row.names=FALSE)\n', encoding="utf8")
        subprocess.run([exe, "--vanilla", str(path)], cwd=tmp_path, check=True, timeout=30)
        main, comp = pd.read_csv("main.csv"), pd.read_csv("pairs.csv")
    assert main["n"].tolist() == [11 if policy == "listwise" else 12]*4
    assert main.term.tolist() == ["A", "B", "AB", "error"]
    for key, col in (("ss", "SS"), ("ms", "MS"), ("df", "df"), ("F", "F"), ("p", "p"), ("eta", "ηp²")):
        expected = pd.to_numeric(r.table[col], errors="coerce")
        np.testing.assert_allclose(main[key], expected, atol=1e-10)
    assert len(comp) == len(r.simple_effects) == 2
    for key, col in (("diff","均值差"),("t","t"),("df","df"),("holm","p (Holm)")):
        np.testing.assert_allclose(comp[key], r.simple_effects[col], atol=1e-10)


def test_zero_and_near_threshold_survive_rendering():
    d = data()
    d[Y] = np.tile([-1., 0., 1.], 4)
    plan = AnalysisPlan("two_way_anova", [Y], [A, B])
    out = run_analysis(d, plan)
    assert build_card_from_output(out).apa_text.count("不显著") == 3
    assert _format_anova(out["result"]).count("F = 0.000") == 3
    assert generate_interpretation(out).count("不显著") == 3
    for p in (.0499998, .0500002):
        q = d.copy()
        q[Y] += np.repeat([-1, 1, 1, -1], 3)*np.sqrt(stats.f.isf(p, 1, 8)/12)
        out = run_analysis(q, plan)
        result = out["result"]
        assert result.table["p"].iloc[2] == pytest.approx(p, abs=1e-10)
        assert (result.simple_effects is not None) == (p < .05)
        assert float(anova_result_table(result).rows[2]["p"]) == pytest.approx(p, abs=1e-10)
        assert ("交互效应不显著" in build_card_from_output(out).apa_text) == (p > .05)


def test_reject_invalid_layout_and_skip_unestimable_contrasts():
    d = data()
    for bad in (d.iloc[:9], d.iloc[::3], d.iloc[:6], d.assign(**{Y: 5})):
        with pytest.raises(ValueError):
            two_way_anova(bad, Y, A, B)
    with pytest.raises(ValueError):
        two_way_anova(d, Y, A, A)
    d.loc[[0, 1, 2, 6, 7, 8], Y] = 0
    r = two_way_anova(d, Y, A, B)
    assert r.simple_effects["固定水平"].tolist() == [B+"=b1"]
    assert r.simple_effects["p (Holm)"].iloc[0] < .05

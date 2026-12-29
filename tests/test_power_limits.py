"""Design limits and user-facing counts for the sample planning APIs."""
import math

import pytest
from scipy.stats import f, ncf

from src.experiment_design.power_analysis import (
    calculate_sample_size as sample, format_power_report, power_sensitivity_curve,
)


@pytest.mark.parametrize("kind", ["t_test", "t检验"])
def test_generic_t_honours_paired_option(kind):
    paired = sample(kind, .5, paired=True)
    assert (paired.test_type, paired.required_n, paired.df) == ("paired_t", 34, 33)
    assert sample(kind, .5).required_n == 128


@pytest.mark.parametrize("levels,effect,rho", [(6,.8,.5),(8,.4,.5),(3,.95,.5),(2,.4,-.2)])
def test_repeated_counts_people_once_and_checks_below_previous_lower_limit(levels, effect, rho):
    result = sample("rm_anova",effect,n_groups=levels,correlation=rho)
    assert result.solved
    n = result.required_n
    def check(m):
        d = (m - 1) * (levels - 1)
        return 1 - ncf.cdf(f.ppf(.95, levels-1, d), levels-1, d, m*levels*effect**2/(1-rho))
    assert n >= 2 and check(n) >= .8 and (n == 2 or check(n-1) < .8)
    assert result.actual_power == pytest.approx(check(n),abs=1e-10)
    report = format_power_report(result)
    assert "每组样本量" not in report and f"df2 = {(n-1)*(levels-1)}" in report


@pytest.mark.parametrize("kind,effect,args", [
    ("rm_anova",.25,{"correlation":1}), ("rm_anova",.25,{"correlation":-.5,"n_groups":3}),
    ("rm_anova",.25,{"n_groups":1}), ("rm_anova",.25,{"n_groups":2.5}),
    ("regression",.15,{"df":0}), ("regression",.15,{"df":1.1}),
    ("chisq",.3,{"df":0}), ("chisq",-.3,{}), ("chisq",.3,{"df":1.5}),
    ("correlation",1,{}), ("correlation",-1,{}), ("correlation",1.1,{}),
    ("factorial",.3,{"design":"2x1"}), ("factorial",-.3,{}),
    ("rm_anova",.25,{"alpha":float("nan")}), ("regression",.3,{"power":1}),
])
def test_invalid_design_fails_closed(kind,effect,args):
    result = sample(kind,effect,**args)
    assert not result.solved and result.failure_reason and math.isnan(result.actual_power)
    assert result.required_n == result.required_per_group == 0
    assert "所需总样本量" not in format_power_report(result)


def test_full_width_and_alternative_factor_notations():
    for text in ("2×3", " 2 X 3 ", "2*3"):
        r = sample("factorial",.25,design=text)
        assert (r.n_groups,r.required_per_group,r.required_n,r.df) == (6,27,162,2)


def test_feasible_lower_edge_is_not_a_solver_failure():
    factorial = sample("factorial",.8,design="2x2x2x2")
    assert factorial.solved and factorial.required_n == 32
    assert sample("correlation",.99).required_n == sample("correlation",-.99).required_n == 5
    assert sample("chisq",2,df=8).required_n == 10
    # With df=(2,2) and alpha=.05 the critical F is 19. The power at
    # N=5 is 1 - .95 exp(-5 f² / 40), below .8 at f²=10 and above at 20.
    assert sample("regression",10,df=2).required_n == 6
    edge = sample("regression",20,df=2)
    assert edge.required_n == 5
    assert edge.actual_power == pytest.approx(1 - .95 * math.exp(-2.5))


def test_sensitivity_table_preserves_invalid_rows_without_claiming_zero_samples():
    curve = power_sensitivity_curve("correlation", [.3,.99,1.2])
    assert curve["可解"].tolist() == [True,True,False]
    assert curve["所需总样本量 N"].iloc[:2].tolist() == [85,5]
    assert curve["所需总样本量 N"].isna().iloc[-1]


def test_numerical_failure_is_not_reported_as_a_t_distribution_error(monkeypatch):
    monkeypatch.setattr("scipy.stats.ncf.sf",lambda *a: math.nan)
    result = sample("rm_anova",.3,n_groups=3)
    assert not result.solved and "非中心 t" not in result.failure_reason

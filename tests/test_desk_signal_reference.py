"""Pooled signal detection, input validation and software-independent exports."""

import contextlib
import io
import time
import zipfile
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.analysis.experimental import compute_sdt, compute_sdt_dataframe
from src.desk.engine import analyze, generate_run_code
from src.desk.publication import export_file
from src.desk.r_reference import export_csv
from tests.test_desk_categorical_reference import _run
from tests.test_desk_paper_round2 import project, reviewed


def _spec(names="abcd"):
    return {"method": "sdt", "variables": list(names), "groups": [], "options": {}}


def _r_code(spec):
    return generate_run_code({"plan": spec, "result": {}}, "r")


def test_extreme_rates_keep_positive_likelihood_and_all_six_outputs(tmp_path):
    names = ["击中（H）", "漏报", "虚报", "正确拒绝"]
    spec = _spec(names)
    df = pd.DataFrame([[600000, 0, 5, 20], [400000, 0, 499995, 499980]], columns=names)
    fit = analyze(df, spec)
    info = fit["statistics"]
    z = stats.norm.isf(.5/1000001)
    beta = stats.norm.pdf(z)/stats.norm.pdf(0.)
    assert info["hit_rate"] == 1000000.5/1000001 < 1.
    assert info["fa_rate"] == .5
    assert info["beta"] == pytest.approx(beta, rel=2e-13, abs=0)
    assert info["d_prime"] == pytest.approx(z)
    assert info["criterion_c"] == pytest.approx(-z/2)
    assert fit["unit"] == "频数记录" and fit["n"] == 2
    assert len(fit["tables"][0]["rows"]) == 8
    assert "四位小数" not in str(fit["warnings"])
    _run(tmp_path, _r_code(spec), export_csv(df, spec), f"""
stopifnot(h<1,h>0,f==.5,answer$records==2)
stopifnot(abs(answer$beta/{beta}-1)<1e-12)
near(answer$d_prime,{z})
near(answer$criterion_c,{-z/2})
near(answer$a_prime,{info['a_prime']})
""")


def test_distinct_near_half_rates_even_when_binary64_probabilities_agree(tmp_path):
    x = 240000000000
    row = [x, x+1, x+1, x+2]
    df = pd.DataFrame([row], columns=list("abcd"))
    h = Fraction(2*x+1, 4*x+4)
    f = Fraction(2*x+3, 4*x+8)
    assert h < f and float(h) == float(f)
    target = float(h-f)*np.sqrt(2*np.pi)
    fit = analyze(df, _spec())
    assert fit["statistics"]["d_prime"] == pytest.approx(target, rel=2e-12, abs=0)
    _run(tmp_path, _r_code(_spec()), export_csv(df, _spec()),
         f"stopifnot(answer$d_prime<0,abs(answer$d_prime/({target})-1)<1e-11)")


def test_reversing_classification_preserves_small_area():
    n = 500000000000
    a = compute_sdt(0, n, n, 0)
    b = compute_sdt(n, 0, 0, n)
    tiny = Fraction(1, 2*(n+1))
    target = tiny/(2*(1-tiny))
    assert a.a_prime == pytest.approx(float(target), rel=1e-14, abs=0)
    assert b.a_prime < 1 and b.a_prime + a.a_prime == pytest.approx(1.)
    assert a.criterion_c == b.criterion_c == 0
    assert a.d_prime == -b.d_prime
    assert a.beta == b.beta == 1


@pytest.mark.parametrize("bad", [True, np.bool_(False), np.nan, np.inf, -np.inf, -1, .25,
                                 "1.0000000000000001", "1e-500", "", None, "=1+2"])
def test_reject_invalid_rows_instead_of_changing_trial_totals(bad):
    with pytest.raises(ValueError):
        compute_sdt(bad, 1, 2, 3)
    df = pd.DataFrame({"a": pd.Series([2, bad], dtype=object),
                       "b": [3, 1], "c": [2, 3], "d": [5, 6]})
    with pytest.raises(ValueError):
        analyze(df, _spec())
    with pytest.raises(ValueError):
        export_csv(df, _spec())
    with pytest.raises(ValueError):
        compute_sdt_dataframe(df, *list("abcd"))


@pytest.mark.parametrize("bad", ["", "1.0000000000000001", "True", "1000000000000", "-1"])
def test_r_stops_on_modified_or_incomplete_inputs(tmp_path, bad):
    raw = f"a,b,c,d\n10,2,3,15\n{bad},5,2,3\n".encode()
    head = _r_code(_spec()).split("answer <- signal_pool(d)")[0]
    _run(tmp_path, head, raw, """
status <- tryCatch({signal_pool(d); FALSE},error=function(e) TRUE)
stopifnot(status)
""")


def test_finite_limits_valid_integers_and_zero_trials(tmp_path):
    frame = pd.DataFrame([["  +4.0", "-0", "01", "2e1"]], columns=list("abcd"))
    info = analyze(frame, _spec())["statistics"]
    assert (info["signal_trials"], info["noise_trials"]) == (4, 21)
    data = export_csv(frame, _spec())
    assert b"+4" not in data
    _run(tmp_path, _r_code(_spec()), data,
         "stopifnot(answer$signal_trials==4,answer$noise_trials==21)")
    for row in ([0, 0, 1, 2], [1, 2, 0, 0], [10**12, 0, 0, 1]):
        with pytest.raises(ValueError):
            analyze(pd.DataFrame([row], columns=list("abcd")), _spec())
    with pytest.raises(ValueError):
        compute_sdt(1, 1, 1, 1, correction="typo")
    assert compute_sdt(0, 10, 10, 0, correction="half_trial").hit_rate == .05


def test_signal_download_and_paper_zip_use_the_same_pooled_counts(tmp_path):
    from tests.test_desk_integration import change, desk
    from tests.test_desk_integration import project as make_project

    x = np.arange(12, dtype=float)
    frame = pd.DataFrame({"a": x, "b": x+4, "c": x, "d": x, "unrelated": "private_extra"})
    spec = _spec()
    with contextlib.contextmanager(desk.__wrapped__)(tmp_path) as client:
        p, base, study = make_project(client)
        reply = client.post(study+"/import", data={"revision": p["revision"]},
                            files={"file": ("signal.csv", frame.to_csv(index=False).encode())})
        assert reply.is_success
        p = reply.json()
        ds = p["studies"][0]["datasets"][0]
        p = change(client, study+"/runs", p, request_id="sdt-precision",
                   version_id=ds["active_version_id"], dataset_id=ds["id"], plan=spec)
        run = p["studies"][0]["runs"][0]
        limit = time.monotonic()+20
        while run["status"] in ("running", "queued") and time.monotonic()<limit:
            time.sleep(.05)
            run = client.get(base).json()["studies"][0]["runs"][0]
        assert run["status"] == "success", run.get("error")
        url = study+"/runs/"+run["id"]
        syntax = client.get(url+"/syntax/r")
        data = client.post(url+"/r-input")
        assert syntax.is_success and data.is_success
    assert b"private_extra" not in data.content and b"unrelated" not in data.content
    paper = project()
    paper["studies"][0]["runs"][0].update(plan=run["plan"], result=run["result"])
    contents, _, _ = export_file(reviewed(paper), "zip")
    with zipfile.ZipFile(io.BytesIO(contents)) as archive:
        code = archive.read("code/analysis-1.R").decode("utf8")
        assert "log-linear" in archive.read("analysis-records.json").decode("utf8")
    assert code == syntax.json()["code"]
    assert run["result"]["n"] == 12
    _run(tmp_path, code, data.content, """
stopifnot(answer$records==12,answer$signal_trials==180,answer$noise_trials==132)
near(h,66.5/181)
near(f,.5)
stopifnot(answer$beta>0,answer$a_prime<.5)
""")

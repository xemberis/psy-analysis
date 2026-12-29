"""Execute the actual exported R reference files on non-sensitive fixtures only."""

import os
from pathlib import Path
import shutil
import subprocess

import pandas as pd
import pytest

from src.desk.engine import generate_code
from src.desk.r_reference import export_csv


def test_projection_rejects_spreadsheet_expressions_and_ignores_other_columns():
    data = pd.DataFrame({"组": ["=1+1", "A"], "值": [2, 3], "身份": ["甲", "乙"]})
    spec = {"method": "descriptive", "variables": ["值"]}
    assert export_csv(data, spec).decode() == '"值"\n"2"\n"3"\n'
    with pytest.raises(ValueError, match="公式"):
        export_csv(data, {**spec, "groups": ["组"]})


def test_independent_r_reference(tmp_path):
    rscript = os.getenv("PSY_RSCRIPT") or shutil.which("Rscript")
    if not rscript:
        rscript = next(
            (Path(os.getenv("LOCALAPPDATA", ".")) / "Programs" / "R").glob(
                "R-*/bin/Rscript.exe"
            ),
            None,
        )
    if not rscript:
        pytest.skip("Independent R not installed")
    df = pd.DataFrame(
        {
            "压力 (X)": [1, 2, 3, 4, 5],
            "Y": [2, 1, 4, 3, 5],
            "z": [4, 1, 4, 5, 2],
            "id": ["01", "01", "02", "02", "02"],
            "b": ["A", "B", "A", "B", "B"],
            "n": [1, 1, 2, 1, 5],
            "private": ["do-not-export"] * 5,
        }
    )
    x = "压力 (X)"
    cases = {
        "pearson": (
            [x, "Y"],
            [],
            "stopifnot(abs(results[[1]]$estimate-.8)<1e-12,results[[1]]$parameter==3)",
        ),
        "spearman": ([x, "Y"], [], "stopifnot(abs(results[[1]]$estimate-.8)<1e-12)"),
        "test_retest": ([x, "Y"], [], "stopifnot(abs(results[[1]]$estimate-.8)<1e-12, results[[1]]$N==10)"),
        "regression": (
            ["Y", x],
            [],
            "stopifnot(abs(coef(fit)[2]-.8)<1e-12,abs(coef(fit)[1]-.6)<1e-12)",
        ),
        "reliability": ([x, "Y"], [], "stopifnot(abs(alpha-8/9)<1e-12)"),
        # SciPy's independent Shapiro-Wilk result for 1:5. The two implementations
        # use slightly different approximations for the normal scores.
        "normality_test": ([x], [], "near(checked[[1]]$statistic, .98676215545, 1e-7)"),
        "descriptive": ([x, "Y"], [], "stopifnot(mean(d[[1]])==3, var(d[[1]])==2.5)"),
        "sdt": ([x, "Y", "z", "n"], [], "stopifnot(h==.5,abs(f-16.5/27)<1e-12)"),
        "partial_corr": ([x, "Y"], [], "near(ans, .8/sqrt(1-1/27))"),
        "fisher_exact": (
            ["id", "b"],
            [],
            "stopifnot(identical(rownames(tab),c('01','02'))); near(checked$p.value, 1)",
        ),
        "chi_square": (
            ["id", "b"],
            [],
            (
                "stopifnot(tab[2,2]==2,answer$yates); near(answer$raw,5/36); "
                "near(answer$effect,1/6); near(checked$statistic,0); near(checked$p.value,1)"
            ),
        ),
        "friedman": ([x, "Y", "z"], [], "near(checked$statistic, 6/17)"),
        "wilcoxon": ([x, "z"], [], "near(checked$statistic, 6.5)"),
        "paired_ttest": ([x, "z"], [], "near(checked$statistic, -1/sqrt(26))"),
        "one_sample_ttest": ([x], [], "near(checked$statistic, sqrt(18))"),
    }

    # Groups {1,2} and {3,4,5}. Mean difference -2.5, SS_between=7.5,
    # SS_within=2.5. Compute reference limits independently of the exporter.
    for key, check in {
        "ttest": "near(checked$statistic,-3); near(welch$statistic,-sqrt(75/7))",
        "anova": "near(checked[[1]][['F value']][1],9)",
        "welch_anova": "near(checked$statistic,75/7)",
        "levene_test": "near(checked[['F value']][1],.15)",
        "mann_whitney": "near(checked$statistic,0)",
        "kruskal_wallis": "near(checked$statistic,3)",
    }.items():
        cases[key] = (
            [x],
            ["id"],
            "stopifnot(identical(levels(g),c('01','02'))); " + check,
        )
    master = []
    for name, (vars_, groups, check) in cases.items():
        settings = {"covariates": ["z"]} if name == "partial_corr" else {}
        plan = dict(method=name, variables=vars_, groups=groups, options=settings)
        folder = tmp_path / name
        folder.mkdir()
        code = generate_code(plan, "r")
        # Retest requires ten complete pairs. Repeating each (x, Y) once keeps r = .8.
        fixture = pd.concat([df, df], ignore_index=True) if name == "test_retest" else df
        payload = export_csv(fixture, plan)
        assert b"do-not-export" not in payload
        (folder / "data.csv").write_bytes(payload)
        (folder / "check.R").write_text(
            "near <- function(x,y,tol=1e-9) stopifnot(length(x)==1L, is.finite(x), abs(x-y)<tol)\n"
            + "checked <- {\n"
            + code
            + "\n}\n"
            + check
            + "\n",
            encoding="utf-8",
        )
        master.append(
            f"cat('{name}\\n'); source('{name}/check.R',local=new.env(),chdir=TRUE,encoding='UTF-8')"
        )
    (tmp_path / "run.R").write_text("\n".join(master), encoding="utf-8")
    env = os.environ.copy()
    # Windows R falls back to 7-bit C for inherited POSIX C.UTF-8. Use the
    # Windows user locale for this subprocess only, retaining real overrides.
    if os.name == "nt":
        for key in ("LC_ALL", "LC_CTYPE", "LANG"):
            if env.get(key, "").lower() in {"c.utf-8", "c.utf8"}:
                env.pop(key)
    proc = subprocess.run(
        [str(rscript), "--vanilla", "run.R"],
        cwd=tmp_path,
        capture_output=True,
        env=env,
        timeout=40,
    )
    assert proc.returncode == 0, (
        proc.stdout[-1200:].decode(errors="replace"),
        proc.stderr[-1000:].decode(errors="replace"),
    )

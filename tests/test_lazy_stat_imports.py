"""Fresh-process checks for deferred estimators and the legacy sklearn shim."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def fresh(code):
    env = os.environ.copy()
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        env[key] = "1"
    with tempfile.TemporaryDirectory() as folder:
        home = Path(folder)
        env.update(
            PSY_ANALYSIS_HOME=str(home / "sandbox"),
            PSY_ANALYSIS_ARCHIVE_DIR=str(home / "archive"),
            PSY_ANALYSIS_LOG_DIR=str(home / "logs"),
            PYTHONIOENCODING="utf-8",
        )
        result = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", "-c", code],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=45,
            check=False,
        )
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads(result.stdout.splitlines()[-1])


def test_importing_analysis_package_does_not_load_numeric_dependencies():
    result = fresh(
        "import sys,json; import src.analysis; print(json.dumps([n for n in ['numpy','pandas','sklearn','semopy'] if n in sys.modules]))"
    )
    assert result == []


def test_registry_does_not_import_unrelated_estimators_or_plotting():
    result = fresh(
        "from src.analysis import runner; import sys,json; print(json.dumps([n for n in ['sklearn','semopy','plotly.graph_objects','src.analysis.hlm','src.analysis.factor_analysis','src.analysis.sem'] if n in sys.modules]))"
    )
    assert result == []


def test_method_picker_does_not_import_scipy_or_reference_generators():
    result = fresh("""
import sys,json
from src.desk.engine import catalog, compatibility
methods = [m['id'] for m in catalog()]
assert 'repeated_anova' in methods and compatibility()['pearson_corr'] == 'pearson'
print(json.dumps([mod for mod in ('scipy.stats','src.output.within_reference') if mod in sys.modules]))
""")
    assert result == []


def test_full_pearson_path_is_correct_without_optional_estimators(tmp_path):
    result = fresh("""
import json,sys,time
start=time.perf_counter()
import pandas as pd
from src.desk.engine import analyze
output=analyze(pd.DataFrame({'x':[1,2,3,4,5],'y':[2,1,4,3,5]}),{'method':'pearson','variables':['x','y']})
table=next(t for t in output['tables'] if t['title']=='相关矩阵 (r)')
print(json.dumps({'elapsed':time.perf_counter()-start,'r':table['rows'][0][2],'n':output['n'],'loaded':[name for name in ['sklearn','semopy','plotly.graph_objects','src.analysis.hlm'] if name in sys.modules]}))
""")
    assert result["r"] == pytest.approx(0.8, abs=1e-12)
    assert result["n"] == 5
    assert result["loaded"] == []
    (tmp_path / "pearson-loading.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )


def test_importing_result_dataclasses_does_not_load_semopy():
    result = fresh(
        "from src.analysis.cfa import CFAResult; from src.analysis.sem import SEMResult; import sys,json; print(json.dumps({'loaded':'semopy' in sys.modules,'types':[CFAResult().test_type,SEMResult().test_type]}))"
    )
    assert result == {"loaded": False, "types": ["cfa", "sem"]}


def test_deferred_legacy_module_attribute_patches_real_module():
    result = fresh("""
import json,sys
from src.analysis import runner
before='src.analysis.ttest' in sys.modules
from src.analysis import ttest
old=ttest.independent_ttest
sentinel=lambda *a,**k:'sentinel'
runner.ttest.independent_ttest=sentinel
assert ttest.independent_ttest is sentinel
runner.ttest.independent_ttest=old
print(json.dumps({'before':before,'restored':ttest.independent_ttest is old}))
""")
    assert result == {"before": False, "restored": True}


def test_factor_analysis_still_installs_and_uninstalls_cached_sklearn_aliases():
    result = fresh("""
import json,numpy as np,pandas as pd
# Importing third-party FA first caches sklearn.check_array in its own module.
import factor_analyzer.factor_analyzer as fa
original=fa.check_array
from src.analysis.factor_analysis import exploratory_factor_analysis
from src.analysis import _sklearn_compat as shim
rng=np.random.default_rng(842)
latent=rng.normal(size=105)
df=pd.DataFrame({f'q{i}':latent+rng.normal(scale=.7,size=105) for i in range(4)})
fitted=exploratory_factor_analysis(df,list(df),n_factors=1)
assert fitted.n_cases==105 and fitted.loadings is not None
shim.uninstall()
assert fa.check_array is original
shim.install()
from sklearn.utils.validation import check_array
check_array(np.array([[1.,2.],[3.,4.]]),force_all_finite=True)
print(json.dumps({'n':fitted.n_cases,'factors':fitted.n_factors,'shape':list(fitted.loadings.shape)}))
""")
    assert result["n"] == 105
    assert result["factors"] == 1
    assert result["shape"][0] == 4

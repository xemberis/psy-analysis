"""Offline checks against the R and Python scripts actually shipped with a paper."""

import csv
import io
import json
import zipfile
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from docx import Document

from src.desk.engine import analyze, generate_code
from src.desk.experiment.schema import clean_jspsych_design
from src.desk.publication import draft_sections, export_file, fingerprint, paper_status
from src.desk.r_reference import export_csv
from src.desk.tables import transform
from tests.test_desk_categorical_reference import _run


def factorial(a=3, b=3):
    cols = [f"测量{i+1}-{j+1}" for i in range(a) for j in range(b)]
    frame = pd.DataFrame(np.random.default_rng(29).integers(1, 30, (14, a*b)), columns=cols)
    frame.iloc[:, 1] += 30
    frame.iloc[:, -1] += 5 if (a,b) == (2,2) else 25
    frame["unselected"] = "never-include-this"
    return frame, dict(
        method="two_way_rm_anova", variables=cols, groups=[],
        options=dict(factor_a_name="负荷", factor_b_name="干扰",
                     factor_a_levels=["低", "中", "高"][:a],
                     factor_b_levels=["甲", "乙", "丙"][:b], confidence=.9),
    )


def manuscript(plan, result, *, design=None, versions=None):
    versions = versions or [dict(id="v")]
    ds = dict(id="ds", name="模拟测量", active_version_id=versions[-1]["id"], versions=versions, synthetic=True)
    run = dict(id="run", plan=plan, status="success", result=result, dataset_id="ds", version_id=ds["active_version_id"])
    study = dict(id="s", name="合成样例", runs=[run], datasets=[ds], designs=[])
    if design:
        study["designs"].append(design)
        ds["collection_design_id"] = design["id"]
    project = dict(id="demo", name="实验统计复核", synthetic=True, studies=[study], paper=dict(refs=["run"]))
    project["paper"].update(sections=draft_sections(project), review_fingerprint=fingerprint(project))
    return project


@pytest.mark.parametrize("a,b", [(2,2), (2,3), (3,2), (3,3)])
def test_exported_r_error_strata_gg_effect_sizes_and_all_comparisons(tmp_path, a, b):
    frame, plan = factorial(a, b)
    frame.loc[14, plan["variables"]] = np.nan
    frame.loc[15, plan["variables"]] = np.inf
    fit = analyze(frame, plan)
    assert fit["n"] == 14 and fit["preprocessing"]["excluded"] == 2
    z = export_file(manuscript(plan, fit), "zip")[0]
    with zipfile.ZipFile(io.BytesIO(z)) as files:
        script = files.read("code/analysis-1.R").decode()
        assert script == generate_code(plan, "r")
    data = export_csv(frame, plan)
    assert b"never-include-this" not in data
    _run(tmp_path, script, data, """
stopifnot(all(answer$n == 14), !is.null(comparisons))
if (.Platform$OS.type == "windows") invisible(Sys.setlocale("LC_CTYPE",".UTF-8"))
write.csv(answer,"effects.csv",row.names=FALSE)
write.csv(cells,"cells.csv",row.names=FALSE,fileEncoding="UTF-8")
write.csv(comparisons,"pairs.csv",row.names=FALSE,fileEncoding="UTF-8")
""")
    effects = pd.read_csv(tmp_path / "effects.csv")
    reference = effects.drop(columns="n").to_numpy()
    observed = np.array([row[1:] for row in fit["tables"][0]["rows"]])
    np.testing.assert_allclose(observed, reference, rtol=1e-9, atol=1e-25)
    assert "90% 同时CI下限" in fit["tables"][2]["columns"]
    for name, table in zip(["cells", "pairs"], fit["tables"][1:], strict=True):
        ref = pd.read_csv(tmp_path / f"{name}.csv")
        rows = table["rows"]
        assert [r[:3] for r in rows] == ref.iloc[:, :3].values.tolist()
        np.testing.assert_allclose([r[3:] for r in rows], ref.iloc[:, 3:].to_numpy(), rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("options", [
    {"factor_a_name": "干扰"}, {"factor_b_levels": ["甲", "甲 ", "乙"]},
    {"factor_a_levels": ["低", None, "高"]}, {"confidence": 1.5}, {"confidence": True},
])
def test_ambiguous_or_invalid_design_is_rejected(options):
    frame, plan = factorial()
    plan["options"].update(options)
    with pytest.raises(ValueError):
        analyze(frame, plan)
    with pytest.raises(ValueError):
        generate_code(plan, "r")


def test_bad_numeric_input_is_not_silently_discarded():
    frame, plan = factorial()
    frame["测量1-1"] = frame["测量1-1"].astype(object)
    frame.loc[0, "测量1-1"] = "bad"
    with pytest.raises(ValueError, match="非数值"):
        analyze(frame, plan)
    with pytest.raises(ValueError, match="非数值"):
        export_csv(frame, plan)


def test_epsilon_invariant_to_units_and_origin_and_ci_responds_to_level():
    frame, plan = factorial()
    data = frame[plan["variables"]]
    fit = analyze(data, plan)
    for converted in (data + 10**14, data * 1e-91, data * 1e90):
        check = analyze(converted, plan)
        assert check["statistics"] == pytest.approx(fit["statistics"], rel=1e-10, abs=1e-26)
    plan["options"]["confidence"] = .99
    wider = analyze(data, plan)
    assert wider["statistics"] == fit["statistics"]
    for r, s in zip(fit["tables"][2]["rows"], wider["tables"][2]["rows"], strict=True):
        assert r[:-2] == s[:-2] and s[-2] < r[-2] < r[-1] < s[-1]


def test_degenerate_and_non_significant_interactions_do_not_trigger_comparisons(tmp_path):
    frame, plan = factorial(2, 2)
    data = frame[plan["variables"]].copy()
    data.iloc[:, 2:] = data.iloc[:, :2].values
    fit = analyze(data, plan)
    assert len(fit["tables"]) == 2 and fit["statistics"]["f_ab"] is None
    _run(tmp_path, generate_code(plan, "r"), export_csv(data, plan), """
stopifnot(all(is.na(answer$f[c(1,3)])), is.finite(answer$f[2]), is.null(comparisons))
""")
    symmetric = pd.concat([frame[plan["variables"]], -frame[plan["variables"]]], ignore_index=True)
    null = analyze(symmetric, plan)
    assert null["statistics"]["p_ab"] == pytest.approx(1) and len(null["tables"]) == 2


def test_export_content_legacy_refresh_and_python_replay(tmp_path, monkeypatch):
    import html
    import runpy

    frame, plan = factorial()
    frame = frame.astype({plan["variables"][0]: float})
    frame.loc[0, plan["variables"][0]] = np.inf
    fit = analyze(frame, plan)
    fit["summary"] = "过期摘要"
    project = manuscript(plan, fit)
    project["paper"]["sections"]["discussion"] = "手写讨论保持不变"
    original = deepcopy(project)
    sections = project["paper"]["sections"]
    methods, results = sections["methods"], sections["results"]
    assert "低、中、高" in methods and "甲、乙、丙" in methods and "被试内" in methods
    assert "Greenhouse" in methods and "排除不完整观测 1 人" in methods
    assert "全部 9 对" in methods and "90% 同时置信区间" in methods
    assert "完整被试 N = 13" in results and "过期摘要" not in results
    assert "交互效应（GG 校正）" in results
    md = export_file(project, "markdown")[0].decode()
    web = html.unescape(export_file(project, "html")[0].decode())
    word = Document(io.BytesIO(export_file(project, "docx")[0]))
    with zipfile.ZipFile(io.BytesIO(export_file(project, "zip")[0])) as files:
        bundle = Document(io.BytesIO(files.read("manuscript.docx")))
        assert md == files.read("manuscript.md").decode()
        for doc in [word, bundle]:
            text = "\n".join(p.text for p in doc.paragraphs)
            for section in (results, methods, "手写讨论保持不变"):
                assert section in md and section in web and section in text
            assert "合成演练" in text
            # Word splits wide tables into panels and repeats the first column.
            panels = iter(doc.tables)
            for table in fit["tables"]:
                cols = table["columns"]
                for start in range(1, len(cols), 8):
                    idx = [0, *range(start, min(start+8, len(cols)))]
                    expected = [["—" if row[i] is None else str(row[i]) for i in idx]
                                for row in [cols, *table["rows"]]]
                    actual = [[c.text for c in row.cells] for row in next(panels).rows]
                    assert actual == expected
            assert next(panels, None) is None
        record = json.loads(files.read("analysis-records.json"))[0]["result"]
        assert record["summary"] in results and record["summary"] != "过期摘要"
        assert record["tables"] == fit["tables"]
        for i, table in enumerate(record["tables"], 1):
            content = files.read(f"tables/analysis-1-table-{i}.csv").decode("utf-8-sig")
            assert list(csv.reader(io.StringIO(content))) == [
                [str(value) if value is not None else "" for value in row]
                for row in [table["columns"], *table["rows"]]]
        assert "data.parquet" not in files.namelist() and "data.csv" not in files.namelist()
        (tmp_path / "run.py").write_bytes(files.read("code/analysis-1.py"))
    frame.to_parquet(tmp_path / "data.parquet", engine="pyarrow")
    monkeypatch.chdir(tmp_path)
    replay = runpy.run_path("run.py")["result"]
    assert replay["summary"] == record["summary"] and replay["tables"] == record["tables"]
    assert project == original


def test_contradictory_historical_f_blocks_export_but_valid_null_row_survives():
    frame, plan = factorial()
    fit = analyze(frame, plan)
    project = manuscript(plan, fit)
    first = fit["tables"][0]["rows"][0]
    first[5:7] = [None, 0.]
    first[8] = 0.
    assert "F 缺失" in paper_status(project)["issues"][0]["reason"]
    with pytest.raises(ValueError, match="失效结果"):
        export_file(project, "zip")
    first[6] = first[8] = None
    assert "不可检验" in draft_sections(project)["results"]


def test_extreme_or_threshold_p_values_are_not_misreported():
    from src.desk.publication import _draft_summary

    frame, plan = factorial()
    fit = analyze(frame, plan)
    for row, value in zip(fit["tables"][0]["rows"], (0.0, .04999999, .05000001), strict=True):
        row[8] = value
    summary = _draft_summary(plan, fit)
    assert "p < .001" in summary and "p < .05" in summary and "p > .05" in summary
    assert "p = 0" not in summary


def _go_trials():
    rows = []
    for pid, (hits, alarms) in enumerate([(6,0), (4,1), (3,1), (5,0), (2,2), (5,1)]):
        for i in range(8):
            target = i < 6
            pressed = i < hits if target else i < 6+alarms
            outcome = (("hit" if pressed else "miss") if target else
                       ("false_alarm" if pressed else "correct_rejection"))
            rows.append(dict(participant_id=f"p{pid}", collection_status="completed", paradigm="go_nogo",
                             condition="Go" if target else "No-Go", practice=False, outcome=outcome,
                             correct=target == pressed, timed_out=target and not pressed,
                             rt_ms=400+i*10 if pressed else None, response="j" if pressed else None,
                             visibility_hidden_count=0))
    design = clean_jspsych_design(dict(engine="jspsych_v8", title="反应抑制", paradigm="go_nogo",
                                       blocks=1, formal_trials=8, practice_trials=0))
    return design, pd.DataFrame(rows)


def test_trial_metrics_sdt_and_two_sided_t_against_base_r(tmp_path):
    design, raw = _go_trials()
    contract = design["design_contract"]
    rules = {"trial_metrics": contract["recommended_cleaning"]}
    wide, summary = transform(raw, rules)
    spec = contract["recommended_analyses"][1]
    assert "双侧" in spec["label"] and "高于" not in spec["label"]
    fit = analyze(wide, spec)
    p = manuscript(spec, fit, design=design, versions=[dict(id="v", rules=rules, summary=summary)])
    note = p["paper"]["sections"]["methods"]
    assert "双侧检验，检验值为 0" in note and "分子加 0.5" in note and "分母加 1" in note
    assert "纳入统计 48 个试次，其中有效反应时 25 个" in note
    assert "各被试各条件" in note and "未按键" in note
    _run(tmp_path, """
d <- read.csv('data.csv')
v <- t(sapply(split(d,d$participant_id),function(m){
  h <- sum(m$outcome=='hit')
  fa <- sum(m$outcome=='false_alarm')
  hits <- (h+.5)/(sum(m$condition=='Go')+1)
  far <- (fa+.5)/(sum(m$condition=='No-Go')+1)
  c(hits,far,qnorm(hits)-qnorm(far),-(qnorm(hits)+qnorm(far))/2,
    mean(m$rt_ms[m$outcome=='hit']),h/6,1-h/6,1-fa/2)
}))
write.csv(v,'sdt.csv',row.names=FALSE)
tfit <- t.test(v[,3],mu=0)
write.csv(data.frame(t=unname(tfit$statistic),p=tfit$p.value,lo=tfit$conf.int[1],
                     hi=tfit$conf.int[2]),'t.csv',row.names=FALSE)
""", raw.to_csv(index=False).encode(), "")
    actual = wide[["击中率", "虚报率", "灵敏度_d_prime", "判断标准_c", "Go_平均RT",
                   "Go_正确率", "Go_遗漏率", "No-Go_正确率"]]
    np.testing.assert_allclose(actual.to_numpy(), pd.read_csv(tmp_path / "sdt.csv"), rtol=1e-12, atol=1e-14)
    ref = pd.read_csv(tmp_path / "t.csv").iloc[0]
    stats = fit["statistics"]
    assert stats["t_statistic"] == pytest.approx(ref["t"], abs=.00051)
    assert stats["p_value"] == pytest.approx(ref.p, rel=1e-11)
    assert [stats["ci_lower"],stats["ci_upper"]] == pytest.approx([ref.lo,ref.hi])
    p["synthetic"] = False
    with pytest.raises(ValueError, match="合成演练"):
        export_file(p, "zip")


def test_methods_use_effective_rules_and_omit_unavailable_metrics():
    design, raw = _go_trials()
    tm = dict(subject="participant_id", rt="rt_ms", condition="condition",
              metrics=["rt_mean","accuracy","sdt"],
              differences=[dict(name="不存在的差值", left="missing", right="Go_平均RT")])
    rules = dict(trial_metrics=tm)
    wide, summary = transform(raw.drop(columns=["outcome"]), rules)
    assert "灵敏度_d_prime" not in wide and "不存在的差值" not in wide
    assert len([w for w in summary["warnings"] if "未生成" in w]) == 2
    plan = dict(method="descriptive", variables=["Go_平均RT"], groups=[], options={})
    p = manuscript(plan, analyze(wide, plan), design=design, versions=[dict(id="v", rules=rules, summary=summary)])
    note = p["paper"]["sections"]["methods"]
    assert "Hautus" not in note and "不存在的差值" not in note and "遗漏率" not in note
    assert "200–2000 ms" in note and "仅纳入完整作答记录" in note and "各被试各条件" in note


def test_only_corrected_interaction_triggers_followups(tmp_path):
    # Rank-one covariance gives epsilon = 1/2. The two decisions differ.
    _, plan = factorial(2, 3)
    v = np.arange(8, dtype=float) - 3.5
    z = v + 2 * v.std(ddof=1) / np.sqrt(8)
    df = pd.DataFrame(np.column_stack([v, v, v, v+z, v-z, v]), columns=plan["variables"])
    fit = analyze(df, plan)
    effect = fit["tables"][0]["rows"][2]
    assert effect[5] == pytest.approx(4) and effect[7] == pytest.approx(.5)
    assert effect[6] < .05 < effect[8]
    assert len(fit["tables"]) == 2 and "Bonferroni" not in manuscript(plan, fit)["paper"]["sections"]["methods"]
    _run(tmp_path, generate_code(plan, "r"), export_csv(df, plan), """
near(answer$f[3],4)
near(answer$eps[3],.5)
stopifnot(answer$p[3]<.05, answer$report_p[3]>.05, is.null(comparisons))
""")


def test_unestimable_pair_keeps_its_place_in_the_bonferroni_family(tmp_path):
    frame, plan = factorial(2, 2)
    frame.iloc[:, 2] = frame.iloc[:, 0] + 5
    fit = analyze(frame, plan)
    pairs = fit["tables"][2]["rows"]
    assert pairs[0][4] is None and pairs[0][-2:] == [None, None]
    assert pairs[1][7] == pytest.approx(2*pairs[1][6], rel=1e-12, abs=0)
    _run(tmp_path, generate_code(plan, "r"), export_csv(frame, plan), """
stopifnot(is.na(comparisons$t[1]), is.na(comparisons$lower[1]))
near(comparisons$bonferroni[2],2*comparisons$p[2])
""")


def test_two_way_rm_zip_replays_nearly_constant_but_estimable_difference(tmp_path):
    from statistics import mean, stdev

    from scipy.stats import t

    _, plan = factorial(2, 2)
    n = 12
    u = np.linspace(-1, 1, n)
    noise = np.where(np.arange(n) % 2, 6e-15, -6e-15)
    observations = np.column_stack([.1*u, .17*u, .1*u + 1 + noise, .35 + .31*u])
    frame = pd.DataFrame(observations, columns=plan["variables"])
    fit = analyze(frame, plan)
    assert fit["statistics"]["p_ab"] < .05
    package = export_file(manuscript(plan, fit), "zip")[0]
    with zipfile.ZipFile(io.BytesIO(package)) as exported:
        script = exported.read("code/analysis-1.R").decode()
    assert script == generate_code(plan, "r")
    _run(tmp_path, script, export_csv(frame, plan), """
stopifnot(nrow(comparisons)==2, all(is.finite(comparisons$t)))
write.csv(comparisons[,4:ncol(comparisons)],"pairs.csv",row.names=FALSE)
""")

    delta = (observations[:, 0] - observations[:, 2]).tolist()
    effect = mean(delta) / stdev(delta)
    observed_t = effect * np.sqrt(n)
    observed_p = 2 * t.sf(abs(observed_t), n-1)
    margin = t.isf((1 - plan["options"]["confidence"]) / 4, n-1) * stdev(delta) / np.sqrt(n)
    expected = [mean(delta), observed_t, n-1, observed_p, 2*observed_p,
                effect, mean(delta)-margin, mean(delta)+margin]
    assert 0 < observed_p < .05
    np.testing.assert_allclose(fit["tables"][2]["rows"][0][3:], expected, rtol=1e-10, atol=0)
    np.testing.assert_allclose(pd.read_csv(tmp_path / "pairs.csv").iloc[0], expected, rtol=1e-10, atol=0)

"""Independent stimulus, decision and aggregation checks for the five built-in tasks."""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
from statistics import NormalDist, mean
import subprocess

import pandas as pd
import pytest

from src.desk.experiment import (
    DEFAULT_STROOP_COLORS,
    build_experiment_method_text,
    check_experiment_design,
    clean_jspsych_design,
    export_jspsych_offline_html,
    generate_experiment_schedule,
    parse_stimulus_upload,
    verify_v2_receipts,
)
from src.desk.tables import transform


def design(paradigm, **overrides):
    raw = dict(engine="jspsych_v8", kind="experiment", title="五范式验证", paradigm=paradigm,
               formal_trials=12, practice_trials=0, blocks=1)
    return clean_jspsych_design({**raw, **overrides})


def words(old="山河星", new="灯树船"):
    return [{"word": w, "item_type": role} for role, group in [("old", old), ("new", new)] for w in group]


def frame_for(d, r):
    project = {"id": "p", "studies": [{"id": "s", "designs": [d]}]}
    return verify_v2_receipts(project, "s", [r])[0]


def record(d, choose):
    trials = []
    for t in generate_experiment_schedule(d, 77):
        key = choose(t)
        study = t.get("phase") == "study"
        trials.append(dict(trial_id=t["trial_id"], trial_index=t["trial_index"], stimulus_id=t["stimulus_id"],
                           response=key, rt_ms=d["study_duration_ms"] if study else (420 if key else None)))
    return dict(schema="psy-local-v2", project_id="p", study_id="s", design_id=d["id"],
                design_version=d["version"], participant_id="ID01", receipt_id="record_001",
                status="completed", seed=77, duration_ms=45000, trials=trials)


def wide_for(d, frame):
    return transform(frame, {"trial_metrics": d["design_contract"]["recommended_cleaning"]})[0].iloc[0]


def test_stroop_mapping_and_nonrepetition():
    colors = DEFAULT_STROOP_COLORS
    with pytest.raises(ValueError, match="色值"):
        design("stroop", colors=[colors[0], dict(colors[1], hex=colors[0]["hex"])])
    for bad in (dict(color_hex="#aabbcc"), dict(color_hex=colors[0]["hex"], correct_key="j"),
                dict(correct_key="q"), dict(correct_key="无")):
        with pytest.raises(ValueError):
            design("stroop", custom_stimuli=[dict(word="天气", **bad), dict(word="情绪")])
    custom = design("stroop", custom_stimuli=[dict(word="天空", correct_key="j"),
                                              dict(word="森林", color_hex=colors[1]["hex"])])
    for t in generate_experiment_schedule(custom, 22):
        ink = {"天空": colors[2], "森林": colors[1]}[t["word_label"]]
        assert (t["color_hex"], t["correct_response"]) == (ink["hex"], ink["key"])
    for n in (3, 4):
        d = design("stroop", colors=colors[:n], formal_trials=16)
        for seed in range(10):
            seq = generate_experiment_schedule(d, seed)
            assert all(a["word_label"] != b["word_label"] and a["color_hex"] != b["color_hex"]
                       for a, b in zip(seq, seq[1:]))
            assert sum(t["word_label"] == t["color_label"] for t in seq) == 8
            for t in seq:
                assert t["correct_response"] == next(x["key"] for x in colors if x["hex"] == t["color_hex"])


def test_rounded_counts_and_legacy_sequences():
    d = design("stroop", formal_trials=8, blocks=4, congruent_ratio=.2)
    assert check_experiment_design(d)["condition_counts"] == {"一致": 4, "不一致": 4}
    assert check_experiment_design(dict(d, spec_version=1))["condition_counts"] == {"不一致": 8}
    d = design("flanker", formal_trials=30, include_neutral=True, congruent_ratio=.8)
    preview = check_experiment_design(d)
    assert preview["condition_counts"] == {"中性": 10, "一致": 16, "不一致": 4}
    assert preview["blocks"][0]["incongruent"] == 4
    assert check_experiment_design(dict(d, spec_version=1))["condition_counts"] == {"中性": 10, "一致": 10, "不一致": 10}
    with pytest.raises(ValueError, match="中性"):
        design("flanker", formal_trials=8, blocks=4, include_neutral=True)
    d = design("go_nogo", formal_trials=8, blocks=4, go_ratio=.9)
    assert check_experiment_design(d)["condition_counts"] == {"Go": 4, "No-Go": 4}
    assert "50%" in build_experiment_method_text(d, [], {})
    for p in ("stroop", "flanker"):
        d = design(p, formal_trials=10, blocks=2)
        choose = (lambda t: dict(zip(["红", "绿", "蓝", "黄"], "dfjk"))[t["color_label"]]) if p == "stroop" else (
            lambda t: "f" if t["display_text"][2] == "<" else "j")
        r = record(d, choose)
        for trial, t in zip(r["trials"], generate_experiment_schedule(d, 77)):
            conflict = t["color_label"] != t["word_label"] if p == "stroop" else t["display_text"][0] != t["display_text"][2]
            trial["rt_ms"] = 550 if conflict else 420
        row = wide_for(d, frame_for(d, r))
        assert row["不一致_平均RT"] == 550 and row["一致_平均RT"] == 420
        assert row[("Stroop" if p == "stroop" else "Flanker") + "干扰效应_ms"] == 130


@pytest.mark.parametrize("n", [1, 2, 3])
@pytest.mark.parametrize("key", ["f", None])
def test_nback_from_letters_in_each_block(n, key):
    d = design("n_back", practice_trials=1, n_level=n, formal_trials=10, blocks=2,
               target_ratio=.2, nontarget_key=key)
    for seed in (0, 7, 77, 2**32-1):
        rows = generate_experiment_schedule(d, seed)
        assert sum(t["practice"] for t in rows) == 1
        assert len(rows) == 11
        for b in [1, 2]:
            sequence = [t for t in rows if t["block"] == b]
            letters = [t["display_text"] for t in sequence]
            matches = [i >= n and letter == letters[i-n] for i, letter in enumerate(letters)]
            assert sum(matches) == 1
            assert [t["correct_response"] for t in sequence] == ["j" if match else key for match in matches]
    if n == 3:
        old = generate_experiment_schedule(dict(d, spec_version=1), 77)
        assert len(old) == 13 and not any(t["is_target"] for t in old)


def test_recognition_materials_must_be_unambiguous():
    for data in ("word\n山\n河\n船\n树\n", "word,item_type\n山,old\n河,old\n船,new\n树,invalid\n灯,new\n",
                 "word,item_type\n山,old\n河,old\n山,new\n树,new\n"):
        with pytest.raises(ValueError):
            parse_stimulus_upload(data.encode(), "words.csv", "recognition")
    with pytest.raises(ValueError, match="重复"):
        design("recognition", custom_stimuli=words("山河", "山树"))
    mismatch = words()
    mismatch[0]["correct_key"] = "j"
    with pytest.raises(ValueError, match="按键"):
        design("recognition", custom_stimuli=mismatch)
    mat = words()
    mat[0]["id"] = mat[1]["id"] = "same"
    with pytest.raises(ValueError, match="编号"):
        design("recognition", custom_stimuli=mat)
    d = design("recognition", custom_stimuli=words("山河", "灯树船云石"))
    assert (d["practice_trials"], d["formal_trials"]) == (2, 7)
    assert "2 个旧词" in build_experiment_method_text(d, [], {})
    r = record(d, lambda t: None)
    r["trials"][0].update(response="f", rt_ms=200)
    with pytest.raises(ValueError, match="学习阶段"):
        frame_for(d, r)


@pytest.mark.parametrize("p", ["go_nogo", "n_back", "recognition"])
def test_all_omissions_and_legacy_two_choice_timeout(p):
    d = design(p)
    f = frame_for(d, record(d, lambda t: None))
    w = wide_for(d, f)
    assert pd.isna(w["灵敏度_d_prime"]) and pd.isna(w["判断标准_c"])
    if p == "go_nogo":
        assert w["漏报数"] == 9 and w["正确拒绝数"] == 3
    else:
        assert w["漏报数"] == w["正确拒绝数"] == 0
        assert pd.isna(w["击中率"]) and pd.isna(w["虚报率"])
        f.loc[f.condition.isin(["目标", "旧词"]), "outcome"] = "miss"
        assert wide_for(d, f)["漏报数"] == 0


def test_two_choice_sdt_counts_only_explicit_judgments():
    d = design("recognition", custom_stimuli=words("山河星海", "灯树船"))
    choices = {"山": "f", "河": "f", "星": "j", "海": None, "灯": "j", "树": "f", "船": None}
    r = record(d, lambda t: None if t["phase"] == "study" else choices[t["word_label"]])
    f = frame_for(d, r)
    row = wide_for(d, f)
    assert [row[c] for c in ("击中数", "漏报数", "虚报数", "正确拒绝数")] == [2, 1, 1, 1]
    assert row["旧词_正确率"] == .5 and row["新词_正确率"] == pytest.approx(1/3)
    assert row["旧词_遗漏率"] == .25 and row["新词_遗漏率"] == pytest.approx(1/3)
    assert row["总有效试次数"] == 7
    z = NormalDist().inv_cdf(2.5 / 4)
    assert row["灵敏度_d_prime"] == pytest.approx(z, abs=1e-6)
    assert row["判断标准_c"] == pytest.approx(-z / 2, abs=1e-6)
    f.loc[f.condition.eq("新词"), ["outcome", "response", "timed_out"]] = ["timeout", None, True]
    missing = wide_for(d, f)
    assert pd.isna(missing["虚报率"]) and pd.isna(missing["灵敏度_d_prime"])


def test_no_unobserved_or_late_response_is_scored():
    d = design("go_nogo")
    r = record(d, lambda t: "j")
    r["trials"][0]["rt_ms"] = 2120
    with pytest.raises(ValueError, match="反应时"):
        frame_for(d, r)
    r["trials"][0].pop("response")
    with pytest.raises(ValueError, match="反应字段"):
        frame_for(d, r)


def test_seed_reconstruction_includes_old_and_new_protocols():
    designs = [design("stroop", colors=DEFAULT_STROOP_COLORS[:3], formal_trials=16),
               design("stroop", formal_trials=8, blocks=4, congruent_ratio=.2),
               design("flanker", include_neutral=True, congruent_ratio=.8, formal_trials=30),
               design("go_nogo", go_ratio=.6), design("n_back", n_level=3, blocks=2,
               practice_trials=1, target_ratio=.2, formal_trials=10),
               design("recognition", custom_stimuli=words("山河", "灯树船云石"))]
    cases = [(dict(d, spec_version=v), seed, quick) for d in designs for seed in (0, 3, 77)
             for v in [1, 2] for quick in [True, False]]
    script = """
    const fs = require('fs'), esbuild = require('./desktop/node_modules/esbuild')
    const text = fs.readFileSync('./desktop/src/experiment/runtime/prng.ts', 'utf8')
    const mod = {exports:{}}
    new Function('exports','module',esbuild.transformSync(text,{loader:'ts',format:'cjs'}).code)(mod.exports,mod)
    const cases = JSON.parse(fs.readFileSync(0,'utf8'))
    process.stdout.write(JSON.stringify(cases.map(args=>mod.exports.generateExperimentSchedule(...args))))
    """
    check = subprocess.run(["node", "-e", script], input=json.dumps(cases), text=True, encoding="utf8",
                           cwd=Path(__file__).resolve().parents[1], capture_output=True, check=True, timeout=30)
    for (d, seed, quick), actual in zip(cases, json.loads(check.stdout), strict=True):
        assert actual == generate_experiment_schedule(d, seed, quick_pilot=quick)


@pytest.mark.skipif(os.environ.get("PSY_DESK_BROWSER") != "1", reason="opt-in offline Chromium")
@pytest.mark.parametrize("case", ["stroop", "flanker", "go_nogo", "n_back", "n_back_single", "recognition"])
def test_observed_stimuli_to_recovered_metrics(case, tmp_path):
    """Operate on visible stimuli. Never ask the schedule or scorer which key to press."""
    from playwright.sync_api import sync_playwright

    paradigm = "n_back" if case == "n_back_single" else case
    params = {
        "stroop": dict(colors=DEFAULT_STROOP_COLORS[:3], practice_trials=1, formal_trials=8),
        "flanker": dict(include_neutral=True, congruent_ratio=.75, left_key="a", right_key="l"),
        "go_nogo": dict(go_stimulus="圆", nogo_stimulus="方", go_ratio=.75, go_key="j", formal_trials=8),
        "n_back": dict(n_level=2, target_ratio=.5, blocks=2, stimulus_ms=650),
        "n_back_single": dict(n_level=3, target_ratio=.2, blocks=2, formal_trials=10,
                              nontarget_key=None, stimulus_ms=650),
        "recognition": dict(custom_stimuli=words("山河", "灯树船"), study_duration_ms=700,
                            old_key="k", new_key="d"),
    }
    d = design(paradigm, **params[case], fixation_ms=120, timeout_ms=1100,
               iti_min_ms=30, iti_max_ms=30, practice_feedback=False)
    path = tmp_path / "experiment.html"
    path.write_text(export_jspsych_offline_html("p", "s", d), encoding="utf8")
    observed, learned, history, counts = [], set(), [], Counter()
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, executable_path=os.environ.get("PSY_CHROME"))
        page = browser.new_page(offline=True)
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.set_default_timeout(7500)
        page.goto(path.as_uri())
        page.locator("#psy-consent-check").check()
        if paradigm == "n_back":
            assert "按非目标处理" in page.locator("#psy-exp-intro").inner_text()
        practice = d["practice_trials"]
        block_length = d["formal_trials"] // d["blocks"]
        with page.expect_download(timeout=65000) as download:
            page.locator("#psy-start-btn").click()
            for i in range(practice + d["formal_trials"]):
                if i == practice and practice:
                    if case == "recognition":
                        page.get_by_text("学习阶段结束", exact=True).wait_for()
                        page.reload()
                        page.locator("#psy-consent-check").check()
                        page.locator("#psy-resume-btn").click()
                        page.get_by_text("学习阶段结束", exact=True).wait_for()
                        page.get_by_text("开始再认测验", exact=True).click()
                    else:
                        page.get_by_text("开始正式实验", exact=True).click()
                elif i > practice and (i-practice) % block_length == 0:
                    page.get_by_text("继续下一区组", exact=True).click()
                    history.clear()
                # Read the actual screen through the DOM, without accessing the embedded design.
                visible = page.wait_for_function("""n => {
                    const el = document.querySelector('.psy-stroop-word')
                    const text = document.querySelector('#psy-stage-progress')?.innerText || ''
                    if (!text.includes(' ' + n + ' / ') || !el || getComputedStyle(el).visibility !== 'visible') return false
                    return [el.innerText, getComputedStyle(el).color]
                }""", arg=i+1, polling="raf").json_value()
                text, ink = visible
                if case == "recognition" and i < practice:
                    learned.add(text)
                    page.keyboard.press("k")  # Study phase must ignore keyboard responses.
                    observed.append((text, None, None, None, "study"))
                    continue
                if case == "stroop":
                    label, key = {"rgb(255, 92, 92)": ("红", "d"), "rgb(76, 217, 100)": ("绿", "f"),
                                  "rgb(77, 166, 255)": ("蓝", "j")}[ink]
                    cond = "一致" if text == label else "不一致"
                elif case == "flanker":
                    assert len(text) == 5 and text[:2] == text[3:]
                    key = {"<": "a", ">": "l"}[text[2]]
                    cond = "中性" if text[0] == "-" else "一致" if text[0] == text[2] else "不一致"
                elif case == "go_nogo":
                    cond, key = {"圆": ("Go", "j"), "方": ("No-Go", None)}[text]
                elif paradigm == "n_back":
                    n = 2 if case == "n_back" else 3
                    match = len(history) >= n and history[-n] == text
                    history.append(text)
                    cond, key = ("目标", "j") if match else ("非目标", "f" if n == 2 else None)
                else:
                    assert learned == {"山", "河"}
                    cond, key = ("旧词", "k") if text in learned else ("新词", "d")
                # Introduce known errors/omissions, including an unrelated key on inhibition.
                pressed = key
                if i >= practice:
                    counts[cond] += 1
                    if key is None and counts[cond] == 1:
                        pressed = "x"
                    elif case == "go_nogo" and cond == "Go" and counts[cond] == 1:
                        pressed = None
                    elif case == "n_back" and counts[cond] == 1:
                        pressed = None
                    elif case == "recognition" and counts[cond] == 1:
                        pressed = "k" if key == "d" else "d"
                    elif case in ("stroop", "flanker") and cond == "一致" and counts[cond] == 1:
                        pressed = {"stroop": "f" if key == "d" else "d", "flanker": "l" if key == "a" else "a"}[case]
                if pressed:
                    page.wait_for_timeout(250)
                    page.keyboard.press(pressed)
                observed.append((text, cond, key, pressed, "practice" if i < practice else "formal"))
        result = json.loads(download.value.path().read_text(encoding="utf-8-sig"))
        browser.close()
    assert not errors and result["status"] == "completed"
    assert len(result["trials"]) == len(observed)
    df = frame_for(d, result)
    w = wide_for(d, df)
    correct, rts = Counter(), defaultdict(list)
    for actual, (text, cond, key, pressed, phase) in zip(df.itertuples(), observed, strict=True):
        assert actual.word_label == text
        if phase == "study":
            assert actual.outcome == "study" and pd.isna(actual.response) and pd.isna(actual.rt_ms)
            continue
        assert actual.condition == cond
        assert pd.isna(actual.correct_response) if key is None else actual.correct_response == key
        assert actual.correct == (key == pressed)
        assert actual.timed_out == (key is not None and pressed is None)
        if pressed is None:
            assert pd.isna(actual.response) and pd.isna(actual.rt_ms)
        else:
            assert actual.response == ("other" if pressed == "x" else pressed)
        if phase == "formal" and key == pressed:
            correct[cond] += 1
            if pressed is not None:
                rts[cond].append(actual.rt_ms)
    assert w["总有效试次数"] == d["formal_trials"]
    for cond, total in counts.items():
        assert w[cond + "_正确率"] == pytest.approx(correct[cond] / total)
        assert w[cond + "_有效RT试次数"] == len(rts[cond])
        if rts[cond]:
            assert w[cond + "_平均RT"] == pytest.approx(mean(rts[cond]))
    if case == "flanker":
        assert counts == {"一致": 6, "中性": 4, "不一致": 2}
    sdt = {"go_nogo": [5, 1, 1, 1], "n_back": [3, 0, 0, 7],
           "n_back_single": [2, 0, 1, 7], "recognition": [1, 1, 1, 2]}
    if case in sdt:
        assert [w[k] for k in ("击中数", "漏报数", "虚报数", "正确拒绝数")] == sdt[case]
    (tmp_path / "decisions.json").write_text(json.dumps(
        dict(case=case, practice=practice, trials=len(observed), formal=dict(counts), correct=dict(correct),
             outcomes=dict(Counter(df.loc[~df.practice, "outcome"])), status=result["status"]),
        ensure_ascii=False, indent=2), encoding="utf8")

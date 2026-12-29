from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.analysis.advanced import mediation_analysis
from src.paper_writer.defense_qa import generate_defense_qa, render_qa_as_markdown


def render(rows, kind="mediation"):
    r = SimpleNamespace(bootstrap_ci=pd.DataFrame(rows))
    saved = r.bootstrap_ci.copy(deep=True)
    items = generate_defense_qa(None, {"test_type": kind, "result": r}, {})
    assert {"method", "data", "effect", "infer"} <= {v.category for v in items}
    pd.testing.assert_frame_equal(r.bootstrap_ci, saved)
    return "\n".join(item.answer for item in items)


def row(name, low, high):
    return {"效应": name, "β": .25, "CI下限": low, "CI上限": high, "置信水平": "90%",
            "区间方法": "百分位", "Bootstrap n": 47, "尝试次数": 50, "判断": "旧标注"}


@pytest.mark.parametrize("kind", ["mediation", "serial_mediation", "process_model6"])
def test_paths_are_distinct_and_all_rendered(kind):
    text = render([row("X→A→Y", -.3, .5), row("X→B→Y", .00002, .5),
                   row("总间接效应", -.4, 0.)], kind)
    assert "90%" in text and "百分位" in text and "47" in text and "50" in text
    assert "5000" not in text and "95%" not in text and "G*Power" not in text
    assert "拒绝零假设" not in text and "起到部分中介作用" not in text
    for name, label in [("X→A→Y", "含零"), ("X→B→Y", "不含零"), ("总间接效应", "含零")]:
        line, = [s for s in text.splitlines() if s.startswith(name + "，β =")]
        assert ("区间" + label) in line


@pytest.mark.parametrize("a,b", [(-.8, -.00003), (.00003, .3), (-.2, .8), (-.9, 0.), (0., .03), (0., 0.)])
def test_zero_is_inclusive(a,b):
    text = render([row("A",a,b)])
    assert ("区间不含零" if b<0 or a>0 else "区间含零") in text


@pytest.mark.parametrize("bad", [{"CI下限":np.nan}, {"CI上限":np.inf}, {"CI下限":.6},
                                {"Bootstrap n":0}, {"Bootstrap n": 1.5}, {"尝试次数": 45}])
def test_invalid_rows_are_not_reported_as_a_result(bad):
    text = render([{**row("错误路径",.1,.4),**bad}, row("有效路径",.2,.5)])
    assert "错误路径" in text and "无法判断" in text and "有效路径" in text
    assert text.count("区间不含零")==1


def test_missing_records_are_not_filled_from_templates():
    text = render([])
    assert "未提供" in text and "5000" not in text and "[0.000" not in text
    text = render([{"效应":"旧记录", "β":.05, "CI下限":.01, "CI上限":.3}])
    assert "区间不含零" in text
    assert "95%" not in text and "5000" not in text and "未记录" in text


def test_real_estimator_to_markdown():
    x = pd.DataFrame(np.random.default_rng(70).normal(size=(55, 4)),columns=["X","M","N","Y"])
    r = mediation_analysis(x,"X",["M","N"],"Y",n_bootstrap=23,confidence=.9,method="percentile")
    qa = generate_defense_qa(None,{"test_type":"mediation","result":r},{})
    text = render_qa_as_markdown(qa)
    assert "90%" in text and "23" in text and "百分位" in text
    assert all(name in text for name in r.bootstrap_ci["效应"])

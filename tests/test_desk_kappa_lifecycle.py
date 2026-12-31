"""Verify exact agreement examples and replay through the local desk routes."""

import io
import json
import runpy
import zipfile
from collections import Counter
from fractions import Fraction
from itertools import combinations, product

import pytest

from src.desk.engine import analyze
from src.desk.service import _new_run
from tests.test_desk_integration import change, desk, project
from tests.test_desk_paper_export_boundary import no_heavy_render


LEVELS = ["低", "中", "高"]
PANEL = (
    [("低", "低", "低")] * 3
    + [("中", "中", "高")] * 2
    + [("高", "高", "高")] * 2
    + [("低", "中", "低")] * 2
    + [("高", "低", "中")]
)
EXTRA = [(" \t ", "高", "低"), ("中", "", "中"), ("低", "低", " ")]


def cohen(rows, order=None, exponent=1):
    n = len(rows)
    left, right = (Counter(ratings) for ratings in zip(*rows, strict=True))

    def loss(a, b):
        return abs(order.index(a) - order.index(b)) ** exponent if order else int(a != b)

    observed = Fraction(sum(loss(a, b) for a, b in rows), n)
    expected = Fraction(
        sum(left[a] * right[b] * loss(a, b) for a, b in product(left, right)), n * n
    )
    return 1 - observed / expected


def fleiss(rows):
    pairs = [a == b for row in rows for a, b in combinations(row, 2)]
    observed = Fraction(sum(pairs), len(pairs))
    ratings = Counter(rating for row in rows for rating in row)
    expected = sum(Fraction(count, sum(ratings.values())) ** 2 for count in ratings.values())
    return (observed - expected) / (1 - expected)


@pytest.mark.parametrize("method", ["cohens_kappa", "fleiss_kappa"])
def test_text_ratings_counts_formula_and_real_export(
    desk, tmp_path, monkeypatch, no_heavy_render, method
):
    p, base, study_path = project(desk)
    csv_text = "A,B,C\n" + "\n".join(",".join(row) for row in PANEL + EXTRA) + "\n"
    response = desk.post(
        study_path + "/import",
        data={
            "revision": str(p["revision"]),
            "options": json.dumps({"text_columns": ["A", "B", "C"]}),
        },
        files={"file": ("synthetic-ratings.csv", csv_text.encode("utf-8"))},
    )
    assert response.status_code == 200, response.text
    p = response.json()
    study = p["studies"][0]
    dataset = study["datasets"][0]
    version = dataset["versions"][0]
    store = desk.app.state.service.store
    source = store.frame(p["id"], version["asset"])
    paired = [row[:2] for row in PANEL + [EXTRA[-1]]]
    if method == "cohens_kappa":
        variables, options = ["A", "B"], {"weights": "linear", "category_order": LEVELS}
        expected_n, expected = len(paired), cohen(paired, LEVELS)
        unweighted = analyze(source, {"method": method, "variables": variables})
        assert unweighted["statistics"]["kappa"] == pytest.approx(float(cohen(paired)))
        q = {
            "method": method,
            "variables": variables,
            "options": {"weights": "quadratic", "category_order": LEVELS},
        }
        assert analyze(source, q)["statistics"]["kappa"] == pytest.approx(
            float(cohen(paired, LEVELS, 2))
        )
        swapped = ["中", "低", "高"]
        q["options"]["category_order"] = swapped
        assert analyze(source, q)["statistics"]["kappa"] == pytest.approx(
            float(cohen(paired, swapped, 2))
        )
        assert cohen(paired, LEVELS, 2) != cohen(paired, swapped, 2)
        with pytest.raises(ValueError, match="包含全部有效类别"):
            analyze(source, {**q, "options": {"weights": "linear", "category_order": ["中", "低"]}})
    else:
        variables, options = ["A", "B", "C"], {}
        expected_n, expected = len(PANEL), fleiss(PANEL)
        alt = analyze(source, {"method": method, "variables": variables[::-1]})
        assert alt["statistics"]["kappa"] == pytest.approx(float(expected))
    plan = {"method": method, "variables": variables, "options": options}
    with pytest.raises(ValueError, match="评分存在缺失或空白"):
        analyze(source, {**plan, "options": {**options, "missing": "error"}})

    result = analyze(source, plan)
    print(f"{method}\t{expected_n}\t{expected}\t{result['statistics']['kappa']}")
    assert result["statistics"]["kappa"] == pytest.approx(float(expected))
    assert result["n"] == expected_n and result["unit"] == "评分对象"
    numeric = source.apply(lambda ratings: ratings.map(dict(zip(LEVELS, range(3), strict=True))))
    numeric.loc[len(PANEL), "A"] = float("inf")
    numeric_options = {**options, "category_order": [0, 1, 2]} if options else {}
    numeric_result = analyze(numeric, {**plan, "options": numeric_options})
    assert numeric_result["n"] == expected_n
    assert numeric_result["statistics"]["kappa"] == pytest.approx(float(expected))
    columns, rows = (result["tables"][0][key] for key in ("columns", "rows"))
    row = dict(zip(columns, rows[0], strict=True))
    assert [row["对象数"], row["评分者数"]] == [expected_n, len(variables)]
    assert [row["区间下限"] is None, row["区间上限"] is None] == [method == "fleiss_kappa"] * 2
    prep = result["preprocessing"]
    assert (prep["n_before"], prep["n_after"], prep["excluded_n"]) == (13, expected_n, 13 - expected_n)

    run = _new_run(study, dataset, version, plan, "synthetic-agreement")
    run.update(status="success", result=result)
    p = store.save(p)
    source_url = f"{study_path}/datasets/{dataset['id']}/versions/{version['id']}/export"
    parquet = desk.get(source_url, params={"format": "parquet"})
    code = desk.get(f"{study_path}/runs/{run['id']}/syntax/python")
    assert parquet.status_code == code.status_code == 200
    (tmp_path / "data.parquet").write_bytes(parquet.content)
    script = tmp_path / "replay.py"
    script.write_text(code.json()["code"], encoding="utf-8")
    with monkeypatch.context() as patch:
        patch.chdir(tmp_path)
        replayed = runpy.run_path(str(script))["result"]
    assert replayed == result

    p = change(desk, base + "/paper/refs", p, run_id=run["id"])
    p = change(desk, base + "/paper/draft", p)
    p = change(desk, base + "/paper/ack", p)
    response = desk.post(base + "/exports/zip", json={"revision": p["revision"]})
    assert response.status_code == 200, response.text
    with zipfile.ZipFile(io.BytesIO(response.content)) as paper:
        record, = json.loads(paper.read("analysis-records.json"))
        assert record["result"]["preprocessing"] == prep
        assert f"{expected_n} 评分对象" in paper.read("manuscript.md").decode("utf-8")
    assert "文本类别保留" in prep["note"]
    assert "空白" in prep["note"] and "非有限数值" in prep["note"]

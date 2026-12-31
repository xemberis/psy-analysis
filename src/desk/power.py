"""Research-scoped power planning using assumed effects, never observed data."""

from __future__ import annotations

import math
import re
import uuid
from datetime import datetime, timezone
from decimal import Decimal
from fractions import Fraction

from fastapi import APIRouter, Request
from fastapi.responses import Response

router = APIRouter()

METHODS = [
    ("independent_t", "独立样本 t 检验", "Cohen's d", 0.5),
    ("paired_t", "配对样本 t 检验", "差值得分 Cohen's dz", 0.5),
    ("oneway_anova", "单因素方差分析", "Cohen's f", 0.25),
    ("rm_anova", "单组重复测量方差分析", "Cohen's f", 0.25),
    ("mixed_anova", "混合设计组别 × 测量交互", "Cohen's f", 0.25),
    ("factorial", "多因素最高阶交互", "Cohen's f", 0.25),
    ("correlation", "Pearson 相关（Fisher z 近似）", "总体相关 r", 0.3),
    ("chisq", "卡方检验", "Cohen's w", 0.3),
    ("multiple_regression", "多元回归整体 F 检验", "Cohen's f²", 0.15),
    ("mediation_mc", "简单中介 Monte Carlo 参考", "标准化路径 a 与 b", 0.3),
]
MODES = [
    ("sample_size", "先验所需样本"),
    ("achieved", "给定计划人数的理论功效"),
    ("sensitivity", "给定人数的可检出效应"),
]


def catalog():
    return [
        {
            "id": m,
            "label": label,
            "effect_label": effect,
            "default_effect": default,
            "modes": [
                {"value": k, "label": v}
                for k, v in MODES
                if m != "mediation_mc" or k != "sensitivity"
            ],
        }
        for m, label, effect, default in METHODS
    ]


def _number(raw, key, default, low, high, integer=False):
    value = raw.get(key, default)
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or not low <= value <= high
        or (integer and type(value) is not int)
    ):
        raise ValueError(
            f"{key} 须为 {low:g} 至 {high:g} 的{'整数' if integer else '有限数值'}"
        )
    return int(value) if integer else float(value)


def settings(raw):
    if not isinstance(raw, dict):
        raise ValueError("请填写样本规划设置")  # noqa: TRY004 - API input failures use the shared 400 handler.
    method = raw.get("method", "independent_t")
    if method not in [m["id"] for m in catalog()]:
        raise ValueError("不支持该样本规划方法")
    mode = raw.get("mode", "sample_size")
    available = next(m["modes"] for m in catalog() if m["id"] == method)
    if mode not in [m["value"] for m in available]:
        raise ValueError("该方法不支持所选规划模式")
    s = {
        "method": method,
        "mode": mode,
        "effect": _number(
            raw,
            "effect",
            next(m["default_effect"] for m in catalog() if m["id"] == method),
            -5,
            5,
        ),
        "alpha": _number(raw, "alpha", 0.05, 0.000001, 0.499),
        "power": _number(raw, "power", 0.8, 0.01, 0.9999),
        "n": _number(raw, "n", 100, 2, 50000, True),
        "groups": _number(raw, "groups", 3, 2, 20, True),
        "measurements": _number(raw, "measurements", 3, 2, 20, True),
        "predictors": _number(raw, "predictors", 3, 1, 100, True),
        "df": _number(raw, "df", 1, 1, 100, True),
        "ratio": _number(raw, "ratio", 1.0, 0.05, 20),
        "correlation": _number(raw, "correlation", 0.5, -0.999, 0.999),
        "loss_rate": _number(raw, "loss_rate", 0.0, 0, 0.8),
        "a": _number(raw, "a", 0.3, -0.95, 0.95),
        "b": _number(raw, "b", 0.3, -0.95, 0.95),
    }
    source = raw.get("effect_source", "")
    if not isinstance(source, str) or len(source) > 2000:
        raise ValueError("效应量依据需为不超过 2000 字的文本")
    s["effect_source"] = source.strip()
    layout = raw.get("design", "2x2")
    if not isinstance(layout, str) or not re.fullmatch(
        r"[2-9](?:[xX×*][2-9]){1,3}", layout
    ):
        raise ValueError("因素设计请填写 2x2 或 2x3x2 等格式（各因素 2 至 9 水平）")
    s["design"] = layout
    if s["power"] <= s["alpha"]:
        raise ValueError("目标功效需高于显著性水平")
    if method == "correlation":
        if not abs(s["effect"]) < 1:
            raise ValueError("相关系数绝对值须小于 1")
    elif (
        method not in {"independent_t", "paired_t", "mediation_mc"} and s["effect"] < 0
    ):
        raise ValueError("该方法的效应量不能为负")
    if (
        method in {"rm_anova", "mixed_anova"}
        and not -1 / (s["measurements"] - 1) < s["correlation"] < 1
    ):
        raise ValueError("等相关假设需满足 −1/(测量次数−1) < 相关 < 1")
    return s


def _cells(s):
    levels = [int(n) for n in re.split(r"[xX×*]", s["design"])]
    return math.prod(levels), math.prod(n - 1 for n in levels)


def theoretical_power(s, n, effect=None):
    """Power conditional on a prespecified effect and an integer allocation."""
    from scipy.stats import chi2, f, ncf, ncx2, norm

    method, alpha = s["method"], s["alpha"]
    effect = abs(s["effect"] if effect is None else effect)
    if type(n) is not int or n < 2:
        raise ValueError("计划人数无效")
    actual_n, group_sizes = n, []
    if method == "correlation":
        if n < 5 or effect >= 1:
            raise ValueError("Fisher z 近似需至少 5 人，且 |r| < 1")
        mu, critical = math.atanh(effect) * math.sqrt(n - 3), norm.isf(alpha / 2)
        probability = norm.sf(critical - mu) + norm.cdf(-critical - mu)
    elif method == "chisq":
        if n < s["df"] + 2:
            raise ValueError("规划人数不足以使用所选卡方自由度")
        probability = ncx2.sf(chi2.isf(alpha, s["df"]), s["df"], n * effect**2)
    else:
        if method == "independent_t":
            first = int(n // (1 + Fraction(str(s["ratio"]))))
            second = n - first
            if min(first, second) < 2:
                raise ValueError("按分组比划分后，每组需至少 2 人")
            group_sizes = [first, second]
            df1, df2, nc = 1, n - 2, effect**2 * first * second / n
        elif method == "paired_t":
            df1, df2, nc = 1, n - 1, effect**2 * n
        elif method in {"oneway_anova", "factorial", "mixed_anova"}:
            cells, df1 = (
                _cells(s) if method == "factorial" else (s["groups"], s["groups"] - 1)
            )
            per = n // cells
            if per < 2:
                raise ValueError("等组设计每个组别或单元需至少 2 人")
            actual_n = cells * per
            group_sizes = [per] * cells
            df2, nc = actual_n - cells, actual_n * effect**2
            if method == "mixed_anova":
                df1 *= s["measurements"] - 1
                df2 *= s["measurements"] - 1
                nc *= s["measurements"] / (1 - s["correlation"])
        elif method == "rm_anova":
            df1 = s["measurements"] - 1
            df2, nc = (
                (n - 1) * df1,
                n * s["measurements"] * effect**2 / (1 - s["correlation"]),
            )
        elif method == "multiple_regression":
            df1, df2, nc = s["predictors"], n - s["predictors"] - 1, n * effect
            if df2 <= 0:
                raise ValueError("人数需大于预测变量数加 1")
        else:
            raise ValueError("该方法使用预计算模拟参考")
        probability = (
            alpha if effect == 0 else ncf.sf(f.isf(alpha, df1, df2), df1, df2, nc)
        )
    probability = float(probability)
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("非中心分布未能给出可靠的概率")
    return {
        "n": actual_n,
        "requested_n": n,
        "power": probability,
        "group_sizes": group_sizes,
    }


def _sample(s, effect=None):
    from src.experiment_design.power_analysis import calculate_sample_size

    e = s["effect"] if effect is None else effect
    if s["method"] == "mixed_anova":
        groups = s["groups"]
        lo, hi = 2, 2000
        if theoretical_power(s, groups * hi, e)["power"] < s["power"]:
            return {
                "solved": False,
                "required_n": None,
                "actual_power": None,
                "failure_reason": "混合设计超过每组 2000 人的搜索上限",
            }
        while lo < hi:
            mid = (lo + hi) // 2
            if theoretical_power(s, groups * mid, e)["power"] >= s["power"]:
                hi = mid
            else:
                lo = mid + 1
        point = theoretical_power(s, groups * lo, e)
        return {
            "solved": True,
            "required_n": point["n"],
            "actual_power": point["power"],
            "group_sizes": point["group_sizes"],
        }
    r = calculate_sample_size(
        s["method"],
        effect_size=e,
        power=s["power"],
        alpha=s["alpha"],
        n_groups=s["measurements"] if s["method"] == "rm_anova" else s["groups"],
        correlation=s["correlation"],
        ratio=s["ratio"],
        design=s["design"],
        df=s["predictors"] if s["method"] == "multiple_regression" else s["df"],
    )
    groups = []
    if r.solved and s["method"] == "independent_t":
        groups = [r.required_per_group, r.required_n - r.required_per_group]
    elif r.solved and s["method"] in {"oneway_anova", "factorial"}:
        groups = [r.required_per_group] * r.n_groups
    return {
        "solved": r.solved,
        "required_n": r.required_n if r.solved else None,
        "actual_power": r.actual_power if r.solved else None,
        "failure_reason": r.failure_reason,
        "group_sizes": groups,
    }


def _effect_threshold(s):
    lo, hi = 0.0, 0.999999 if s["method"] == "correlation" else 5.0
    if theoretical_power(s, s["n"], hi)["power"] < s["power"]:
        return None
    for _ in range(48):
        mid = (lo + hi) / 2
        if theoretical_power(s, s["n"], mid)["power"] < s["power"]:
            lo = mid
        else:
            hi = mid
    return hi


def _mediation(s):
    from src.experiment_design.mediation_power import (
        reference_power,
        reference_threshold,
    )

    estimate = reference_power(s["a"], s["b"], s["n"], s["alpha"])
    threshold = reference_threshold(s["a"], s["b"], s["power"], s["alpha"])
    rows = []
    for n in range(max(30, s["n"] - 40), min(1000, s["n"] + 40) + 1, 10):
        v = reference_power(s["a"], s["b"], n, s["alpha"])
        if v:
            rows.append(
                {"x": n, "y": v["power"], "low": v["mc_low"], "high": v["mc_high"]}
            )
    required = threshold.get("n") if threshold else None
    solved = (
        required is not None if s["mode"] == "sample_size" else estimate is not None
    )
    return {
        "solved": solved,
        "required_n": required,
        "actual_power": (threshold["power"] if required else None)
        if s["mode"] == "sample_size"
        else (estimate["power"] if estimate else None),
        "point": estimate,
        "threshold": threshold,
        "group_sizes": [],
        "power_curve": rows,
        "sample_curve": [],
        "failure_reason": ""
        if solved
        else "当前精确路径、α 或人数未收录，或表内尚无经校正后达标人数；可下载自定义计算单。",
        "assumptions": "标准化正态简单中介、直接效应为零、无协变量、双侧百分位 Bootstrap；模拟误差不包含参数或模型不确定性。",
        "notes": [
            "复用现有 Colab 合成参考表：每种设计模拟 10,000 次，每次联合重抽 20,001 次。",
            "仅精确查询：a/b 步长 .05、N=30..1000 步长 10、α=.05/.01/.001，不插值。",
            "先验人数是表内经 98 个候选人数 Bonferroni 校正单侧下限达标的首个人数，不是逐人搜索。",
        ],
    }


def calculate(raw):
    s = settings(raw)
    method = next(m for m in catalog() if m["id"] == s["method"])
    if s["method"] == "mediation_mc":
        result = _mediation(s)
    else:
        curve_effect = abs(s["effect"])
        if s["mode"] == "sample_size":
            result = _sample(s)
        else:
            # Fixed-N modes do not have a second, unrelated recruitment target.
            result = {"required_n": None, "failure_reason": ""}
            if s["mode"] == "sensitivity":
                curve_effect = _effect_threshold(s)
                result["detectable_effect"] = curve_effect
                if curve_effect is None:
                    result["failure_reason"] = (
                        "所选人数在效应量搜索范围内不能达到目标功效"
                    )
            point = theoretical_power(s, s["n"], curve_effect) if curve_effect is not None else None
            result.update(
                point=point,
                solved=point is not None,
                actual_power=point["power"] if point else None,
                group_sizes=point["group_sizes"] if point else [],
            )
        result.update(power_curve=[], sample_curve=[], notes=[], curve_effect=curve_effect)
        center = result.get("required_n") if s["mode"] == "sample_size" else s["n"]
        if center and curve_effect is not None:
            candidates = sorted(
                {
                    max(2, round(center * x))
                    for x in (0.5, 0.65, 0.8, 0.9, 1, 1.1, 1.25, 1.5, 1.8)
                }
            )
            for n in candidates:
                try:
                    p = theoretical_power(s, n, curve_effect)
                    # Several requested totals can give the same equal-cell design.
                    if not result["power_curve"] or result["power_curve"][-1]["x"] != p["n"]:
                        result["power_curve"].append({"x": p["n"], "y": p["power"]})
                except ValueError:
                    continue
        for factor in (0.5, 0.75, 1.0, 1.25, 1.5):
            if curve_effect is None:
                break
            effect = curve_effect * factor
            if effect <= 0 or (s["method"] == "correlation" and effect >= 1):
                continue
            row = _sample(s, effect)
            result["sample_curve"].append(
                {"x": effect, "y": row.get("required_n"), "solved": row["solved"]}
            )
    result.update(
        settings=s,
        method=s["method"],
        label=method["label"],
        effect_label=method["effect_label"],
        mode=s["mode"],
    )
    if s["method"] != "mediation_mc":
        result["assumptions"] = {
            "independent_t": f"双侧、独立同方差正态组，分组比 n₂/n₁={s['ratio']:g}，按整数分配",
            "paired_t": "双侧、配对差值正态，效应量以配对差值标准差标准化",
            "oneway_anova": f"{s['groups']} 个独立等组、同方差正态模型",
            "factorial": f"{s['design']} 等组因素设计，检验最高阶交互，分子自由度为 {_cells(s)[1]}",
            "rm_anova": f"单组 {s['measurements']} 次测量、等方差、等相关 ρ={s['correlation']:g}、球形性 ε=1",
            "mixed_anova": f"{s['groups']} 等组 × {s['measurements']} 次测量交互，等方差、等相关 ρ={s['correlation']:g}、球形性 ε=1",
            "correlation": "双侧 Fisher z 正态近似，零假设总体相关为 0，至少 5 人",
            "multiple_regression": f"整体 F 检验，{s['predictors']} 个预测变量（不含截距），λ=Nf²",
            "chisq": f"非中心卡方近似，自由度 {s['df']}，λ=Nw²",
        }[s["method"]]
    if s["method"] == "mixed_anova":
        result["reference"] = (
            "https://www.statpower.net/Content/312/Handout/gpower-tutorial.pdf#page=36"
        )
    if not s["effect_source"]:
        result["notes"].append(
            "效应量来源尚未填写，请用文献、预实验或最小有意义效应核对。"
        )
    result["notes"].append(
        "所有人数与概率均为输入假设下的规划值，不是实际纳入人数或观察结果。"
    )
    if s["method"] in {"rm_anova", "mixed_anova"}:
        result["notes"].append(
            "重复测量采用等相关、等方差与球形性 ε=1；违背时需重新规划，未做 GG/HF 功效修正。"
        )
    if s["method"] == "factorial":
        result["notes"].append(
            "检验最高阶交互，按全部实验单元等组分配，不等同于每个主效应的功效。"
        )
    if s["method"] == "independent_t":
        result["notes"].append(
            "先验求解按 n2=ceil(分组比×n1)。给定总人数时按整数分组，并报告实际分配。"
        )
    required = result.get("required_n")
    # Treat the decimal loss fraction as entered. Binary rounding at an exact
    # integer boundary must not increase the recruitment target by one.
    retained = 1 - Fraction(str(s["loss_rate"]))
    result["recruit_n"] = math.ceil(required / retained) if required else None
    if s["mode"] == "sample_size":
        primary = required
    elif s["mode"] == "sensitivity":
        primary = result.get("detectable_effect")
    else:
        primary = result["actual_power"]
    result["primary"] = primary
    basis = (
        f"规划方法：{method['label']}。α={s['alpha']:g}，目标检验力={s['power']:g}；"
    )
    basis += (
        f"路径 a={s['a']:g}、b={s['b']:g}。"
        if s["method"] == "mediation_mc"
        else (
            f"假定{method['effect_label']}={s['effect']:g}。"
            if s["mode"] != "sensitivity"
            else f"按{method['effect_label']}量尺反解可检出的效应。"
        )
    )
    allocation = f"给定计划人数 {s['n']}"
    point = result.get("point")
    if point and point.get("n") is not None and point["n"] != s["n"]:
        allocation += f"，按等组使用 {point['n']} 人"
    if s["mode"] == "sample_size":
        percent = format(Decimal(str(s["loss_rate"])) * 100, "f")
        if "." in percent:
            percent = percent.rstrip("0").rstrip(".")
        basis += (
            f"计划有效样本至少 {required} 人，按预设损耗 {percent}%，拟招募 {result['recruit_n']} 人。"
            if result["solved"]
            else "未获得可引用的达标人数。"
        )
        if result["solved"] and s["method"] != "mediation_mc":
            basis += f"按上述有效人数的理论功效 {result['actual_power']:.3f}。"
    elif s["mode"] == "achieved":
        basis += (
            f"{allocation}，理论检验力 {primary:.3f}。"
            if primary is not None
            else "该精确设置尚无可引用的功效。"
        )
    else:
        basis += (
            f"{allocation}，可检出效应约 {primary:.4g}。"
            if primary is not None
            else "未获得可检出效应。"
        )
    if s["method"] == "mediation_mc":
        basis += "使用现有 Colab 合成参考表，每种设计模拟 10,000 次、每次联合重抽 20,001 次；"
        basis += "先验人数仅为 98 个候选人数中经 Bonferroni 校正单侧下限达标的首项，不插值、不逐人搜索。"
    basis += "计算前提：" + result.get("assumptions", "") + "。"
    basis += (
        "效应量依据："
        + (s["effect_source"] or "待补充")
        + "。这是研究前规划，不是实测观察。"
    )
    result["basis"] = basis
    return result


def _study(project, sid):
    study = next((v for v in project["studies"] if v["id"] == sid), None)
    if not study:
        raise ValueError("研究不存在")
    return study


@router.get("/projects/{pid}/studies/{sid}/power/catalog")
def power_catalog(pid: str, sid: str, request: Request):
    _study(request.app.state.service.get(pid), sid)
    return catalog()


@router.post("/projects/{pid}/studies/{sid}/power/preview")
def power_preview(pid: str, sid: str, body: dict, request: Request):
    _study(request.app.state.service.get(pid), sid)
    return calculate(body.get("settings", {}))


@router.post("/projects/{pid}/studies/{sid}/power")
def save_plan(pid: str, sid: str, body: dict, request: Request):
    result = calculate(body.get("settings", {}))

    def apply(project):
        _study(project, sid).setdefault("power_plans", []).append(
            {
                "id": uuid.uuid4().hex,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "settings": result["settings"],
                "result": result,
            }
        )

    return request.app.state.service.mutate(pid, body.get("revision"), apply)


@router.post("/projects/{pid}/studies/{sid}/power/notebook")
def notebook(pid: str, sid: str, body: dict, request: Request):
    from src.experiment_design.mediation_power import custom_notebook

    _study(request.app.state.service.get(pid), sid)
    s = settings(body.get("settings", {}))
    if s["method"] != "mediation_mc":
        raise ValueError("自定义计算单仅用于中介 Monte Carlo 规划")
    payload = custom_notebook(s["a"], s["b"], s["n"], s["alpha"])
    return Response(
        payload,
        media_type="application/x-ipynb+json",
        headers={
            "Content-Disposition": 'attachment; filename="mediation-planning.ipynb"',
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )

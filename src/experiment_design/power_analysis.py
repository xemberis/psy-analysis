"""实验设计系统 — 统计效力分析（先验样本量计算）

基于 scipy 的非中心分布计算达到目标统计效力所需的最小样本量。
参考: Cohen (1988), Faul et al. (2007, G*Power)
"""

import math
import re

from dataclasses import dataclass
from typing import Dict

from .mediation_power import estimate_mediation_power_mc as estimate_mediation_power_mc
from .oneway_sample_size import solve_oneway
from .power_limits import solve
from .t_sample_size import solve_t


@dataclass
class PowerResult:
    """统计效力分析结果"""
    test_type: str = ""
    test_name_zh: str = ""
    required_n: int = 0
    required_per_group: int = 0
    n_groups: int = 0
    power: float = 0.80
    alpha: float = 0.05
    effect_size: float = 0.0
    effect_size_name: str = ""
    effect_size_label: str = ""         # 小/中/大
    actual_power: float = 0.0           # 实际达到的效力
    df: int = 0
    note: str = ""
    assumptions: str = ""
    # s924-04 出口 A′（docs/insights/psy-power-solver-redesign-20260923.md §4）：
    # 求解失败不再兜底成搜索区间上界，改由下面两字段显式表达「算不出来」。
    solved: bool = True                 # False ⇒ 本结果是未解哨兵，数值字段不可引用
    failure_reason: str = ""            # solved=False 时的失败诊断文本


def _planned_size(kind, effect, count, power, alpha, **options):
    """Make an infeasible or invalid design explicit to all report consumers."""
    try:
        n, actual = solve(kind, effect, count, power, alpha, **options)
        return n, actual, ""
    except OverflowError as exc:
        return 0, math.nan, f"目标样本量超出搜索区间上界（{exc}）或计算范围"
    except ArithmeticError:
        return 0, math.nan, "功效计算出现无效数值，请检查输入"
    except (ValueError, TypeError):
        details = {
            "repeated": "测量次数 k 至少为 2，等相关系数须满足 −1/(k−1) < ρ < 1",
            "correlation": "相关系数须在 −1 和 1 之间",
            "chisq": "自由度须为正整数",
            "regression": "预测变量数须为正整数",
            "factorial": "各因素至少需要两个水平",
        }
        return 0, math.nan, f"{details[kind]}，请检查效应量、α 及目标效力"


def _factorial_levels(design):
    if not isinstance(design, str):
        raise ValueError("invalid design")
    tokens = re.split(r"[xX×*]", design)
    if len(tokens) < 2 or any(not token.strip().isdecimal() for token in tokens):
        raise ValueError("invalid design")
    levels = [int(token) for token in tokens]
    if min(levels) < 2:
        raise ValueError("invalid design")
    return math.prod(levels), math.prod(size - 1 for size in levels)


# ── 效应量基准（Cohen的约定） ──────────────────────────────────
EFFECT_BENCHMARKS = {
    "cohens_d": [(0.20, "小"), (0.50, "中"), (0.80, "大")],
    "cohens_f": [(0.10, "小"), (0.25, "中"), (0.40, "大")],
    "cohens_f2": [(0.02, "小"), (0.15, "中"), (0.35, "大")],
    "r": [(0.10, "小"), (0.30, "中"), (0.50, "大")],
    "cohens_w": [(0.10, "小"), (0.30, "中"), (0.50, "大")],
    "eta_sq": [(0.01, "小"), (0.06, "中"), (0.14, "大")],
}


def _label_effect(value: float, benchmarks: list) -> str:
    """给效应量打小/中/大标签"""
    label = "极小"
    for threshold, name in benchmarks:
        if value >= threshold:
            label = name
    return label


# ═══════════════════════════════════════════════════════════════
# 核心计算函数
# ═══════════════════════════════════════════════════════════════

def _solve_n_for_t_test(d: float, power: float, alpha: float,
                        paired: bool, ratio: float = 1.0) -> PowerResult:
    """按最终整数分组求最小人数。非等组时 required_per_group 为第一组人数。"""
    try:
        n1, n2, actual = solve_t(d, power, alpha, paired, ratio)
        reason = ""
    except (ValueError, ArithmeticError) as exc:
        n1 = n2 = 0
        actual = float("nan")
        reason = str(exc) or "数值求解失败"

    total = n1 + n2
    if paired:
        note = f"配对设计，需要{n1}名被试" if not reason else "配对设计：无法求解样本量"
    else:
        note = f"独立组设计，两组分别{n1}人和{n2}人，共{total}人" if not reason else "独立组设计：无法求解样本量"
    return PowerResult(
        test_type="paired_t" if paired else "independent_t",
        test_name_zh="配对样本t检验" if paired else "独立样本t检验",
        required_n=total, required_per_group=n1, n_groups=1 if paired else 2,
        power=power, alpha=alpha, effect_size=d,
        effect_size_name="Cohen's d", effect_size_label=_label_effect(abs(d), EFFECT_BENCHMARKS["cohens_d"]),
        actual_power=actual, df=0 if reason else total - (1 if paired else 2),
        note=note, solved=not reason, failure_reason=reason,
        assumptions=f"效应量d={d:.2f}，双侧α={alpha}，效力1-β={power}" + (
            "" if paired else f"，分组比={ratio}"
        ),
    )


def _solve_n_for_anova_f(f_effect: float, k: int, power: float, alpha: float,
                         is_repeated: bool = False, correlation: float = 0.5) -> PowerResult:
    """独立组按每组人数搜索；重复测量按参加所有水平的被试数求解。"""
    if not is_repeated:
        total = per_group = 0
        actual = math.nan
        reason = ""
        try:
            total, per_group, actual = solve_oneway(f_effect, k, power, alpha)
        except ValueError:
            reason = "组数须为至少 2 的整数，效应量须为有限非负数，效力与 α 须在 0 和 1 之间"
        except OverflowError:
            reason = "目标样本量超出搜索区间上界（每组 2000 人，欠配）"
        except ArithmeticError:
            reason = "非中心 F 分布计算异常，无法给出可靠的样本量"
        return PowerResult(
            test_type="oneway_anova", test_name_zh="单因素方差分析",
            required_n=total, required_per_group=per_group, n_groups=k,
            power=power, alpha=alpha, effect_size=f_effect,
            effect_size_name="Cohen's f", effect_size_label=_label_effect(f_effect, EFFECT_BENCHMARKS["cohens_f"]),
            actual_power=actual, df=k - 1 if not reason else 0,
            note=(f"{k} 个独立组，每组{per_group}人，共N={total}" if not reason
                  else "单因素方差分析：无法求解样本量"),
            assumptions=f"独立等组，效应量f={f_effect:.2f}，α={alpha}，效力1-β={power}",
            solved=not reason, failure_reason=reason,
        )

    n, actual, failure_reason = _planned_size("repeated", f_effect, k, power, alpha, rho=correlation)
    solved = not failure_reason
    return PowerResult(
        test_type="rm_anova", test_name_zh="重复测量方差分析",
        required_n=n, required_per_group=n, n_groups=k,
        power=power, alpha=alpha, effect_size=f_effect,
        effect_size_name="Cohen's f", effect_size_label=_label_effect(f_effect, EFFECT_BENCHMARKS["cohens_f"]),
        actual_power=actual, df=(k - 1) if solved else 0,
        note=(f"共{n}名被试，每人完成{k}次重复测量"
              if solved else "重复测量方差分析：区间内无法求解样本量，不给出数字以免误导"),
        assumptions=f"单组重复测量，假定球形性，效应量f={f_effect:.2f}，α={alpha}，效力1-β={power}，重复测量相关ρ={correlation}",
        solved=solved, failure_reason=failure_reason,
    )


def _solve_n_for_correlation(r: float, power: float, alpha: float) -> PowerResult:
    """求解相关分析所需样本量。

    使用 Fisher z 变换: z = 0.5 * ln((1+r)/(1-r))
    z检验的ncp = z * sqrt(n-3)
    """
    n, actual, failure_reason = _planned_size("correlation", r, 1, power, alpha)
    solved = not failure_reason
    return PowerResult(
        test_type="correlation", test_name_zh="Pearson相关分析",
        required_n=n, required_per_group=n, n_groups=1,
        power=power, alpha=alpha, effect_size=r,
        effect_size_name="r", effect_size_label=_label_effect(abs(r), EFFECT_BENCHMARKS["r"]),
        actual_power=actual, df=n - 2 if solved else 0,
        note=("需要{n}名被试以检测r={r:.2f}的相关".format(n=n, r=r)
              if solved else "相关分析：区间内无法求解样本量，不给出数字以免误导"),
        assumptions=f"Fisher z 近似（搜索下限 5 人），效应量r={r:.2f}，双侧α={alpha}，效力1-β={power}",
        solved=solved, failure_reason=failure_reason,
    )


def _solve_n_for_chisq(w: float, df: int, power: float, alpha: float) -> PowerResult:
    """求解卡方检验所需样本量。

    lambda = N * w^2, 其中 w 是 Cohen's w 效应量
    """
    n, actual, failure_reason = _planned_size("chisq", w, df, power, alpha)
    solved = not failure_reason
    return PowerResult(
        test_type="chisq", test_name_zh="卡方检验",
        required_n=n, required_per_group=n, n_groups=1,
        power=power, alpha=alpha, effect_size=w,
        effect_size_name="Cohen's w", effect_size_label=_label_effect(w, EFFECT_BENCHMARKS["cohens_w"]),
        actual_power=actual, df=df if solved else 0,
        note=(f"需要{n}名被试" if solved
              else "卡方检验：区间内无法求解样本量，不给出数字以免误导"),
        assumptions=f"效应量w={w:.2f}，自由度df={df}，α={alpha}，效力1-β={power}",
        solved=solved, failure_reason=failure_reason,
    )


def _solve_n_for_factorial_anova(f_effect: float, design: str,
                                  power: float, alpha: float) -> PowerResult:
    """求解多因素方差分析所需样本量。

    design: "2x2", "2x3", "3x3", "2x2x2" 等
    """
    try:
        k, df1 = _factorial_levels(design)
    except ValueError:
        k = df1 = n_per = 0
        actual = math.nan
        failure_reason = "请按 2×2 或 2×3×2 等格式输入设计，每个因素至少有两个水平"
    else:
        n_per, actual, failure_reason = _planned_size("factorial", f_effect, k, power, alpha, df1=df1)
    solved = not failure_reason
    N = n_per * k
    return PowerResult(
        test_type="factorial_anova", test_name_zh=f"{design}因素方差分析",
        required_n=N, required_per_group=n_per, n_groups=k,
        power=power, alpha=alpha, effect_size=f_effect,
        effect_size_name="Cohen's f", effect_size_label=_label_effect(f_effect, EFFECT_BENCHMARKS["cohens_f"]),
        actual_power=actual, df=df1 if solved else 0,
        note=(f"{design}设计，{k}个实验条件，每组{n_per}人，共{N}人" if solved
              else "多因素方差分析：区间内无法求解样本量，不给出数字以免误导"),
        assumptions=f"等组设计，检验最高阶交互作用，效应量f={f_effect:.2f}，α={alpha}，效力1-β={power}，df1={df1}",
        solved=solved, failure_reason=failure_reason,
    )


# ═══════════════════════════════════════════════════════════════
# 公开API
# ═══════════════════════════════════════════════════════════════

def calculate_sample_size(
    test_type: str,
    effect_size: float = 0.5,
    power: float = 0.80,
    alpha: float = 0.05,
    n_groups: int = 2,
    design: str = "2x2",
    paired: bool = False,
    correlation: float = 0.5,
    ratio: float = 1.0,
    df: int = 1,
) -> PowerResult:
    """统一的样本量计算接口。

    参数:
        test_type: "t_test" | "anova" | "correlation" | "chisq" | "factorial" | "rm_anova"
        effect_size: Cohen's d / f / r / w
        power: 目标统计效力 (默认0.80)
        alpha: 显著性水平 (默认0.05)
        n_groups: 组数/水平数（ANOVA用）
        design: 因素设计格式（如 "2x2", "2x3"）
        paired: t_test 和 t检验的配对开关，显式 independent_t 始终为独立组
        correlation: 重复测量之间相关（仅rm_anova）
        ratio: 分组比（独立 t 检验，n2 = ceil(ratio × n1)，每组至少 2 人）
        df: 卡方自由度
    """
    if test_type in ("t_test", "t检验", "independent_t"):
        return _solve_n_for_t_test(effect_size, power, alpha, paired=paired and test_type != "independent_t", ratio=ratio)
    elif test_type in ("paired_t", "配对t检验"):
        return _solve_n_for_t_test(effect_size, power, alpha, paired=True)
    elif test_type in ("anova", "方差分析", "oneway_anova"):
        return _solve_n_for_anova_f(effect_size, n_groups, power, alpha, is_repeated=False)
    elif test_type in ("rm_anova", "重复测量方差分析"):
        return _solve_n_for_anova_f(effect_size, n_groups, power, alpha, is_repeated=True, correlation=correlation)
    elif test_type in ("factorial", "因素方差分析", "多因素"):
        return _solve_n_for_factorial_anova(effect_size, design, power, alpha)
    elif test_type in ("correlation", "相关", "相关分析"):
        return _solve_n_for_correlation(effect_size, power, alpha)
    elif test_type in ("chisq", "卡方", "卡方检验"):
        return _solve_n_for_chisq(effect_size, df, power, alpha)
    elif test_type in ("regression", "multiple_regression", "多元回归", "回归"):
        return solve_n_for_multiple_regression(effect_size, n_predictors=df, power=power, alpha=alpha)
    else:
        raise ValueError(f"不支持的检验类型: {test_type}")


def format_power_report(result: PowerResult) -> str:
    """格式化效力分析报告（中文）"""
    if not result.solved:
        # 出口 A′：未解哨兵走「无法求解」分支——不透出假样本量，也不打达标勾
        return "\n".join([
            "## 统计效力分析报告",
            "",
            f"**检验方法：** {result.test_name_zh}",
            f"**预设效应量：** {result.effect_size_name} = {result.effect_size:.2f}（{result.effect_size_label}效应）",
            f"**显著性水平：** α = {result.alpha}",
            f"**目标统计效力：** 1-β = {result.power:.0%}",
            "",
            "### 无法给出样本量建议",
            f"- ⛔ 求解失败：{result.failure_reason}。",
            "- 系统已按 A′ 口径拒答，不再把搜索区间上界当答案（旧版本此处是假数）。",
            "- 请改用文献报告的近似样本量，或放宽目标效力/显著性水平后重算。",
            "",
            f"*计算前提：* {result.assumptions}",
        ])
    lines = [
        f"## 统计效力分析报告",
        f"",
        f"**检验方法：** {result.test_name_zh}",
        f"**预设效应量：** {result.effect_size_name} = {result.effect_size:.2f}（{result.effect_size_label}效应）",
        f"**显著性水平：** α = {result.alpha}",
        f"**目标统计效力：** 1-β = {result.power:.0%}",
        f"",
        f"### 样本量建议",
        f"- **所需总样本量：** N = **{result.required_n}**",
    ]
    if result.test_type == "rm_anova":
        lines.append(f"- **重复测量次数：** 每人 {result.n_groups} 次")
    elif result.test_type == "independent_t" and result.required_n != 2 * result.required_per_group:
        lines.append(f"- **两组样本量：** 第一组 {result.required_per_group} 人，"
                     f"第二组 {result.required_n - result.required_per_group} 人")
    elif result.n_groups > 1:
        lines.append(f"- **每组样本量：** n = **{result.required_per_group}**（共{result.n_groups}组）")
    if result.test_type in ("oneway_anova", "factorial_anova"):
        degrees = f"df1 = {result.df}，df2 = {result.required_n - result.n_groups}"
    elif result.test_type == "rm_anova":
        degrees = f"df1 = {result.df}，df2 = {(result.required_n - 1) * result.df}"
    elif result.test_type == "multiple_regression":
        degrees = f"df1 = {result.required_n - result.df - 1}，df2 = {result.df}"
    else:
        degrees = f"df = {result.df}"
    lines.extend([
        f"- **实际达到效力：** 1-β ≈ {result.actual_power:.3f}",
        f"- **检验自由度：** {degrees}",
        f"",
        f"### 说明",
        f"{result.note}",
        f"",
        f"*计算前提：* {result.assumptions}",
        f"",
        f"### 建议",
    ])

    # 添加具体建议
    if result.actual_power < result.power - 0.02:
        # s924-04：不再按固定 15% 加成——按「目标效力 − 实际效力」的缺口另行估算。
        # round(…, 6) 是浮点尾噪护栏：0.8-0.5=0.30000000000000004，直接乘再 ceil 会多算 1 人。
        gap = result.power - result.actual_power
        extra = math.ceil(round(result.required_n * gap, 6))
        lines.append(
            f"- ⚠ 实际效力低于目标（缺口 {gap:.3f}），"
            f"按缺口另行估算建议增加约{extra}名被试，重算后复核。"
        )
    else:
        lines.append(f"- ✅ 实际效力达到目标水平。")

    lines.append(f"- 📊 考虑到数据质量（无效作答、注意力检查失败等），建议在计算基础上增加10%-20%的被试量。")
    lines.append(f"- 🔄 若为在线施测，建议额外增加15%-25%以应对更高的无效作答率。")

    return "\n".join(lines)


# ── 便捷函数 ──────────────────────────────────────────────

def quick_sample_size(test_type: str, effect_size: float = 0.5) -> Dict:
    """快速估算样本量，返回简洁字典。

    欠配注意（s1004-05，s927-61 哨兵语义）：所需人数超过搜索上限
    时返回 n_total=0 且 solved=False 的哨兵字典——调用方必须检查 n_total 是否为 0，
    直接拿 n_total 当样本量用会静默得到 0。
    """
    result = calculate_sample_size(test_type, effect_size)
    return {
        "test": result.test_name_zh,
        "n_total": result.required_n,
        "n_per_group": result.required_per_group,
        "n_groups": result.n_groups,
        "effect_label": result.effect_size_label,
        "actual_power": round(result.actual_power, 3),
        "note": result.note,
        "solved": result.solved,
    }


# ===========================================================================
# v6.0 扩展：多元回归 f²、Monte Carlo 中介效力与敏感度曲线
# ===========================================================================

def solve_n_for_multiple_regression(
    f2: float,
    n_predictors: int = 3,
    power: float = 0.80,
    alpha: float = 0.05,
) -> PowerResult:
    """求解多元线性回归（Cohen's f² = R² / (1 - R²)）所需最小样本量（精确非中心 F）。"""
    u = n_predictors
    n_sol, actual, reason = _planned_size("regression", f2, u, power, alpha)
    solved = not reason
    return PowerResult(
        test_type="multiple_regression",
        test_name_zh="多元线性回归",
        required_n=n_sol,
        required_per_group=n_sol,
        n_groups=1,
        power=power,
        alpha=alpha,
        effect_size=f2,
        effect_size_name="Cohen's f²",
        effect_size_label=_label_effect(f2, EFFECT_BENCHMARKS["cohens_f2"]),
        actual_power=actual,
        df=(n_sol - u - 1) if solved else 0,
        note=(f"包含 {u} 个预测变量，建议至少 N = {n_sol}" if solved else "多元回归样本量未在搜索区间内求解"),
        assumptions=f"Cohen's f²={f2:.3f}, 预测变量数={u}, α={alpha}, 1-β={power}",
        solved=solved,
        failure_reason=reason,
    )


def power_sensitivity_curve(
    test_type: str,
    effect_sizes: list,
    *,
    power: float = 0.80,
    alpha: float = 0.05,
    **kwargs,
):
    """生成 G*Power 风格敏感度分析表（不同效应量下所需样本量与实际效力）。"""
    import pandas as pd

    rows = []
    for es in effect_sizes:
        res = calculate_sample_size(test_type, effect_size=float(es), power=power, alpha=alpha, **kwargs)
        rows.append({
            "效应量": round(float(es), 3),
            "效应量等级": res.effect_size_label,
            "所需总样本量 N": int(res.required_n) if res.solved else None,
            "实际效力": round(float(res.actual_power), 3) if res.solved else None,
            "可解": bool(res.solved),
        })
    return pd.DataFrame(rows)

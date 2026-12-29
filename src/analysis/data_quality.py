"""统一数据前置检查：缺失值 / 异常值 / 正态性 / 零方差"""
import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Literal

from .group_sample import missing_group_mask


@dataclass
class DataQualityReport:
    missing_pct: float = 0.0
    missing_cols: List[str] = field(default_factory=list)
    outlier_cols: List[str] = field(default_factory=list)
    zero_var_cols: List[str] = field(default_factory=list)
    constant_cols: List[str] = field(default_factory=list)
    normality_checks: Dict[str, Dict] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    n_total: int = 0
    n_complete: int = 0


MissingStrategy = Literal["listwise", "pairwise", "mean_imputation", "drop_column"]


class MissingDataError(ValueError):
    """可向用户展示的预处理配置错误，不包含作答内容。"""


@dataclass
class ListwisePreview:
    input_rows: int
    retained_rows: int
    missing_by_column: Dict[str, int]
    excluded_only_outside_selection: Optional[int] = None
    audit: dict = field(default_factory=dict)


def plan_columns(plan):
    """分析计划显式列出的变量，供预览和运行记录共用。未声明的默认变量不作猜测。"""
    names = []
    for field_name in ("dependent_vars", "independent_vars", "covariates", "scale_items", "rater_cols"):
        names.extend(getattr(plan, field_name, None) or [])
    for field_name in ("grouping_var", "time1_col", "time2_col", "rater1_col", "rater2_col", "criterion_col"):
        name = getattr(plan, field_name, None)
        if name is not None:
            names.append(name)
    for group in getattr(plan, "blocks", None) or []:
        names.extend(group)
    for group in (getattr(plan, "factor_structure", None) or {}).values():
        names.extend(group)
    if getattr(plan, "test_type", None) in ("clpm","lgcm","ri_clpm","cross_lagged","latent_growth"):
        from .panel_spec import from_plan
        try:
            names.extend(from_plan(plan).columns)
        except ValueError:
            # The model runner reports malformed settings with the specific reason.
            pass
    return list(dict.fromkeys(names))


def numeric_preprocessing_columns(df: pd.DataFrame) -> List[str]:
    """Columns the analysis runner checks in its default missing-data pass."""
    return df.select_dtypes(include=["number"]).columns.tolist()


def _listwise_missing_cells(df: pd.DataFrame, numeric_cols: List[str]) -> pd.DataFrame:
    return df.loc[:, numeric_cols].isna()


def _listwise_record(columns, missing, selected_columns):
    """沿用实际排除掩码。仅记录输入表列号、计划范围及汇总计数，不保存行号或作答。"""
    counts = missing.sum(axis=0)
    affected = counts[counts > 0]
    if affected.empty:
        return {}
    # 只在存在缺失的列上区分单列和多列同时缺失。
    cells = missing.loc[:, counts > 0].to_numpy(dtype=bool, copy=False)
    row_counts = cells.sum(axis=1)
    single = row_counts == 1
    alone = cells.sum(axis=0, where=single[:, None])
    record = {
        "checked": len(missing.columns),
        "single": int(single.sum()),
        "multiple": int((row_counts > 1).sum()),
    }
    selected = affected.index.isin(selected_columns) if selected_columns else None
    if selected is not None:
        inside = cells.any(axis=1, where=selected)
        outside = cells.any(axis=1, where=~selected)
        record["outside_only"] = int((outside & ~inside).sum())
        record["inside_only"] = int((inside & ~outside).sum())
        record["both"] = int((inside & outside).sum())
    record["columns"] = [
        {"position": int(position) + 1, "missing": int(count), "alone": int(only),
         "selected": None if selected is None else bool(selected[i])}
        for i, (position, count, only) in enumerate(zip(columns.get_indexer(affected.index), affected, alone))
    ]
    return record


def preview_listwise_missing(
    df: pd.DataFrame, selected_columns: Optional[List[str]] = None
) -> ListwisePreview:
    """Read-only preview of rows removed before the individual statistical test."""
    missing = _listwise_missing_cells(df, numeric_preprocessing_columns(df))
    excluded = missing.any(axis=1)
    audit = _listwise_record(df.columns, missing, selected_columns)
    return ListwisePreview(
        input_rows=len(df),
        retained_rows=int((~excluded).sum()),
        missing_by_column={df.columns[r["position"] - 1]: r["missing"] for r in audit.get("columns", [])},
        excluded_only_outside_selection=audit.get("outside_only", 0 if selected_columns else None),
        audit=audit,
    )


def handle_missing(
    df: pd.DataFrame,
    numeric_cols: Optional[List[str]] = None,
    strategy: MissingStrategy = "listwise",
    drop_threshold: float = 0.50,
    item_ranges: Optional[Dict[str, Tuple[float, float]]] = None,
    *,
    selected_columns: Optional[List[str]] = None,
    group_columns: Optional[List[str]] = None,
    matrix_imputation: bool = False,
) -> Tuple[pd.DataFrame, Dict]:
    """
    按指定策略处理缺失值。

    参数：
        df: 原始数据框
        numeric_cols: 需要处理的数值列（None则自动选择）
        matrix_imputation: 秩检验与相关矩阵优先用可无损还原的整数刻度求均值，保留并列秩。
        group_columns: 均值插补前须完整的分组或标识列，这些列不做均值插补。
        selected_columns: 仅用于区分计划内外缺失的计数，不改变删除范围。
        strategy:
            "listwise" — 删除含任何缺失值的行（完全案例分析）
            "pairwise" — 返回原始数据，缺失在分析时成对处理（仅标记策略）
            "mean_imputation" — 用列均值填充缺失值
            "drop_column" — 删除缺失比例超过 drop_threshold 的列
        drop_threshold: 删除列的缺失比例阈值（仅 strategy="drop_column" 时生效）
        item_ranges: {题项: (lo, hi)} 量表取值域（仅 strategy="mean_imputation" 时生效）。
            r6（决议#21 预授权，s1012-02 第 4 口子）：传入后越界值在插补前先归为缺失，
            列均值只在域内观测上计算——哨兵值（如 999）不再污染均值。
            判据与评分链 r5 B1 `detect_invalid_responses` 的 item_ranges 同款；
            不传时行为与改前逐位一致（向后兼容，既有调用方零改动）。

    返回：
        (处理后的数据框, 处理元信息字典)；mean_imputation 且发生拦截时
        meta["oob_intercepted"] = {列: 拦截单元格数}。
    """
    if strategy not in ("listwise", "pairwise", "mean_imputation", "drop_column"):
        raise MissingDataError("缺失值处理方式无效，请重新选择处理方式。")
    if not df.columns.is_unique:
        raise MissingDataError("存在重名列，请先将列名改为唯一名称。")
    if numeric_cols is None:
        numeric_cols = numeric_preprocessing_columns(df)

    result_df = df if strategy == "listwise" else df.copy()
    meta = {
        "strategy": strategy,
        "original_n": len(df),
        "original_n_cols": len(df.columns),
        "n_after": len(df),
        "rows_removed": 0,
        "cols_removed": 0,
        "removed_col_names": [],
        "imputed_cols": [],
        "description_zh": "",
    }

    if strategy == "listwise":
        # 仅对数值列检查缺失
        before = len(result_df)
        missing = _listwise_missing_cells(result_df, numeric_cols)
        keep = ~missing.any(axis=1)
        if keep.all():
            result_df = result_df.copy()
        else:
            meta["listwise_audit"] = _listwise_record(df.columns, missing, selected_columns)
            result_df = result_df.loc[keep]
        after = len(result_df)
        meta["n_after"] = after
        meta["rows_removed"] = before - after
        pct = (before - after) / before * 100 if before > 0 else 0
        meta["description_zh"] = (
            f"列表删除（Listwise Deletion）：检查 {len(numeric_cols)} 个数值列，排除 {meta['rows_removed']} 行"
            f"（{pct:.1f}%），预处理后保留 {after} 行。"
        )
        audit = meta.get("listwise_audit", {})
        if audit.get("outside_only"):
            meta["description_zh"] += f" 其中 {audit['outside_only']} 行仅因计划未列出的数值列缺失而排除。"
        if pct > 15:
            meta["description_zh"] += (
                f" 警告：缺失比例较高（{pct:.1f}%），建议检查缺失机制（MCAR/MAR/MNAR），"
                "并考虑使用多重插补（Multiple Imputation）或全信息最大似然（FIML）方法。"
            )

    elif strategy == "pairwise":
        meta["n_after"] = len(result_df)
        meta["description_zh"] = (
            "成对删除（Pairwise Deletion）：分析时仅使用各变量对的有效观测，"
            "不统一删除整行。注意：不同分析可能基于不同样本量。"
        )

    elif strategy == "mean_imputation":
        if group_columns:
            # 缺组者不得贡献测量均值。多因素设计同一行缺少多个标签也只扣一次。
            missing_group = np.zeros(len(result_df), dtype=bool)
            for col in group_columns:
                if col not in result_df:
                    raise MissingDataError("未找到分析所需的分组或标识列。")
                missing_group |= missing_group_mask(result_df[col]).to_numpy(dtype=bool)
            numeric_cols = [col for col in numeric_cols if col not in group_columns]
            meta["n_missing_group"] = meta["rows_removed"] = int(missing_group.sum())
            if missing_group.any():
                result_df = result_df.loc[~missing_group].copy()

        imputed_cells: Dict[str, int] = {}
        unfilled_cells: Dict[str, int] = {}
        oob_intercepted: Dict[str, int] = {}
        for col in numeric_cols:
            if col not in result_df.columns:
                continue
            series = result_df[col]
            # 先按题项边界筛查。即便没有显式 NA，也可能有 999 等缺失哨兵。
            if item_ranges and col in item_ranges:
                bounds = item_ranges[col]
                if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
                    raise MissingDataError("题项取值范围应包含上下界。")
                try:
                    lo, hi = map(float, bounds)
                except (ValueError, TypeError, OverflowError) as exc:
                    raise MissingDataError("题项取值范围应为有限数值。") from exc
                if not np.isfinite([lo, hi]).all() or lo > hi:
                    raise MissingDataError("题项取值范围无效，请检查上下界。")
                series = pd.to_numeric(series, errors="coerce")
                oob = ((series < lo) | (series > hi)).fillna(False)
                if oob.any():
                    series = series.mask(oob)
                    oob_intercepted[col] = int(oob.sum())
            missing = int(series.isna().sum())
            if not missing:
                continue
            # 可空整数列不接受小数均值。在副本中转浮点，保留真实小数，不回写输入表。
            if pd.api.types.is_integer_dtype(series.dtype):
                series = series.astype(float)
            if matrix_imputation:
                from .matrix_pair import matrix_mean

                series = series.astype(float)
                mean_val = matrix_mean(series)
            else:
                mean_val = series.mean()
            if pd.isna(mean_val) or not np.isfinite(mean_val):
                result_df[col] = series
                unfilled_cells[col] = missing
                continue
            result_df[col] = series.fillna(mean_val)
            imputed_cells[col] = missing
        imputed = list(imputed_cells)
        meta["imputed_cols"] = imputed
        meta["imputed_cells"] = imputed_cells
        meta["unfilled_cells"] = unfilled_cells
        meta["oob_intercepted"] = oob_intercepted
        meta["n_after"] = len(result_df)
        meta["description_zh"] = "均值插补（Mean Imputation）"
        if meta["rows_removed"]:
            meta["description_zh"] += (
                f"插补前排除分组或标识缺失的 {meta['rows_removed']} 行，保留 {len(result_df)} 行。"
            )
        if imputed:
            meta["description_zh"] += (
                f"已用列均值填充 {len(imputed)} 个变量的 {sum(imputed_cells.values())} 个单元格。"
                "均值插补可能低估标准误，请核对缺失比例及适用条件。"
            )
        else:
            meta["description_zh"] += "未填充任何单元格。"
        if oob_intercepted:
            meta["description_zh"] += (
                f" 已按量表域在插补前拦截越界值 {sum(oob_intercepted.values())} 处，均值仅基于域内观测。"
            )
        if unfilled_cells:
            meta["description_zh"] += (
                f" {len(unfilled_cells)} 个变量没有有效均值，保留 {sum(unfilled_cells.values())} 处缺失。"
            )

    elif strategy == "drop_column":
        # 删除缺失比例超过阈值的数值列
        cols_to_drop = []
        for col in numeric_cols:
            if col in result_df.columns:
                miss_rate = result_df[col].isna().mean()
                if miss_rate > drop_threshold:
                    cols_to_drop.append(col)
        if cols_to_drop:
            result_df = result_df.drop(columns=cols_to_drop)
        meta["cols_removed"] = len(cols_to_drop)
        meta["removed_col_names"] = cols_to_drop
        meta["n_after"] = len(result_df)
        meta["description_zh"] = (
            f"删除高缺失列（阈值>{drop_threshold:.0%}）：删除了{len(cols_to_drop)}列"
            f"（{', '.join(cols_to_drop[:5])}{'...' if len(cols_to_drop) > 5 else ''}）。"
        )

    # Task 2: 追加偏误警告到warnings列表
    if strategy == "listwise":
        pct_lost = meta["rows_removed"] / meta["original_n"] * 100 if meta["original_n"] > 0 else 0
        if pct_lost > 15:
            meta["warnings"] = [
                f"⚠ 缺失值处理偏误警告：当前缺失值处理策略为列表删除（Listwise），"
                f"导致有效样本量损失 {pct_lost:.1f}%（>{15}%），"
                f"可能导致参数估计偏差或统计检验力下降，建议评估多重插补方法（Multiple Imputation）的适用性。"
            ]
        else:
            meta["warnings"] = []
    elif strategy == "mean_imputation":
        if meta["imputed_cols"]:
            meta["warnings"] = [
                f"⚠ 缺失值处理偏误警告：当前缺失值处理策略为均值插补（Mean Imputation），"
                f"对 {len(meta['imputed_cols'])} 个变量进行了均值填充。"
                f"均值插补会低估变量标准误并扭曲变量间相关结构，"
                f"可能导致参数估计偏差或统计检验力下降，建议评估多重插补方法（Multiple Imputation）的适用性。"
            ]
        else:
            meta["warnings"] = []
        if unfilled_cells:
            meta["warnings"].append("以下变量没有可用于插补的有效均值，仍有缺失值：" +
                                    "、".join(map(str, unfilled_cells)))
    else:
        meta["warnings"] = []

    return result_df, meta


def listwise_audit(meta: Optional[Dict]) -> Dict[str, pd.DataFrame]:
    """只读保存的汇总，不从当前工作区推回旧分析。缺少记录或计数矛盾时不显示。"""
    if not isinstance(meta, dict) or meta.get("strategy") != "listwise":
        return {}
    audit = meta.get("listwise_audit")
    if not isinstance(audit, dict) or not isinstance(audit.get("columns"), list):
        return {}
    removed = meta.get("rows_removed")
    width = meta.get("original_n_cols")
    has_selection = "outside_only" in audit
    names = ["single", "multiple", "checked"]
    if has_selection:
        names.extend(["inside_only", "outside_only", "both"])
    if not all(type(v) is int and v >= 0 for v in (removed, width, *(audit.get(n) for n in names))):
        return {}
    if (not removed or removed != audit["single"] + audit["multiple"]
            or not 0 < len(audit["columns"]) <= audit["checked"] <= width):
        return {}
    summary = {"检查数值列数": audit["checked"], "排除行数": removed,
               "仅一列缺失": audit["single"], "多列同时缺失": audit["multiple"]}
    if has_selection:
        if removed != audit["inside_only"] + audit["outside_only"] + audit["both"]:
            return {}
        summary.update({"仅计划列缺失": audit["inside_only"], "仅其他列缺失": audit["outside_only"],
                        "两类列均缺失": audit["both"]})
    rows, seen = [], set()
    for row in audit["columns"]:
        if not isinstance(row, dict) or not all(type(row.get(n)) is int for n in ("position", "missing", "alone")):
            return {}
        position, missing, alone, selected = row["position"], row["missing"], row["alone"], row.get("selected")
        if (position in seen or not 1 <= position <= width or not 0 <= alone <= missing <= removed
                or (has_selection and type(selected) is not bool) or (not has_selection and selected is not None)):
            return {}
        seen.add(position)
        rows.append({"输入表列号": position, "计划中列出": "未指定" if selected is None else "是" if selected else "否",
                     "缺失行数": missing, "仅此列缺失": alone, "与其他列同时缺失": missing - alone})
    if sum(r["仅此列缺失"] for r in rows) != audit["single"]:
        return {}
    return {"列表删除汇总": pd.DataFrame([summary]), "逐列缺失记录": pd.DataFrame(rows)}


LISTWISE_NOTE = (
    "只统计预处理检查的数值列。列号从分析输入表的第 1 列开始，计划列指设置中明确列出的变量。"
    "逐列缺失行数可能重叠，不能相加。"
)


def imputation_audit(meta: Optional[Dict]) -> pd.DataFrame:
    """从本次分析记录还原逐列处理数。旧记录缺少明细时不推测。"""
    if not isinstance(meta, dict) or not isinstance(meta.get("imputed_cells"), dict):
        return pd.DataFrame()
    filled = meta["imputed_cells"]
    pending = meta.get("unfilled_cells", {})
    intercepted = meta.get("oob_intercepted", {})
    if not isinstance(pending, dict) or not isinstance(intercepted, dict):
        return pd.DataFrame()
    rows = []
    for name in dict.fromkeys([*filled, *pending]):
        counts = (filled.get(name, 0), pending.get(name, 0), intercepted.get(name, 0))
        if not all(type(value) is int and value >= 0 for value in counts):
            continue
        done, missing, oob = counts
        if done + missing >= oob:
            rows.append({"变量": str(name), "原缺失": done + missing - oob,
                         "越界转缺失": oob, "已插补": done, "仍缺失": missing})
    return pd.DataFrame(rows)


def _distribution_values(series):
    """Condition a finite, varying column without changing its order or shape."""
    # Neighbouring 64-bit integers may coincide if converted to float first.
    base = 0
    if pd.api.types.is_integer_dtype(series.dtype) and (
        int(series.min()) < -(2**53) or int(series.max()) > 2**53
    ):
        base = int(series.min())
        raw = np.fromiter((int(v) - base for v in series), dtype=float, count=len(series))
    else:
        raw = series.to_numpy(dtype=float)
    _, exponent = np.frexp(np.max(np.abs(raw)))
    scaled = np.ldexp(raw, -exponent)
    origin = max(0., float(scaled.min())) + min(0., float(scaled.max()))
    values = scaled - origin
    # A small unit by itself does not imply a near-constant column.
    magnitude = np.max(np.abs(scaled))
    if base:
        original_max = max(abs(base), abs(int(series.max())))
        magnitude = np.ldexp(float(original_max), -exponent)
    relative_sd = float(values.std(ddof=1) / magnitude)

    def original_units(bound):
        from decimal import Decimal, localcontext

        with localcontext() as ctx:
            ctx.prec = 40
            value = ((Decimal.from_float(float(bound)) + Decimal.from_float(origin))
                     * Decimal(2) ** int(exponent) + base)
            if value and (abs(value) < Decimal("0.01") or abs(value) >= Decimal("1e22")):
                return f"{value:.6E}"
            return f"{value:.2f}"

    return pd.Series(values, index=series.index, name=series.name), original_units, relative_sd


def _outlier_warning(series, original_units):
    # 一次计算两个分位数，无需另建异常行数据表。
    q1, q3 = series.quantile([0.25, 0.75])
    iqr = q3 - q1
    if iqr == 0:
        return None
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    count = int(((series < lower) | (series > upper)).sum())
    pct = count / len(series) * 100
    if pct > 10:
        return (
            f"⚠ 列「{series.name}」中{count}个值（{pct:.1f}%）被标记为IQR异常值"
            f"（范围：[{original_units(lower)}, {original_units(upper)}]）。请确认这些值是真实数据还是录入错误。"
        )
    if pct > 2:
        return f"⚠ 列「{series.name}」存在{count}个IQR异常值（{pct:.1f}%）。"
    return None


# Large-sample Lilliefors reference.  MLEs are not used here: sd uses ddof=1.
# For each of 16 x 16 streams, draw 1024 iid N(0,1) rows of length 8192
# with numpy 2.4.6 default_rng(SeedSequence([383018127, 1, part, stream])),
# zero-based indices. Compute sqrt(n)*D against the fitted normal in each
# row. Below are linear quantiles at 1-alpha, ordered by increasing sqrt(n)*D.
# The common large-n reference is approximate, not a finite-sample p-value.
_LF_SCALED_D = (
    0.3741513444, 0.4026329605, 0.429016005, 0.4480134361, 0.4630360984,
    0.487612632, 0.5088960924, 0.5281087622, 0.5462917772, 0.5637655322,
    0.5811629994, 0.5982503682, 0.6162320423, 0.6344483486, 0.6540897464,
    0.6748781655, 0.6976541611, 0.7228634733, 0.7368430712, 0.7520917564,
    0.7687094677, 0.7875384359, 0.8084485393, 0.8337455762, 0.8449063399,
    0.8651185446, 0.8892202319, 0.9081184734, 0.9304873136, 0.9583392788,
    0.9757638816, 0.9967961788, 1.0215960748, 1.0566100174, 1.081358828,
    1.117822607, 1.1367117262, 1.1600333779, 1.1887984624, 1.2370360668,
)
_LF_TAIL = (
    0.99, 0.975, 0.95, 0.925, 0.9,
    0.85, 0.8, 0.75, 0.7, 0.65,
    0.6, 0.55, 0.5, 0.45, 0.4,
    0.35, 0.3, 0.25, 0.225, 0.2,
    0.175, 0.15, 0.125, 0.1, 0.09,
    0.075, 0.06, 0.05, 0.04, 0.03,
    0.025, 0.02, 0.015, 0.01, 0.0075,
    0.005, 0.004, 0.003, 0.002, 0.001,
)


def _normality_record(series, alpha):
    from scipy import stats
    from .group_sample import group_p_text

    bound = None
    if len(series) > 5000:
        # Only D is needed. The ordinary K-S p assumes known parameters.
        x = series.to_numpy()
        z = (x - x.mean()) / x.std(ddof=1)
        stat = stats.kstest(z, "norm", method="asymp").statistic
        p = np.interp(stat * np.sqrt(len(x)), _LF_SCALED_D, _LF_TAIL)
        test_name, symbol = "Lilliefors K-S", "D"
        if p <= .001:
            bound, p = "≤", .001
        elif p >= .99:
            bound, p = "≥", .99
    else:
        stat, p = stats.shapiro(series)
        test_name, symbol = "Shapiro-Wilk", "W"
    if not np.isfinite([stat, p]).all():
        return None, f"列「{series.name}」的正态性统计量无法可靠计算，请检查数值范围。"
    passed = bool(p > alpha)
    if (bound == "≤" and alpha < p) or (bound == "≥" and alpha >= p):
        passed = None
    probability = f"p {bound} {p:.3f}" if bound else group_p_text(p, 4)
    if symbol == "D":
        probability = f"大样本模拟近似，{probability}"
    label = "无法按所选阈值判定" if passed is None else ("未拒绝正态假设" if passed else "拒绝正态假设")
    record = {
        "test": test_name,
        "statistic": round(float(stat), 4),
        "p_value": float(p),
        "p_bound": bound,
        "passed": passed,
        "message": f"{label} ({test_name}: {symbol}={stat:.3f}, {probability})",
    }
    warning = None
    if passed is None:
        warning = f"列「{series.name}」的 {test_name} 仅能确定 {probability}，请核对所选阈值。"
    elif not passed:
        warning = (f"⚠ 列「{series.name}」拒绝正态假设（{test_name}，{probability}）。"
                   "若分析假设正态性，请考虑使用非参数替代方法。")
    return record, warning


def data_quality_check(
    df: pd.DataFrame,
    numeric_cols: Optional[List[str]] = None,
    check_normality: bool = False,
    normality_alpha: float = 0.05,
) -> DataQualityReport:
    """
    统一数据前置检查，在所有分析执行前调用。

    参数：
        df: 数据框
        numeric_cols: 需要检查的数值列（None则自动选择）
        check_normality: 是否进行正态性检验（参数检验需要）
        normality_alpha: 正态性检验的α水平

    返回：DataQualityReport 包含所有警告信息
    """
    report = DataQualityReport()
    report.n_total = len(df)

    if numeric_cols is None:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    if not numeric_cols:
        report.warnings.append("⚠ 未检测到数值型变量。")
        return report

    num_df = df[numeric_cols]
    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in num_df.dtypes):
        num_df = num_df.apply(pd.to_numeric, errors="coerce")

    # 1. 缺失值比例报告
    total_cells = num_df.size
    missing = num_df.isna()
    col_missing = missing.sum()
    missing_cells = col_missing.sum()
    report.missing_pct = missing_cells / total_cells * 100 if total_cells > 0 else 0.0

    if report.missing_pct > 0:
        # 按列报告
        cols_with_missing = col_missing[col_missing > 0]
        report.missing_cols = cols_with_missing.index.tolist()

        for col in cols_with_missing.index:
            col_pct = col_missing[col] / len(num_df) * 100
            if col_pct > 20:
                report.warnings.append(
                    f"⚠ 列「{col}」缺失值比例高达{col_pct:.1f}%，可能影响分析可靠性。"
                )
            elif col_pct > 5:
                report.warnings.append(
                    f"⚠ 列「{col}」缺失值比例为{col_pct:.1f}%，请核对缺失值处理记录。"
                )

        if report.missing_pct > 15:
            report.warnings.append(
                f"⚠ 总体缺失值比例达{report.missing_pct:.1f}%，列表删除可能造成较大样本损失。"
                "建议检查缺失机制（MCAR/MAR/MNAR）并考虑适当的缺失值处理方法。"
            )

    # 完整数据行数
    report.n_complete = int((~missing.any(axis=1)).sum())

    # 每列仅提取一次非缺失值。按原先的类别顺序展示提醒。
    outlier_warnings = []
    normality_warnings = []
    for col, values in num_df.items():
        series = values.dropna()
        if series.empty:
            report.constant_cols.append(col)
            report.warnings.append(f"❌ 列「{col}」全为缺失值，无法用于分析。")
            continue
        # 无穷值单独提示，不改变上方缺失统计或预处理策略的排除范围。
        finite = np.isfinite(series)
        if not finite.all():
            report.warnings.append(
                f"⚠ 列「{col}」含 {int((~finite).sum())} 个无穷值，本列分布检查仅使用有限值。"
            )
            series = series[finite]
            if series.empty:
                continue
        if series.nunique() <= 1:
            report.zero_var_cols.append(col)
            report.warnings.append(
                f"⚠ 列「{col}」为常数列（仅1个唯一值={series.iloc[0]}），方差为0，无法进行需要变异性的分析。"
            )
            continue
        if pd.api.types.is_bool_dtype(series.dtype):
            report.warnings.append(f"列「{col}」是布尔标记，已跳过连续分布检查。")
            continue
        series, original_units, relative_sd = _distribution_values(series)
        if relative_sd < np.sqrt(np.finfo(float).eps):
            report.zero_var_cols.append(col)
            report.warnings.append(
                f"⚠ 列「{col}」相对变异很小，可能影响数值稳定性，仍保留分布检查。"
            )

        if len(series) >= 4:
            warning = _outlier_warning(series, original_units)
            if warning:
                report.outlier_cols.append(col)
                outlier_warnings.append(warning)

        if check_normality and len(series) >= 3:
            record, warning = _normality_record(series, normality_alpha)
            if record is not None:
                report.normality_checks[col] = record
            if warning:
                normality_warnings.append(warning)
    report.warnings.extend(outlier_warnings)
    report.warnings.extend(normality_warnings)

    # 5. 小样本警告
    if report.n_complete < 30:
        report.warnings.append(
            f"⚠ 所检数值列均无缺失的记录仅 {report.n_complete} 条，样本量较小。"
            "参数检验的可靠性和效应量估计可能不够稳定。"
        )

    return report

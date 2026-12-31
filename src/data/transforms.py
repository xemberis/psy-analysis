"""数据变换引擎：计算变量、重新编码、筛选样本

心理学问卷数据处理的核心三件套，替代 SPSS 的 Compute / Recode / Select Cases。
支持自然语言意图驱动（AI 解析后调用）和直接 API 调用两种方式。
"""
import ast
import math
import operator
import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any


@dataclass
class TransformResult:
    """数据变换结果"""
    success: bool = True
    df: Optional[pd.DataFrame] = None
    description: str = ""
    rows_before: int = 0
    rows_after: int = 0
    new_columns: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


# ===========================================================================
# 计算变量（Compute Variable）
# ===========================================================================

def compute_mean(df: pd.DataFrame, items: List[str], new_col: str) -> TransformResult:
    """计算指定题目的均值（忽略缺失值）。

    用途：量表总分 = 各题目均值
    """
    result = TransformResult(rows_before=len(df))
    missing = [c for c in items if c not in df.columns]
    if missing:
        result.success = False
        result.description = f"列不存在: {missing}"
        return result

    df = df.copy()
    df[new_col] = df[items].apply(pd.to_numeric, errors="coerce").mean(axis=1)
    result.df = df
    result.rows_after = len(df)
    result.new_columns = [new_col]
    result.description = f"已计算 {new_col} = mean({', '.join(items)})"
    return result


def compute_sum(df: pd.DataFrame, items: List[str], new_col: str) -> TransformResult:
    """计算指定题目的总和。

    用途：量表总分 = 各题目求和
    """
    result = TransformResult(rows_before=len(df))
    missing = [c for c in items if c not in df.columns]
    if missing:
        result.success = False
        result.description = f"列不存在: {missing}"
        return result

    df = df.copy()
    df[new_col] = df[items].apply(pd.to_numeric, errors="coerce").sum(axis=1)
    result.df = df
    result.rows_after = len(df)
    result.new_columns = [new_col]
    result.description = f"已计算 {new_col} = sum({', '.join(items)})"
    return result


_FORMULA_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_FORMULA_UNARYOPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_MAX_FORMULA_LEN = 500
_MAX_FORMULA_NODES = 200
_MAX_FORMULA_EXPONENT = 100


def _eval_formula_ast(df: pd.DataFrame, formula: str):
    """严格白名单 AST 算术求值器，杜绝代码注入与指数 DoS。"""
    if not isinstance(formula, str) or not formula.strip():
        raise ValueError("公式不能为空")
    if len(formula) > _MAX_FORMULA_LEN:
        raise ValueError(f"公式长度超过 {_MAX_FORMULA_LEN} 字符上限")
    tree = ast.parse(formula, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > _MAX_FORMULA_NODES:
        raise ValueError("公式过于复杂，超出节点数上限")

    def _eval(node):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            val = node.value
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError("公式仅支持有限数字常量")
            return val
        if isinstance(node, ast.Name):
            if node.id.startswith("_") or node.id not in df.columns:
                raise ValueError(f"未知列或非法标识符: {node.id}")
            return df[node.id]
        if isinstance(node, ast.UnaryOp):
            op = _FORMULA_UNARYOPS.get(type(node.op))
            if op is None:
                raise ValueError("公式包含不支持的一元运算符")
            return op(_eval(node.operand))
        if isinstance(node, ast.BinOp):
            op = _FORMULA_BINOPS.get(type(node.op))
            if op is None:
                raise ValueError("公式包含不支持的二元运算符")
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow):
                if isinstance(right, (int, float)):
                    if abs(right) > _MAX_FORMULA_EXPONENT:
                        raise ValueError(f"幂指数绝对值不能超过 {_MAX_FORMULA_EXPONENT}")
                elif isinstance(right, pd.Series):
                    numeric_r = pd.to_numeric(right, errors="coerce")
                    if numeric_r.abs().max() > _MAX_FORMULA_EXPONENT:
                        raise ValueError(f"幂指数绝对值不能超过 {_MAX_FORMULA_EXPONENT}")
            return op(left, right)
        raise ValueError(f"公式包含不支持的语法节点: {type(node).__name__}")

    return _eval(tree)


def compute_formula(df: pd.DataFrame, new_col: str, formula: str) -> TransformResult:
    """通过公式计算新变量（仅允许列名与基础算术运算）。

    支持示例：
    - "Q1 + Q2 + Q3"
    - "(Q1 + Q2) / 2"
    - "age * 12"
    """
    result = TransformResult(rows_before=len(df))
    df = df.copy()

    try:
        df[new_col] = _eval_formula_ast(df, formula)
        result.df = df
        result.rows_after = len(df)
        result.new_columns = [new_col]
        result.description = f"已计算 {new_col} = {formula}"
    except Exception as e:
        result.success = False
        result.description = f"公式计算失败: {e}"

    return result


# ===========================================================================
# 重新编码（Recode）
# ===========================================================================

def reverse_score(
    df: pd.DataFrame,
    items: List[str],
    scale_max: int,
    scale_min: int = 1,
    suffix: str = "_R",
) -> TransformResult:
    """反向计分。

    公式：新分 = scale_max + scale_min - 原分
    如 5 点量表 (1-5)：reverse = 6 - original

    参数：
        items: 需要反向计分的题目列名
        scale_max: 量表最大值（如 5 点量表填 5）
        scale_min: 量表最小值（默认 1）
        suffix: 反向计分后新列名后缀（默认 "_R"）

    越界校验（s1023-02，残余面①收口）：与问卷计分链同款口径（决议#17
    「非法输入直接报错不静默」）——任一列存在量表域 [scale_min, scale_max]
    之外的非空取值（如哨兵 999）即整单拒绝，零新列产出；NaN/非数值仍按
    原口径置 NaN，不受影响。
    """
    result = TransformResult(rows_before=len(df))
    missing = [c for c in items if c not in df.columns]
    if missing:
        result.success = False
        result.description = f"列不存在: {missing}"
        return result

    df = df.copy()
    total = scale_max + scale_min
    # 先整批校验再计算：任一列越界即拒，避免半成品新列
    numeric_cols: Dict[str, pd.Series] = {}
    for item in items:
        col_data = pd.to_numeric(df[item], errors="coerce")
        out_of_range = col_data.notna() & ((col_data < scale_min) | (col_data > scale_max))
        n_out = int(out_of_range.sum())
        if n_out:
            result.success = False
            result.df = None
            result.description = (
                f"越界值校验失败：列 {item} 存在 {n_out} 个量表域 "
                f"[{scale_min}, {scale_max}] 之外的取值"
                f"（首个位置：行索引 {out_of_range.idxmax()}）"
                f"——反向计分拒绝静默产出错向新列"
            )
            return result
        numeric_cols[item] = col_data

    new_cols = []
    for item in items:
        new_name = f"{item}{suffix}"
        df[new_name] = total - numeric_cols[item]
        new_cols.append(new_name)

    result.df = df
    result.rows_after = len(df)
    result.new_columns = new_cols
    result.description = f"已反向计分 {len(items)} 题（{scale_min}-{scale_max} 量表），新列: {', '.join(new_cols)}"
    return result


def recode_bins(
    df: pd.DataFrame,
    col: str,
    bins: List[float],
    labels: List[str],
    new_col: Optional[str] = None,
) -> TransformResult:
    """连续变量分箱（如年龄→年龄段）。

    参数：
        col: 原始列名
        bins: 分箱边界，如 [0, 18, 35, 60, 100]
        labels: 各区间标签，如 ["未成年", "青年", "中年", "老年"]
        new_col: 新列名（默认为 col + "_group"）

    箱外校验（s1023-02，残余面②收口）：pd.cut 对箱界之外的非空数值会静默
    置 NaN（哨兵值如 999 就这样无声消失＝「列级分桶缝」）——现改为：任一
    非空取值落在 [bins[0], bins[-1]] 之外即整单拒绝，零新列产出；NaN/非
    数值仍按原口径置 NaN。
    """
    result = TransformResult(rows_before=len(df))
    if col not in df.columns:
        result.success = False
        result.description = f"列 {col} 不存在"
        return result

    df = df.copy()
    if new_col is None:
        new_col = f"{col}_group"

    col_data = pd.to_numeric(df[col], errors="coerce")
    lo, hi = float(bins[0]), float(bins[-1])
    out_of_range = col_data.notna() & ((col_data < lo) | (col_data > hi))
    n_out = int(out_of_range.sum())
    if n_out:
        result.success = False
        result.df = None
        result.description = (
            f"越界值校验失败：列 {col} 存在 {n_out} 个分箱边界 "
            f"[{lo:g}, {hi:g}] 之外的取值"
            f"（首个位置：行索引 {out_of_range.idxmax()}）"
            f"——分箱拒绝静默丢弃（哨兵值请先清洗）"
        )
        return result

    df[new_col] = pd.cut(
        col_data,
        bins=bins,
        labels=labels,
        include_lowest=True,
    )

    result.df = df
    result.rows_after = len(df)
    result.new_columns = [new_col]
    result.description = f"已将 {col} 分箱为 {labels}，存入 {new_col}"
    return result


def recode_map(
    df: pd.DataFrame,
    col: str,
    mapping: Dict[Any, Any],
    new_col: Optional[str] = None,
) -> TransformResult:
    """值映射重编码。

    参数：
        col: 原始列
        mapping: 旧值→新值的映射，如 {1: "男", 2: "女"} 或 {"非常不满意": "不满意", "不满意": "不满意"}
        new_col: 新列名（默认覆盖原列）
    """
    result = TransformResult(rows_before=len(df))
    if col not in df.columns:
        result.success = False
        result.description = f"列 {col} 不存在"
        return result

    df = df.copy()
    target = new_col if new_col else col
    df[target] = df[col].map(mapping).fillna(df[col])

    result.df = df
    result.rows_after = len(df)
    result.new_columns = [target] if new_col else []
    result.description = f"已重编码 {col} → {target}（{len(mapping)} 种映射）"
    return result


# ===========================================================================
# 筛选样本（Select Cases）
# ===========================================================================

_MAX_CONDITION_LEN = 1024
_MAX_CONDITION_NODES = 128
_COMPARE_OPS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}


def _eval_condition_ast(df: pd.DataFrame, condition: str) -> pd.Series:
    """严格白名单 AST 布尔筛选求值器，杜绝代码注入。"""
    if not isinstance(condition, str) or not condition.strip():
        raise ValueError("筛选条件不能为空")
    if len(condition) > _MAX_CONDITION_LEN:
        raise ValueError(f"筛选条件长度超过 {_MAX_CONDITION_LEN} 字符上限")
    tree = ast.parse(condition, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > _MAX_CONDITION_NODES:
        raise ValueError("筛选条件过于复杂，超出节点数上限")

    def _to_bool_series(val) -> pd.Series:
        if isinstance(val, pd.Series):
            if not pd.api.types.is_bool_dtype(val):
                raise ValueError("筛选条件必须计算为布尔表达式")
            return val.fillna(False).astype(bool)
        if isinstance(val, (bool, np.bool_)):
            return pd.Series(bool(val), index=df.index, dtype=bool)
        raise ValueError("筛选条件必须计算为布尔表达式")

    def _eval(node):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            val = node.value
            if val is None or isinstance(val, (bool, str)):
                return val
            if isinstance(val, (int, float)) and math.isfinite(val):
                return val
            raise ValueError("筛选条件仅支持基本常量")
        if isinstance(node, ast.Name):
            if node.id.startswith("_") or node.id not in df.columns:
                raise ValueError(f"未知列或非法标识符: {node.id}")
            return df[node.id]
        if isinstance(node, (ast.List, ast.Tuple)):
            items = []
            for elt in node.elts:
                if not isinstance(elt, ast.Constant):
                    raise ValueError("in / not in 列表仅支持常量值")
                items.append(_eval(elt))
            return items
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, (ast.Not, ast.Invert)):
                return ~_to_bool_series(_eval(node.operand))
            op = _FORMULA_UNARYOPS.get(type(node.op))
            if op is None:
                raise ValueError("筛选条件包含不支持的一元运算符")
            return op(_eval(node.operand))
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                acc = _to_bool_series(_eval(node.values[0]))
                for sub in node.values[1:]:
                    acc = acc & _to_bool_series(_eval(sub))
                return acc
            if isinstance(node.op, ast.Or):
                acc = _to_bool_series(_eval(node.values[0]))
                for sub in node.values[1:]:
                    acc = acc | _to_bool_series(_eval(sub))
                return acc
            raise ValueError("筛选条件包含不支持的布尔运算符")
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.BitAnd):
                return _to_bool_series(_eval(node.left)) & _to_bool_series(_eval(node.right))
            if isinstance(node.op, ast.BitOr):
                return _to_bool_series(_eval(node.left)) | _to_bool_series(_eval(node.right))
            op = _FORMULA_BINOPS.get(type(node.op))
            if op is None:
                raise ValueError("筛选条件包含不支持的二元运算符")
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow):
                if isinstance(right, (int, float)) and not isinstance(right, bool):
                    if abs(right) > _MAX_FORMULA_EXPONENT:
                        raise ValueError(f"幂指数绝对值不能超过 {_MAX_FORMULA_EXPONENT}")
                elif isinstance(right, pd.Series):
                    numeric_r = pd.to_numeric(right, errors="coerce")
                    if numeric_r.abs().max() > _MAX_FORMULA_EXPONENT:
                        raise ValueError(f"幂指数绝对值不能超过 {_MAX_FORMULA_EXPONENT}")
            return op(left, right)
        if isinstance(node, ast.Compare):
            left = _eval(node.left)
            acc = None
            for cmp_op, comparator in zip(node.ops, node.comparators):
                right = _eval(comparator)
                if isinstance(cmp_op, (ast.In, ast.NotIn)):
                    if not isinstance(right, list):
                        raise ValueError("in / not in 右侧必须为常量列表或元组")
                    step = left.isin(right) if isinstance(left, pd.Series) else (left in right)
                    if isinstance(cmp_op, ast.NotIn):
                        step = ~step if isinstance(step, pd.Series) else (not step)
                else:
                    fn = _COMPARE_OPS.get(type(cmp_op))
                    if fn is None:
                        raise ValueError("筛选条件包含不支持的比较运算符")
                    step = fn(left, right)
                step_mask = _to_bool_series(step)
                acc = step_mask if acc is None else (acc & step_mask)
                left = right
            return acc
        raise ValueError(f"筛选条件包含不支持的语法节点: {type(node).__name__}")

    return _to_bool_series(_eval(tree))


def filter_by_condition(
    df: pd.DataFrame,
    condition: str,
) -> TransformResult:
    """按条件筛选样本（仅允许列名、基础比较与布尔/算术运算）。

    支持示例：
    - "gender == '女'"
    - "age > 18 and age < 65"
    - "18 < age < 65"
    - "score >= 60"
    - "group in ['实验组', '对照组']"
    """
    result = TransformResult(rows_before=len(df))
    try:
        mask = _eval_condition_ast(df, condition)
        filtered = df.loc[mask]
        result.df = filtered
        result.rows_after = len(filtered)
        result.description = f"筛选条件: {condition}（{result.rows_before} → {result.rows_after} 行）"
        if result.rows_after == 0:
            result.warnings.append("筛选后无数据，请检查条件是否正确。")
    except Exception as e:
        result.success = False
        result.description = f"筛选条件错误: {e}"
    return result


def filter_outliers(
    df: pd.DataFrame,
    cols: List[str],
    method: str = "zscore",
    threshold: float = 3.0,
) -> TransformResult:
    """异常值筛除。

    方法：
    - "zscore": Z 分数绝对值 > threshold 的为异常值
    - "iqr": 超出 Q1-1.5*IQR 或 Q3+1.5*IQR 的为异常值
    """
    result = TransformResult(rows_before=len(df))
    missing = [c for c in cols if c not in df.columns]
    if missing:
        result.success = False
        result.description = f"列不存在: {missing}"
        return result

    df_num = df.copy()
    for c in cols:
        df_num[c] = pd.to_numeric(df_num[c], errors="coerce")

    mask = pd.Series(True, index=df.index)

    if method == "zscore":
        from scipy import stats
        for c in cols:
            z = np.abs(stats.zscore(df_num[c].dropna()))
            valid_idx = df_num[c].dropna().index
            outlier_idx = valid_idx[z > threshold]
            mask.loc[outlier_idx] = False
    elif method == "iqr":
        for c in cols:
            q1 = df_num[c].quantile(0.25)
            q3 = df_num[c].quantile(0.75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            mask &= (df_num[c] >= lower) & (df_num[c] <= upper) | df_num[c].isna()

    filtered = df[mask]
    n_removed = result.rows_before - len(filtered)
    result.df = filtered
    result.rows_after = len(filtered)
    result.description = f"异常值筛除（{method}, 阈值={threshold}）：移除 {n_removed} 行"
    if n_removed > result.rows_before * 0.1:
        result.warnings.append(f"移除比例超过 10%（{n_removed}/{result.rows_before}），请确认阈值设置。")
    return result


def filter_by_values(
    df: pd.DataFrame,
    col: str,
    keep_values: Optional[List[Any]] = None,
    exclude_values: Optional[List[Any]] = None,
) -> TransformResult:
    """按值列表筛选/排除样本。

    参数：
        col: 筛选列
        keep_values: 保留这些值的样本
        exclude_values: 排除这些值的样本
    """
    result = TransformResult(rows_before=len(df))
    if col not in df.columns:
        result.success = False
        result.description = f"列 {col} 不存在"
        return result

    if keep_values is not None:
        filtered = df[df[col].isin(keep_values)]
        desc = f"保留 {col} 为 {keep_values} 的样本"
    elif exclude_values is not None:
        filtered = df[~df[col].isin(exclude_values)]
        desc = f"排除 {col} 为 {exclude_values} 的样本"
    else:
        result.success = False
        result.description = "需指定 keep_values 或 exclude_values"
        return result

    result.df = filtered
    result.rows_after = len(filtered)
    result.description = f"{desc}（{result.rows_before} → {result.rows_after} 行）"
    return result

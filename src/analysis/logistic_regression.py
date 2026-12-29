"""分类 Logistic 回归。保持原始标签、对比方向及未舍入的估计。"""
from dataclasses import dataclass, field
from numbers import Real
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .categorical_fit import fit_categories, grouped_calibration
from .group_sample import group_interval, missing_group_mask


class LogisticInputError(ValueError):
    """可以向使用者直接说明的分类模型输入或拟合问题。"""


@dataclass
class LogisticResult:
    test_type: str
    model_summary: pd.DataFrame
    coef_table: pd.DataFrame
    classification_table: Optional[pd.DataFrame] = None
    accuracy: float = 0.0
    pseudo_r2: Dict[str, float] = field(default_factory=dict)
    odds_ratios: Optional[pd.DataFrame] = None
    hosmer_lemeshow: Optional[Dict[str, float]] = None
    n_obs: int = 0
    n_events: int = 0
    categories: List[str] = field(default_factory=list)
    warning: str = ""
    dependent_var: str = ""
    confidence: float = .95
    reference: Optional[str] = None
    event: Optional[str] = None
    model_chi2: float = 0.
    p_value: float = 1.
    model_df: int = 0
    threshold: Optional[float] = None
    baseline_accuracy: float = 0.
    counts: List[int] = field(default_factory=list)
    numeric_outcome: bool = False

    @property
    def ci_label(self):
        return f"{100*self.confidence:g}%"


def prepare_input(df, dv, ivs):
    if not ivs or not dv or dv in ivs or len(ivs) != len(set(ivs)):
        raise LogisticInputError("结局变量和预测变量不能重复，至少需要一个预测变量。")
    if not df.columns.is_unique or not set([dv, *ivs]).issubset(df.columns):
        raise LogisticInputError("请检查模型中的列是否都存在且列名唯一。")
    frame = df.copy(deep=False)
    frame[dv] = frame[dv].mask(missing_group_mask(frame[dv].astype(object)))
    for name in ivs:
        raw = df[name]
        values = pd.to_numeric(raw, errors="coerce")
        if (values.isna() & ~missing_group_mask(raw.astype(object))).any():
            raise LogisticInputError(f"预测变量「{name}」含非数值类别，请先完成编码。")
        frame[name] = values.replace([np.inf, -np.inf], np.nan)
    return frame


def _label(value):
    if isinstance(value, Real) and not isinstance(value, (bool, np.bool_)) and float(value).is_integer():
        return str(int(value))
    return str(value)


def outcome_levels(y, kind, reference=None, order=None):
    """Return display and fitting order together. Never relabel a different baseline."""
    values = list(pd.unique(y.dropna()))
    expected = 2 if kind == "binary" else 3
    if len(values) < expected or (kind == "binary" and len(values) != 2):
        requirement = "恰好 2" if kind == "binary" else "至少 3"
        raise LogisticInputError(f"结局变量需要{requirement}个有效类别，当前有 {len(values)} 个。")
    by_name = {_label(v): v for v in values}
    if len(by_name) != len(values):
        raise LogisticInputError("不同结局值会显示为同一标签，请统一编码。")
    numeric = all(isinstance(v, (Real, np.bool_)) for v in values)
    levels = sorted(values) if numeric else sorted(values, key=_label)
    if kind == "ordinal":
        if order is not None and len(order):
            requested = [_label(v) for v in order]
            if len(requested) != len(values) or set(requested) != set(by_name):
                raise LogisticInputError("类别顺序必须恰好列出每个有效类别一次。")
            return [by_name[key] for key in requested]
        if isinstance(y.dtype, pd.CategoricalDtype) and y.dtype.ordered:
            return [v for v in y.cat.categories if v in values]
        if numeric:
            return levels
        raise LogisticInputError("文本结局需要指定从低到高的类别顺序，不能按字母或拼音猜测。")
    if reference is not None:
        if _label(reference) not in by_name:
            raise LogisticInputError("参照类别不在有效样本中，请重新选择。")
        ref = by_name[_label(reference)]
    elif kind == "binary" and (set(by_name) == {"0","1"} or set(by_name) == {"False","True"}):
        ref = levels[0]
    else:
        counts = y.value_counts()
        ref = max(levels, key=lambda key: counts[key])
    return [ref, *[v for v in levels if v != ref]]


def _cox_snell_r2(model, n):
    return float(-np.expm1(2 * (model.llnull - model.llf) / n))


def _nagelkerke_r2(model, n):
    maximum = -np.expm1(2 * model.llnull / n)
    return _cox_snell_r2(model,n) / maximum if maximum > 0 else 0.


def _hosmer_lemeshow(y_true, y_pred_prob, g=10):
    return grouped_calibration(y_true, y_pred_prob, g) or dict(chi2=np.nan,df=np.nan,p=np.nan)


def _odds(value):
    with np.errstate(over="ignore", under="ignore"):
        ratio = float(np.exp(value))
    return ratio if np.isfinite(ratio) and ratio > 0 else None


def _fit(df, dv, ivs, kind, *, confidence, reference=None, order=None, threshold=.5):
    from statsmodels.tools.sm_exceptions import PerfectSeparationError, PerfectSeparationWarning
    if not (0 < confidence < 1 and 0 < threshold < 1):
        raise LogisticInputError("置信水平和分类阈值必须在 0 与 1 之间。")
    ivs = list(ivs)
    clean = prepare_input(df, dv, ivs)
    clean = clean.dropna(subset=[dv,*ivs])
    levels = outcome_levels(clean[dv], kind, reference, order)
    names = [_label(value) for value in levels]
    y = pd.Categorical(clean[dv], categories=levels).codes.astype(int)
    x = clean[ivs].to_numpy(dtype=float)
    counts = np.bincount(y)
    n, p = x.shape
    k = len(levels)
    try:
        # A separated fit can overflow before the solver can report its failure.
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            ans = fit_categories(x,y,"nominal" if kind == "multinomial" else kind,confidence)
    except (np.linalg.LinAlgError, ArithmeticError, PerfectSeparationError, PerfectSeparationWarning,
            ValueError, RuntimeError) as exc:
        raise LogisticInputError("无法稳定估计分类模型。请检查常量、完全共线、类别过少、完全分离或未收敛。") from exc
    if kind == "binary" and (ans["prob"][y==1,1].min() > ans["prob"][y==0,1].max()):
        raise LogisticInputError("出现完全分离，常规极大似然估计不可用。")
    label = f"{confidence*100:g}%"
    rows = []
    warning = []
    if len(df) != n:
        warning.append(f"排除 {len(df)-n} 条不完整记录。")
    if counts.min() < 10*p:
        warning.append(f"最小类别有 {min(counts)} 个样本，估计可能不稳定。")
    if kind == "ordinal":
        terms = [(None, v, "预测变量") for v in ivs]
        terms.extend((None, f"阈值: {a}/{b}", "阈值") for a,b in zip(names,names[1:]))
        warning.append("有序模型假定各分界点共用同一斜率，需另行核查比例优势假设。")
    else:
        terms = [(f"{v} vs {names[0]}", name, "预测变量" if idx else "截距")
                 for v in names[1:] for idx,name in enumerate(["常量",*ivs])]
    for j,(contrast,name,role) in enumerate(terms):
        b,se = float(ans["coef"][j]),float(ans["se"][j])
        lo,hi = float(ans["low"][j]),float(ans["high"][j])
        row = {"对比":contrast} if contrast is not None else {}
        row.update({"变量":name,"类型":role,"B":b,"SE":se,"Wald χ²":(b/se)**2,
                    "p":float(ans["p"][j]),"B下限":lo,"B上限":hi})
        odds = [_odds(t) for t in (b,lo,hi)] if role != "阈值" else [None]*3
        if role != "阈值" and None in odds:
            warning.append("有优势比超出浮点数值范围，请查看 B 及其区间或调整单位。")
        row.update({"OR":odds[0],"OR下限":odds[1],"OR上限":odds[2],
                    f"OR {label}CI":group_interval(*odds[1:]) if None not in odds[1:] else "-"})
        rows.append(row)
    coef = pd.DataFrame(rows)
    ratios = coef.loc[coef["类型"]=="预测变量",
                      [c for c in ("对比","变量","OR","OR下限","OR上限",f"OR {label}CI") if c in coef]]
    ratios = ratios.rename(columns={f"OR {label}CI":f"{label} CI"}).reset_index(drop=True)
    predicted = ((ans["prob"][:,1] >= threshold).astype(int) if kind=="binary"
                 else ans["prob"].argmax(axis=1))
    matrix = np.bincount(y*k+predicted,minlength=k*k).reshape(k,k)
    table = pd.DataFrame(matrix,index=pd.Index(names,name="实际"),columns=pd.Index(names,name="预测"))
    accuracy = float(np.trace(matrix) / n)
    pseudo = {"McFadden R²":float(ans["mcf"])}
    info = {"观测数":n,"类别数":k,"置信水平":label}
    if kind != "ordinal":
        info["参照类别"] = names[0]
    else:
        info["从低到高"] = " < ".join(names)
    hl = None
    if kind == "binary":
        info.update({"事件类别":names[1],"事件数":int(counts[1]),"分类阈值":threshold})
        pseudo.update({"Cox-Snell R²":ans["cs"],"Nagelkerke R²":ans["nk"]})
        hl = _hosmer_lemeshow(y, ans["prob"][:,1])
        if not np.isfinite(hl["p"]):
            warning.append("样本或有效概率分组不足，未计算 Hosmer–Lemeshow 检验。")
    info.update({"模型 χ²":ans["lr"],"df":ans["df"],"p":ans["model_p"],**pseudo,
                 "样本内分类准确率":accuracy,"多数类基线":float(counts.max()/n)})
    return LogisticResult(
        test_type=kind, model_summary=pd.DataFrame(info.items(), columns=["指标","值"]),
        coef_table=coef, classification_table=table, accuracy=accuracy,
        pseudo_r2=pseudo, odds_ratios=ratios, hosmer_lemeshow=hl, n_obs=n,
        n_events=int(counts[1]) if kind=="binary" else 0, categories=names, counts=counts.tolist(),
        warning=" ".join(dict.fromkeys(warning)), dependent_var=dv, confidence=confidence,
        numeric_outcome=all(isinstance(v, Real) and not isinstance(v, (bool, np.bool_)) for v in levels),
        reference=names[0] if kind!="ordinal" else None,
        event=names[1] if kind=="binary" else None, model_chi2=ans["lr"],
        model_df=ans["df"], p_value=ans["model_p"],
        threshold=threshold if kind=="binary" else None, baseline_accuracy=float(counts.max()/n),
    )


def binary_logistic(df, dv, ivs, reference=None, *, confidence=.95, threshold=.5):
    """Estimate event vs reference. For 0/1 outcomes the default reference is 0."""
    return _fit(df,dv,ivs,"binary",confidence=confidence,reference=reference,threshold=threshold)


def ordinal_logistic(df, dv, ivs, *, order=None, confidence=.95):
    """Cumulative logit, with declared low-to-high outcome order."""
    return _fit(df,dv,ivs,"ordinal",confidence=confidence,order=order)


def multinomial_logistic(df, dv, ivs, reference=None, *, confidence=.95):
    """Fit all category contrasts jointly with the selected level coded zero."""
    return _fit(df,dv,ivs,"multinomial",confidence=confidence,reference=reference)

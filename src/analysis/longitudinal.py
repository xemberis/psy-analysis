"""完整个案的交叉滞后面板模型和线性潜增长曲线模型。"""
from __future__ import annotations

from dataclasses import dataclass, field
from importlib.util import find_spec
from numbers import Real
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

from .cfa import compute_rmsea_ci
from .group_sample import group_number
from .growth_stats import linear_growth
from .panel_spec import growth_spec, growth_syntax, panel_spec
from .panel_stats import gaussian_panel, panel_syntax

SEMOPY_AVAILABLE = find_spec("semopy") is not None


@dataclass
class LongitudinalResult:
    test_type: str = "clpm"
    subtype: str = "CLPM"
    n_obs: int = 0
    n_waves: int = 0
    fit_indices: Dict[str,float] = field(default_factory=dict)
    path_table: pd.DataFrame = field(default_factory=pd.DataFrame)
    growth_params: Optional[pd.DataFrame] = None
    model_syntax: str = ""
    apa_text_zh: str = ""
    warnings: List[str] = field(default_factory=list)
    confidence_level: float = .95
    time_scores: List[float] = field(default_factory=list)
    column_map: Dict[str,str] = field(default_factory=dict)


def _sample(df, spec, confidence):
    if (isinstance(confidence,bool) or not isinstance(confidence,Real)
            or not 0 < confidence < 1):
        raise ValueError("置信水平须在 0 和 1 之间。")
    for name in spec.columns:
        if name not in df or not isinstance(df[name],pd.Series):
            raise ValueError(f"波次列或预测变量缺失或重名，请核对「{name}」。")
    clean = df[spec.columns].apply(pd.to_numeric,errors="coerce").dropna().astype(float)
    n = len(clean)
    if n < 30:
        raise ValueError(f"完整个案只有 {n} 条，纵向模型至少需要 30 条完整记录。")
    if not np.isfinite(clean.to_numpy()).all() or (clean.nunique()<2).any():
        raise ValueError("纵向模型选列存在无穷值或恒定列。")
    notes = []
    if n < len(df):
        notes.append(f"纵向模型另排除 {len(df)-n} 条不完整个案，最终保留 {n} 条。")
    return clean,notes


def _fit_values(out, sample, regressors=None):
    """Conditional likelihood when growth predictors are fixed. RMSEA uses N-1."""
    n,k = sample.shape
    df,chi = out["df"],out["chi2"]
    q = 0 if regressors is None else regressors.shape[1]
    centered = sample-sample.mean(0)
    if q:
        controls = regressors-regressors.mean(0)
        controls = controls/controls.std(0)
        centered = centered-controls@np.linalg.lstsq(controls,centered,rcond=None)[0]
    log_det = 2*np.log(np.diag(np.linalg.cholesky(centered.T@centered/n))).sum()
    parameters = k*(k+1)//2 + k*(q+1) - df
    deviance = n*(k*(1+np.log(2*np.pi))+log_det)+chi
    fit = {"chi2":chi,"DoF":df,"df":df,"SRMR":out["srmr"],
           "AIC":float(deviance+2*parameters),"BIC":float(deviance+np.log(n)*parameters)}
    if df<=0 or out.get("boundary",False):
        return fit
    p = float(stats.chi2.sf(chi,df))
    fit.update({"p":p,"chi2 p-value":p,"chi2/df":chi/df,
                "RMSEA":float(np.sqrt(max(0.,chi-df)/(df*(n-1))))})
    null, null_df = out["baseline"],out["baseline_df"]
    if null>null_df and null_df>0:
        num = max(0.,chi-df)
        fit["CFI"] = 1-num/max(num,null-null_df)
        fit["TLI"] = (null/null_df-chi/df)/(null/null_df-1)
    lo,hi = compute_rmsea_ci(chi,df,n)
    if np.isfinite([lo,hi]).all() and 0<=lo<=hi and hi>0:
        fit["RMSEA 90% CI (LB)"] = lo
        fit["RMSEA 90% CI (UB)"] = hi
    return fit


def _fit_summary(fit):
    if fit["df"]==0:
        return "该模型为饱和模型，自由度为 0，不能用全局拟合优度评价模型。"
    text = [f"χ²({fit['df']}) = {group_number(fit['chi2'])}"]
    for key in ("CFI","TLI","RMSEA","SRMR"):
        if key in fit:
            text.append(f"{key} = {group_number(fit[key])}")
    return "，".join(text)+"。"


def _inference(b, se, confidence):
    if not np.isfinite([b,se]).all() or se<=0:
        raise ValueError("模型参数或标准误无效。")
    width = stats.norm.isf((1-confidence)/2)*se
    return {"SE":float(se),"p":float(2*stats.norm.sf(abs(b/se))),
            "CI下限":float(b-width),"CI上限":float(b+width),"置信水平":f"{100*confidence:g}%"}


def cross_lagged_panel_model(df, x_waves, y_waves, *, random_intercept=False, confidence=.95):
    """相邻两波的双向预测。随机截距模型仅报告个体内的结构路径。"""
    spec = panel_spec(x_waves,y_waves,random_intercept)
    clean,notes = _sample(df,spec,confidence)
    sample = clean.to_numpy()
    n,k = len(clean),len(spec.x)
    try:
        out = gaussian_panel(sample,random_intercept)
        fit = _fit_values(out,sample)
    except ImportError as exc:
        raise ImportError("随机截距交叉滞后模型需要 semopy。") from exc
    except (ValueError,np.linalg.LinAlgError) as exc:
        raise ValueError(f"交叉滞后模型不可估计，需复核共线性、收敛和方差边界。{exc}") from exc
    names = (spec.x,spec.y)
    rows = []
    for (j,to,source),(b,se,beta) in sorted(out["paths"].items()):
        rows.append({"路径":f"{names[source][j-1]} → {names[to][j]}",
                     "类型":"自回归 (AR)" if source==to else "交叉滞后 (CL)",
                     "B":b,"β":beta,**_inference(b,se,confidence)})
    if random_intercept:
        notes.append("表中仅列个体内的滞后路径，随机截距与固定测量载荷不计入路径数。")
    else:
        notes.append("经典 CLPM 混合了个体内和个体间的变异，不能直接作个体内因果解释。")
    subtitle = "RI-CLPM" if random_intercept else "CLPM"
    mapping = {f"{name}{j+1}":col for j in range(k) for name,col in zip("xy",[spec.x[j],spec.y[j]])}
    return LongitudinalResult(
        test_type="clpm", subtype=subtitle,n_obs=n,n_waves=k,
        fit_indices=fit,path_table=pd.DataFrame(rows),model_syntax=panel_syntax(k,random_intercept),
        column_map=mapping,confidence_level=confidence,warnings=notes,
        apa_text_zh=f"{subtitle} 检验 {k} 波双向预测关系（N = {n}），路径报告 {100*confidence:g}% 置信区间。"
                    +_fit_summary(fit))


def latent_growth_curve_model(df, waves, *, time_scores=None, predictors=None, confidence=.95):
    """同时估计增长均值、协变量效应和方差。截距为在时间零、协变量均值处的水平。"""
    spec = growth_spec(waves,time_scores,predictors)
    clean,notes = _sample(df,spec,confidence)
    y = clean[list(spec.waves)].to_numpy()
    x = clean[list(spec.predictors)].to_numpy()
    try:
        out = linear_growth(y,spec.times,x)
        fit = _fit_values(out,y,x)
    except (ValueError,np.linalg.LinAlgError) as exc:
        raise ValueError(f"潜增长模型无法得到有效估计，需复核时间、共线性和协方差。{exc}") from exc
    coef,se,H = out["coef"],out["se"],out["latent"]
    k,n = len(spec.waves),len(clean)
    if spec.times[0]!=0:
        notes.append(f"首波在时间 {spec.times[0]:g}。截距为时间 0 的估计，不等于首波观测均值。")
    if spec.predictors:
        notes.append("预测变量以样本均值为中心。表中方差与协方差为控制预测变量后的残余个体差异。")
    if out["boundary"]:
        notes.append("方差参数到达边界。常规整体拟合检验不适用，固定效应的正态近似区间应谨慎解读。")
    notes.append("SRMR 按协方差残差计算。拟合优度包含对线性均值轨迹的约束。")
    rows = []
    for j,(name,meaning) in enumerate([("截距均值 (Mean I)","时间 0 的平均水平"),
                                      ("线性变化率均值 (Mean S)","每单位时间的平均变化量")]):
        rows.append({"参数":name,"估计值":float(coef[0,j]),"说明":meaning,
                     **_inference(coef[0,j],se[0,j],confidence)})
    for name,value,meaning in [("截距方差 (Var I)",H[0,0],"水平差异"),
                               ("斜率方差 (Var S)",H[1,1],"变化速度差异"),
                               ("截距与斜率协方差 (Cov I,S)",H[0,1],"水平与变化速度的关系")]:
        rows.append({"参数":name,"估计值":float(value),"说明":meaning})
    paths = []
    for j,c in enumerate(spec.predictors):
        for col,tag in enumerate("IS"):
            b = coef[j+1,col]
            variance = out["latent_total"][col,col]
            std = float(b*x[:,j].std()/np.sqrt(variance)) if variance>0 else None
            paths.append({"路径":f"{c} → {tag}","B":float(b),"β":std,
                          **_inference(b,se[j+1,col],confidence)})
    mapping = {f"z{i+1}":c for i,c in enumerate(spec.waves)}
    mapping.update({f"c{i+1}":c for i,c in enumerate(spec.predictors)})
    return LongitudinalResult(
        test_type="lgcm",subtype="LGCM",n_obs=n,n_waves=k,fit_indices=fit,
        path_table=pd.DataFrame(paths),growth_params=pd.DataFrame(rows),
        model_syntax=growth_syntax(spec),time_scores=list(spec.times),column_map=mapping,
        confidence_level=confidence,warnings=notes,
        apa_text_zh=f"线性潜增长曲线模型（LGCM，{k} 波，N = {n}）估计时间 0 的平均水平 "
                    f"I = {group_number(coef[0,0])}，每单位时间的平均变化 S = {group_number(coef[0,1])}。"
                    f"固定效应报告 {100*confidence:g}% 置信区间。"+_fit_summary(fit))

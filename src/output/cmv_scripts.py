"""Reproduce the unrotated correlation spectrum and the optional paired MLW fits."""
from types import SimpleNamespace

from .contrast_settings import contrast_settings
from .listwise_scripts import listwise_settings


def cmv_settings(plan, output):
    fit = output.get("result")
    meta = output.get("missing_meta")
    recorded = getattr(plan, "cmv_fit", None)
    sample = getattr(plan, "scale_sample", None)
    if fit is not None:
        recorded = dict(items=getattr(fit, "source_items", None),
                        factors=getattr(fit, "source_factors", None),
                        varying=getattr(fit, "varying_items", None),
                        compared=getattr(fit, "ulmc_performed", None))
        sample = dict(listwise_settings(meta), recorded=True, n=getattr(fit, "n_obs", None))
    if recorded is None:
        factors = getattr(plan, "factor_structure", None) or {}
        items = getattr(plan, "scale_items", None) or getattr(plan, "dependent_vars", None)
        items = items or list(dict.fromkeys(v for group in factors.values() for v in group))
        recorded = dict(items=items, factors=factors, varying=None, compared=None)
    elif (not isinstance(recorded, dict) or not isinstance(sample, dict)
          or type(sample.get("n")) is not int or sample["n"] < 10 or not sample.get("recorded")
          or type(recorded.get("compared")) is not bool or not recorded.get("varying")):
        raise ValueError("共同方法偏差检查缺失实际样本或模型信息。")
    items, factors = recorded.get("items"), recorded.get("factors")
    if (not isinstance(items, list) or len(items) < 3 or not all(type(i) is str and i for i in items)
            or len(set(items)) != len(items) or not isinstance(factors, dict)
            or any(type(k) is not str or not isinstance(cols, list) or not all(type(c) is str for c in cols)
                   for k, cols in factors.items())):
        raise ValueError("无法确认原始题项或因子结构。")
    varying = recorded.get("varying")
    if varying is not None and (not isinstance(varying, list) or len(varying) < 3
                                or [v for v in items if v in varying] != varying):
        raise ValueError("原分析的有效变异题项无效。")
    if recorded.get("compared") and not factors:
        raise ValueError("缺少原 ULMC 模型。")
    settings = contrast_settings(SimpleNamespace(
        test_type="common_method_bias", dependent_vars=items,
        missing_strategy=output.get("missing_strategy") or getattr(plan, "missing_strategy", None),
        item_ranges=(meta or {}).get("measurement_bounds", getattr(plan, "item_ranges", None))))
    settings["cmv_fit"] = recorded
    if sample is not None:
        settings["scale_sample"] = sample
    return settings


def cmv_lines(spec):
    items, factors = spec["items"], spec["factors"]
    compared, varying = spec["compared"], spec["varying"]
    py = [f"result = common_method_bias(x, items, factor_structure={factors or None!r})"]
    r = ["stopifnot(n>=10)", "vary <- which(apply(x,2,function(z) length(unique(z))>1))"]
    if varying is not None:
        py += [f"if result.varying_items != {varying!r}: raise ValueError('有效变异题项与原分析不符')",
               f"if result.ulmc_performed != {compared!r}: raise ValueError('ULMC 模型完成状态与原分析不符')"]
        ranks = ",".join(str(items.index(name)+1) for name in varying)
        r.append(f"stopifnot(identical(as.numeric(vary),c({ranks})))")
    py += ["print(result.apa_text_zh)", "print('first root', result.harman_first_eigenvalue,",
           "      'percent', result.harman_first_factor_pct, 'roots > 1', result.harman_n_factors_gt1)",
           "if result.ulmc_performed: print(result.ulmc_comparison.to_string(index=False))",
           "for warning in result.warnings: print(warning)"]
    r.append(_HARMAN)
    if factors:
        if compared is False or {v for group in factors.values() for v in group} != set(items):
            r.append('message("原分析没有得到有效的 ULMC 比较，不能将单项检查视为双模型比较。")')
        else:
            # Pass only positions to the helper. Item labels never become executable syntax.
            groups = [[items.index(v) for v in cols] for cols in factors.values()]
            r.append(_COMPARE.replace("@GROUPS", repr(groups)))
    return py, r


_HARMAN = r"""
stopifnot(length(vary)>=3)
roots <- eigen(cor(x[,vary,drop=FALSE]), symmetric=TRUE, only.values=TRUE)$values
pct <- 100*roots[1]/length(vary)
if(abs(pct-40)<=32*.Machine$double.eps*40) pct <- 40
below <- pct < 40
above_one <- sum(roots>1+8*.Machine$double.eps*length(vary))
print(c(first=roots[1],percent=pct,above_one=above_one),digits=16)
print(c(below_40=below))
# 单项筛查不足以证明或排除共同方法偏差。
"""

_COMPARE = r"""
# 可选双模型比较共用原项目的 MLW 拟合器。请在项目根目录运行，
# 用 Sys.setenv(PSY_PROJECT_PYTHON="...") 指定同版项目的 Python 解释器。
# 基础 R 已独立算出主成分。下列步骤只在本机运行，不下载依赖。
fit_pair <- function(python) {
  stopifnot(file.exists(python))
  script <- tempfile(fileext=".py")
  input <- tempfile(fileext=".csv")
  result <- tempfile(fileext=".csv")
  on.exit(unlink(c(script,input,result)),add=TRUE)
  writeLines(apply(x,1,function(v) paste(sprintf("%.17g",v),collapse=",")),input)
  writeLines(c(
    "import os,sys",
    "sys.path.insert(0,os.getcwd())",
    "import pandas as pd",
    "from src.analysis.cmv import common_method_bias",
    "x=pd.read_csv(sys.argv[1],header=None,float_precision='round_trip')",
    "x.columns=[str(i) for i in range(x.shape[1])]",
    "groups={str(i):list(map(str,g)) for i,g in enumerate(@GROUPS)}",
    "r=common_method_bias(x,list(x),groups)",
    "if not r.ulmc_performed: raise ValueError('ULMC fit unavailable')",
    "r.ulmc_comparison.to_csv(sys.argv[2],index=False,encoding='utf-8')"
  ),script)
  status <- system2(python,c("-B","-X","utf8",shQuote(script),shQuote(input),shQuote(result)))
  if(status!=0) stop("ULMC fit failed; check project environment and model")
  table <- read.csv(result,check.names=FALSE,fileEncoding="UTF-8",stringsAsFactors=FALSE)
  stopifnot(nrow(table)==3)
  table
}
python <- Sys.getenv("PSY_PROJECT_PYTHON")
if(nzchar(python)) {
  comparison <- fit_pair(python)
  print(comparison,digits=16)
  delta <- c(comparison$CFI[3],comparison$RMSEA[3])
  print(c(both_below=all(abs(delta)<c(.010,.015)-8*.Machine$double.eps)))
} else message("未设置 PSY_PROJECT_PYTHON，未进行 ULMC 双模型比较。可直接运行配套 Python 脚本。")
"""

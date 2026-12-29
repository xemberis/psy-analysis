"""Reproduce fitted categorical models from the original CSV and label order."""
from decimal import Decimal
from .contrast_settings import _number, r_string
from .numeric_reference import DECIMAL_SCORE_R


def _bounds(mapping, columns):
    if not isinstance(mapping, dict):
        raise ValueError("请核对预测变量的插补范围。")
    ranges = {}
    for name, pair in mapping.items():
        if name not in columns:
            continue
        if not isinstance(pair, (list,tuple)) or len(pair)!=2:
            raise ValueError("预测变量取值范围应包含两个端点。")
        low,high = map(_number,pair)
        if low>high:
            raise ValueError("预测变量取值范围无效。")
        ranges[name] = [low,high]
    return ranges


def logistic_settings(plan, output):
    fit = (output or {}).get("result")
    columns = list(getattr(plan,"independent_vars",None) or [])
    if fit is not None and getattr(fit,"categories",None) and getattr(fit,"counts",None):
        meta = output.get("missing_meta") or {}
        policy = meta.get("strategy") or getattr(plan,"missing_strategy",None) or "listwise"
        if policy=="pairwise":
            policy = "listwise"
        nums = bool(getattr(fit,"numeric_outcome",False))
        names = list(fit.categories)
        base = sorted(names,key=Decimal if nums else str)
        ranks = {name:i+1 for i,name in enumerate(base)}
        return dict(kind=fit.test_type, numeric=nums, ranks=[ranks[name] for name in names],
                    counts=list(map(int,fit.counts)), confidence=_number(fit.confidence),
                    cutoff=_number(fit.threshold) if fit.test_type=="binary" else .5, policy=policy,
                    bounds=_bounds(meta.get("predictor_bounds", getattr(plan,"item_ranges",None) or {}),columns)
                    if policy=="mean_imputation" else {})
    sample = getattr(plan,"logistic_settings",None)
    if sample is None:
        return None
    if not isinstance(sample,dict) or sample.get("invalid"):
        raise ValueError("分类回归复算设置不完整。")
    policy,kind = sample.get("policy"),sample.get("kind")
    ranks,counts = sample.get("ranks"),sample.get("counts")
    level,cutoff = _number(sample.get("confidence")),_number(sample.get("cutoff"))
    if (policy not in ("listwise","mean_imputation","drop_column")
            or kind not in ("binary","ordinal","multinomial")
            or not 0<level<1 or not 0<cutoff<1 or type(sample.get("numeric")) is not bool
            or not isinstance(ranks,list) or not isinstance(counts,list) or len(ranks)!=len(counts)
            or any(type(i) is not int or i<1 for i in ranks+counts)
            or sorted(ranks)!=list(range(1,len(ranks)+1))
            or (len(ranks)!=2 if kind=="binary" else len(ranks)<3)):
        raise ValueError("分类回归类别顺序、计数或阈值无效。")
    return dict(sample,confidence=level,cutoff=cutoff,bounds=_bounds(sample.get("bounds"),columns))


def fitted_readers(cfg,method,file_name,dv,ivs):
    if cfg["kind"]+"_logistic"!=method or not ivs:
        raise ValueError("分类回归模型与原编码不一致。")
    numeric,policy,level = cfg["numeric"],cfg["policy"],cfg["confidence"]
    sizes,ranks = cfg["counts"],cfg["ranks"]
    order = "labels" if cfg["kind"]=="ordinal" else "[]"
    reference = "None" if cfg["kind"]=="ordinal" else "labels[0]"
    note = "# 使用原始 CSV。空字段为缺失，以原拟合的类别顺序和人数核对，标签 NA 与前导零按原文保留。"
    py = [note, "# 请在项目根目录按原环境执行。", "import numpy as np", "import pandas as pd",
          "from src.parser.intent_resolver import AnalysisPlan", "from src.analysis.runner import run_analysis",
          "from src.analysis.logistic_regression import prepare_input, _label",
          "from src.output.logistic_summary import logistic_summary",
          f"dv, ivs = {dv!r}, {ivs!r}",
          f"df = pd.read_csv({str(file_name)!r},dtype=str,keep_default_na=False,na_values=[''])",
          "for col in ivs:", "    df[col] = df[col].replace({'True':'1','False':'0'})"]
    if numeric:
        py.append("df[dv] = pd.to_numeric(df[dv],errors='raise')")
    py += ["clean = prepare_input(df,dv,ivs)",
           "clean = clean.dropna(subset=[dv]" + ("" if policy=="mean_imputation" else "+ivs") + ")",
           "values = sorted(pd.unique(clean[dv]))",
           f"if len(values)!={len(ranks)}: raise ValueError('结局类别数量已改变')",
           f"labels = [_label(values[i-1]) for i in {ranks!r}]",
           f"plan = AnalysisPlan({method!r},[dv],ivs,reference_category={reference},category_order={order},",
           f"    confidence_level={level!r},classification_threshold={cfg['cutoff']!r},",
           f"    missing_strategy={policy!r},item_ranges={cfg['bounds']!r})",
           "output = run_analysis(df,plan)", "res = output['result']",
           "if res is None: raise ValueError(output['errors'])",
           f"if res.categories!=labels or res.counts!={sizes!r}: raise ValueError('类别顺序或各组样本数不符')",
           "print(logistic_summary(res))", "print(res.coef_table.to_string(index=False))",
           "print(res.classification_table)"]
    r = [note, 'if (.Platform$OS.type=="windows" && !isTRUE(l10n_info()[["UTF-8"]])) '
         'invisible(Sys.setlocale("LC_CTYPE", ".UTF-8"))',
         f'df <- read.csv({r_string(file_name)},check.names=FALSE,colClasses="character",'
         'fileEncoding="UTF-8-BOM",na.strings="",stringsAsFactors=FALSE)',DECIMAL_SCORE_R,
         "vars <- c("+",".join(map(r_string,[dv,*ivs]))+")", "stopifnot(!anyDuplicated(names(df)))",
         "d <- df[,vars,drop=FALSE]", 'names(d) <- c("y",paste0("x",seq_len(ncol(d)-1)))',
         "print(setNames(vars,names(d)))",
         r'd <- d[!is.na(d$y) & nzchar(trimws(d$y,whitespace="[\\h\\v]")),,drop=FALSE]']
    if numeric:
        r += ["d$y <- decimal_score(d$y)", "d <- d[is.finite(d$y),,drop=FALSE]"]
    r += ["d[-1] <- lapply(d[-1],function(v){",
          '  v[which(v=="True")] <- "1"', '  v[which(v=="False")] <- "0"',
          "  x <- decimal_score(v)",
          r'  stopifnot(!any(is.na(x) & !is.na(v) & nzchar(trimws(v,whitespace="[\\h\\v]"))))',
          "  x[!is.finite(x)] <- NA_real_", "  x", "})"]
    for col,(low,high) in cfg["bounds"].items():
        v="d$x"+str(1+ivs.index(col))
        r.append(f"{v}[which({v} < {low!r} | {v} > {high!r})] <- NA_real_")
    if policy=="mean_imputation":
        r.append("d[-1] <- lapply(d[-1],function(v){v[is.na(v)] <- mean(v,na.rm=TRUE); v})")
    r += ["d <- na.omit(d)", f"level <- {level!r}", "zcrit <- qnorm((1+level)/2)",
          'base_levels <- sort(unique(d$y))' if numeric else 'base_levels <- sort(unique(enc2utf8(d$y)),method="radix")',
          f"stopifnot(length(base_levels)=={len(ranks)})",
          "labels <- base_levels[c("+",".join(map(str,ranks))+")]",
          "stopifnot(all(tabulate(match(d$y,labels))==c("+",".join(map(str,sizes))+")))",
          "labels <- as.character(labels)", "stopifnot(!anyDuplicated(labels))"]
    return py,r

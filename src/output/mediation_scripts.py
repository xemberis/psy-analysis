"""Reproduce the fitted path model instead of silently inheriting defaults."""
from numbers import Integral

from .contrast_settings import contrast_settings, r_string
from .listwise_scripts import listwise_settings, screen_lines
from .mediation_reference import MEDIATION_R
from .numeric_reference import DECIMAL_SCORE_R


def _roles(plan, family):
    iv = list(getattr(plan, "independent_vars", None) or [])
    dv = list(getattr(plan, "dependent_vars", None) or [])
    full = iv + dv
    w = None
    if family == "moderated_mediation":
        if len(iv) >= 2 and dv and (len(iv) >= 3 or getattr(plan, "grouping_var", None)):
            w = iv[2] if len(iv) >= 3 else plan.grouping_var
            core = [iv[0], iv[1], dv[0], w]
        elif len(full) >= 4:
            w = full[2]
            core = [full[0], full[1], full[-1], w]
        else:
            raise ValueError("有调节的中介分析需要指定 X、M、Y、W。")
    elif family == "serial_mediation":
        if len(full) < 4:
            raise ValueError("链式中介至少需要两个中介变量。")
        core = [*full[:3], full[-1]]
    else:
        if len(full) < 3:
            raise ValueError("请指定 X、M、Y。")
        core = full
    covs = [c for c in (getattr(plan, "covariates", None) or []) if c and c not in core]
    cols = core + covs
    if not all(isinstance(n, str) and n for n in cols) or len(set(cols)) != len(cols):
        raise ValueError("中介变量缺失或重复。")
    return cols, covs, w


def mediation_settings(plan, output, family):
    fit = output.get("result")
    meta = output.get("missing_meta") or {}
    cfg = contrast_settings(plan, fit)
    if meta.get("strategy") and meta["strategy"] != cfg["missing_strategy"]:
        raise ValueError("缺失策略与拟合时不同。")
    cols, _, w = _roles(plan, family)
    original = getattr(fit, "mediation_columns", ())
    if original and (list(original) != cols or fit.test_type != family):
        raise ValueError("所选路径变量和已拟合模型不一致。")
    count = getattr(plan, "n_bootstrap", 5000)
    seed = getattr(fit, "bootstrap_seed", getattr(plan, "bootstrap_seed", 42))
    method = getattr(fit, "bootstrap_method", getattr(plan, "bootstrap_method", "bc"))
    model = getattr(plan, "process_model", "model7") or "model7"
    if original:
        count = fit.bootstrap_ci.iloc[0]["尝试次数"]
        if w:
            model = fit.model_summary.loc[fit.model_summary["指标"] == "PROCESS 模型", "值"].iat[0]
    if (not isinstance(count, Integral) or isinstance(count, bool) or count < 2 or
            not isinstance(seed, Integral) or isinstance(seed, bool) or seed < 0 or
            method not in ("bc", "percentile")):
        raise ValueError("请核对重抽次数、种子和区间方法。")
    cfg.update(n_bootstrap=int(count), bootstrap_seed=int(seed), bootstrap_method=method)
    if w:
        model = str(model).lower().strip()
        if model not in ("model7", "model8", "model14", "model15", "model58", "model59"):
            raise ValueError("不支持的调节中介模型编号。")
        cfg.update(process_model=model, grouping_var=w)
    sample = getattr(plan, "mediation_sample", None)
    if sample is None:
        sample = dict(listwise_settings(meta), recorded=bool(meta))
        if meta:
            sample.update(imputed=[c for c in cols if c in meta.get("imputed_cols", [])],
                          filter_group=bool(meta.get("moderator_filtered")))
        if original:
            sample.update(n=int(fit.mediation_n), text=bool(fit.moderator_text),
                          valid=int(fit.bootstrap_ci.iloc[0]["Bootstrap n"]))
    if (not isinstance(sample, dict) or sample.get("invalid") or
            ("n" in sample and (type(sample["n"]) is not int or sample["n"] < 2)) or
            ("valid" in sample and (type(sample["valid"]) is not int or not 2 <= sample["valid"] <= count))):
        raise ValueError("原中介模型的样本设置或重抽计数无效。")
    screen_lines(sample)
    return dict(cfg, mediation_sample=sample)


def _vector(values):
    return "c(" + ",".join(map(r_string, values)) + ")" if values else "character(0)"


def mediation_scripts(plan, output, family, file_name):
    cfg = mediation_settings(plan, output, family)
    sample = cfg["mediation_sample"]
    cols, covs, w = _roles(plan, family)
    mod = bool(w)
    x = cols[0]
    y = cols[len(cols)-len(covs)-1-int(mod)]
    meds = cols[1:cols.index(y)]
    count, seed, mode = cfg["n_bootstrap"], cfg["bootstrap_seed"], cfg["bootstrap_method"]
    level, missing = cfg["confidence_level"], cfg["missing_strategy"]
    note = f"# 原始 UTF-8 CSV，保持行列顺序。缺失留空。{missing}，{100*level:g}% 区间，{count} 次重抽。"
    if not sample.get("recorded"):
        note += "\n# 缺少原始筛选记录。请核对样本、重抽设置和模型类型。"
    py = [note, "# 使用项目 Python 环境。", "import pandas as pd", "import numpy as np",
          "from src.analysis import advanced",
          f"df = pd.read_csv({str(file_name)!r},dtype=str,keep_default_na=False,na_values=[''])",
          f"cols = {cols!r}"]
    r = [note, 'if (.Platform$OS.type == "windows" && !isTRUE(l10n_info()[["UTF-8"]])) {',
         '  invisible(Sys.setlocale("LC_CTYPE", ".UTF-8"))', '}',
         f'df <- read.csv({r_string(file_name)},check.names=FALSE,colClasses="character",'
         'fileEncoding="UTF-8-BOM",na.strings="",stringsAsFactors=FALSE)',
         DECIMAL_SCORE_R, f"cols <- {_vector(cols)}",
         "stopifnot(all(cols %in% names(df)),!anyDuplicated(names(df)))", "labels <- NULL"]
    if missing == "listwise":
        left, right = screen_lines(sample)
        py.extend(left)
        r.extend(right)
    py += ["df = df[cols].copy()", "def number(s):",
           "    try: return s.astype(float)",
           "    except (TypeError, ValueError): return pd.to_numeric(s, errors='coerce')"]
    r += ["df <- df[,cols,drop=FALSE]"]
    if mod:
        py += [f"w = {w!r}", "df[w] = df[w].mask(df[w].str.strip()=='')"]
        r += ["w <- cols[4]", "df[[w]][!nzchar(trimws(df[[w]]))] <- NA_character_"]
        if sample.get("filter_group"):
            py.append("df = df.loc[df[w].notna()].copy()")
            r.append("df <- df[!is.na(df[[w]]),,drop=FALSE]")
        if sample.get("text"):
            py += ["if df[w].nunique()!=2: raise ValueError('请核对二分类调节变量')"]
            r += ['labels <- sort(unique(enc2utf8(df[[w]][!is.na(df[[w]])])),method="radix")',
                  'stopifnot(length(labels)==2L)', "df[[w]] <- match(df[[w]],labels)-1L"]
        elif "text" not in sample:
            py += ["if not pd.to_numeric(df[w].dropna(),errors='coerce').isna().any(): df[w] = number(df[w])"]
            r += ["if(any(is.na(decimal_score(df[[w]])) & !is.na(df[[w]]))) {",
                  '    labels <- sort(unique(enc2utf8(df[[w]][!is.na(df[[w]])])),method="radix")',
                  '    stopifnot(length(labels)==2L)', "    df[[w]] <- match(df[[w]],labels)-1L",
                  "} else df[[w]] <- decimal_score(df[[w]])"]
    measures = [c for c in cols if c != w or sample.get("text") is False]
    py.append(f"for nm in {measures!r}: df[nm] = number(df[nm])")
    r.append(f"for(nm in {_vector(measures)}) df[[nm]] <- decimal_score(df[[nm]])")
    if missing == "mean_imputation":
        impute = sample.get("imputed", measures)
        if not isinstance(impute, list) or not all(c in measures for c in impute):
            raise ValueError("原模型的插补列不匹配。")
        for c in impute:
            py.append(f"v = df[{c!r}]")
            r.append(f"v <- df[[{r_string(c)}]]")
            if c in cfg.get("item_ranges", {}):
                low, high = cfg["item_ranges"][c]
                py.append(f"v = v.where(v.between({low!r},{high!r}))")
                r.append(f"v[v < {low!r} | v > {high!r}] <- NA_real_")
            py.append(f"df[{c!r}] = v.fillna(v.mean())")
            r += ["v[is.na(v)] <- mean(v,na.rm=TRUE)", f"df[[{r_string(c)}]] <- v"]
    n = sample.get("n")
    if n is not None:
        py += [f"if len(df.dropna()) != {n}: raise ValueError('有效人数与原模型不符，请核对数据和筛选设置')"]
    r.append(f"expected <- {n if n is not None else 'NULL'}")
    med_type = "moderated" if mod else ("serial" if family == "serial_mediation" else "parallel")
    model = cfg.get("process_model", "model6" if med_type == "serial" else "model4")
    args = f"{x!r}, {meds[0]!r}, {y!r}, {w!r}, model_type={model!r}" if mod else f"{x!r}, {meds!r}, {y!r}"
    py += [f"res = advanced.{family}_analysis(df, {args}, covariates={covs!r}, "
           f"n_bootstrap={count}, seed={seed}, confidence={level!r}, method={mode!r})"]
    if sample.get("valid") is not None:
        py += [f"if res.bootstrap_ci.iloc[0]['Bootstrap n'] != {sample['valid']}:",
               "    raise ValueError('有效重抽次数与原分析不同，请核对原表、行序和运行环境')"]
    py += ["print(res.model_summary)", "print(res.coef_table)", "print(res.bootstrap_ci)",
           "if res.contrasts is not None: print(res.contrasts)",
           "if res.imm_table is not None: print(res.imm_table)",
           "if res.missing_warning: print(res.missing_warning)",
           "# 可选核对。按最终完整样本生成从 1 开始的重抽位置，供 R 的 replay_draws 使用。",
           "# 默认不分配整张行号矩阵，也不写出任何文件。",
           "def resample_positions():",
           f"    rng = np.random.default_rng({seed})",
           f"    for _ in range({count}):",
           "        yield rng.integers(0, res.mediation_n, size=res.mediation_n) + 1"]
    if level != .95:
        r.append("# 本脚本使用指定的置信水平，已覆盖常用的 95% 默认值。")
    rseed = seed
    if seed > 2147483647:
        rseed = seed % 2147483647
        r.append(f"# NumPy 种子 {seed} 超过 R 可用范围，R 独立复算种子取余为 {rseed}。")
    r += [MEDIATION_R, f'replay_draws <- replay_PROCESS(df, med.type = "{med_type}", model="{model}",',
          f"    meds={_vector(meds)}, controls={_vector(covs)}, confidence={level!r},",
          f'    method="{mode}", attempts={count}, seed={rseed})',
          'answer <- replay_draws()', 'print(answer,digits=10)']
    return {"python": "\n".join(py), "r": "\n".join(r)}

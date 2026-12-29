"""Recreate the fitted sample of complete participants, without saving their IDs."""
from .contrast_settings import r_string
from .listwise_scripts import listwise_settings, screen_lines
from .numeric_reference import DECIMAL_SCORE_R


def wave_sample(plan, output):
    if not output or not output.get("missing_meta"):
        return getattr(plan, "wave_sample", None)
    fit, meta = output.get("result"), output["missing_meta"]
    if not getattr(fit, "n_subjects", None):
        raise ValueError("没有可复算的完整被试数。")
    if meta.get("strategy") != (getattr(plan, "missing_strategy", None) or "listwise"):
        raise ValueError("缺失处理策略与已完成的分析不同。")
    data = meta.get("mixed_sample") if fit.test_type == "mixed" else listwise_settings(meta)
    if not isinstance(data, dict):
        raise ValueError("请重新分析并核对测量样本。")
    return dict(data, n=int(fit.n_subjects))


def _ints(seq):
    if not isinstance(seq, list) or len(seq)<2 or any(type(i) is not int or i<1 for i in seq):
        raise ValueError("测量样本记录无效。")
    return "c(" + ",".join(map(str,seq)) + ")"


def _mixed_checks(sample, columns, tags, py, r, py_after, r_after):
    width, flags, sizes = (sample.get(k) for k in ("width","numeric","sizes"))
    r_sizes = _ints(sizes)
    extra = sample.get("extra")
    if (type(width) is not int or width<1 or not isinstance(flags,list) or len(flags)!=len(tags)
            or any(type(v) is not bool for v in flags) or sum(sizes)!=sample["n"] or not isinstance(extra,list)):
        raise ValueError("混合设计标签列或人数无效。")
    py.append(f"if df.shape[1]!={width}: raise ValueError('核对原始列序与列数')")
    r.append(f"stopifnot(ncol(df)=={width})")
    # Only restore missingness. Duplicate visits must be checked before removal.
    required = list(columns)+list(tags)
    for pair in extra:
        if (not isinstance(pair,list) or len(pair)!=2 or any(type(i) is not int for i in pair)
                or not 1 <= pair[0] <= width or pair[1] < 1):
            raise ValueError("混合设计筛选位置或缺失数无效。")
        pos,count = pair
        py += [f"col = df.columns[{pos-1}]", "absent = df[col].isna()",
               f"if col in {required!r} or absent.sum()!={count}: raise ValueError('请核对筛选列缺失数和列序')",
               "df[col] = np.where(absent,np.nan,1.)"]
        cols = ",".join(map(r_string, required))
        r += [f"absent <- is.na(df[[{pos}]])", f"stopifnot(sum(absent)=={count},!(names(df)[{pos}] %in% c({cols})))",
              f"df[[{pos}]] <- ifelse(absent,NA_real_,1)"]
    for name,numeric in zip(tags,flags):
        if numeric:
            py += [f"z = df[{name!r}]", f"df[{name!r}] = z.where(np.isfinite(z.astype(float)))"]
            r += [f"z <- df[[{r_string(name)}]]", "z[!is.finite(decimal_score(z))] <- NA_character_",
                  f"df[[{r_string(name)}]] <- z"]
    for key in ("groups","waves"):
        seq = sample.get(key)
        if key=="waves" and seq is None:
            continue
        ordinals = _ints(seq)
        if sorted(seq)!=list(range(1,len(seq)+1)) or (key=="groups" and len(seq)!=len(sizes)):
            raise ValueError("测次或分组顺序记录无效。")
        py_after += [f"order = sorted(range(1,len({key})+1), key=lambda i: str({key}[i-1]))",
                     f"if order!={seq!r}: raise ValueError('请核对分组、测次和原始行序')"]
        r_after.append(f'stopifnot(identical(order(enc2utf8(as.character(model[["{key}"]])),method="radix"),'
                       f'as.integer({ordinals})))')
    return f", sizes={sizes!r}", f", sizes={r_sizes}"


def wave_lines(plan, output, file_name, columns, policy, tags=()):
    sample = wave_sample(plan, output)
    locale = ['if (.Platform$OS.type=="windows" && !isTRUE(l10n_info()[["UTF-8"]])) '
              'invisible(Sys.setlocale("LC_CTYPE", ".UTF-8"))']
    if sample is None:
        note = "# 旧记录缺少样本信息，请核对自动识别的列类型与完整被试数。"
        return ([note, f"data = pd.read_csv({str(file_name)!r},float_precision='round_trip')"],
                [note, *locale, f"data <- read.csv({r_string(file_name)},check.names=FALSE,stringsAsFactors=FALSE,",
                 '                  fileEncoding="UTF-8-BOM",na.strings=c("", "NA", "NaN", "N/A", "NULL"))'],
                policy, "", "", [], [])
    if not isinstance(sample,dict) or type(sample.get("n")) is not int or sample["n"]<2:
        raise ValueError("完整被试数无效。")
    n = sample["n"]
    note = f"# 原策略 {policy}。空字段表示缺失，保留编号和测次原文。请保持行列顺序。"
    py = [note, f"df = pd.read_csv({str(file_name)!r},dtype=str,keep_default_na=False,na_values=[''])"]
    r = [note, *locale, f'df <- read.csv({r_string(file_name)},check.names=FALSE,colClasses="character",'
         'fileEncoding="UTF-8-BOM",na.strings="",stringsAsFactors=FALSE)', DECIMAL_SCORE_R]
    for name in columns:
        py += [f"v = pd.to_numeric(df[{name!r}],errors='coerce').astype(float)",
               f"df[{name!r}] = v.where(np.isfinite(v))"]
        r += [f"v <- decimal_score(df[[{r_string(name)}]])", "v[!is.finite(v)] <- NA_real_",
              f"df[[{r_string(name)}]] <- v"]
    py_after = [f"if not (answer['n']=={n}).all(): raise ValueError('完整被试数与原分析不符')"]
    r_after = [f"stopifnot(all(answer$n=={n}))"]
    py_opt = r_opt = ""
    if tags:
        py_opt, r_opt = _mixed_checks(sample, columns, tags, py, r, py_after, r_after)
    elif policy=="listwise":
        p,q = screen_lines(sample)
        py.extend(p)
        r.extend(q)
        policy = "pairwise"
    return py+["data = df"],r+["data <- df"],policy,py_opt,r_opt,py_after,r_after

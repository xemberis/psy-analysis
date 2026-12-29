"""Selected-column replay and the inference reported for one repeated factor."""

DEFAULT_DRAWS = 5000
MAX_R_SEED = 2147483647

SELECTED_WITHIN_R = r'''selected_within <- function(raw,cols,level=.95,draws=5000L,seed=42L,
                            policy="listwise",bounds=list()) {
  stopifnot(length(cols)>=2L,length(cols)<=12L,!anyDuplicated(cols),
            !anyDuplicated(names(raw)),all(cols %in% names(raw)),
            policy %in% c("listwise","mean_imputation"),
            level>=.8,level<=.999,draws==0 || (draws>=2 && draws<=20000))
  d <- raw[,cols,drop=FALSE]
  for(v in cols) {
    value <- d[[v]]
    x <- suppressWarnings(as.numeric(value))
    stopifnot(all(is.na(value) | !is.na(x)))
    x[!is.finite(x)] <- NA_real_
    d[[v]] <- x
  }
  answer <- within_model(d,cols,level,draws,seed,policy,bounds)
  answer$draws <- draws
  answer$seed <- seed
  answer$confidence <- level
  answer
}'''


def reference_within(plan, lines, number, literal):
    # Reading the method defaults must not load the estimation code in the UI process.
    from src.output.within_reference import WITHIN_R

    options = plan.get("options") or {}
    policy = options.get("missing_strategy", "listwise")
    if policy not in ("listwise", "mean_imputation"):
        raise ValueError("重复测量需要完整被试或按测量列均值插补。")
    setup = ["limits <- list()"]
    for name, interval in (options.get("item_ranges") or {}).items():
        if name not in plan["variables"] or len(interval) != 2:
            raise ValueError("题项范围必须对应所选测量。")
        lo, hi = map(number, interval)
        setup.append(f"limits[[{literal(name)}]] <- c({lo},{hi})")
    draws = number(options.get("n_bootstrap", DEFAULT_DRAWS))
    seed = number(options.get("seed", 42))
    return "\n".join([
        *lines,
        "# 宽表每名参与者一行。保持原始行序，以同一行号同步重抽全部条件。",
        "# 显著性依据 report_df1、report_df2 和 report_p。p 列为未校正对照。",
        "# adjusted 为 1 表示采用 Greenhouse-Geisser。两个条件不检验球形性。",
        "# eta_g 采用整行百分位区间。valid 为有效次数，draws 为计划次数，0 次不估计区间。",
        "# 插补时先屏蔽各列的界外值，再按相应测量列的均值填充缺测。",
        WITHIN_R,
        SELECTED_WITHIN_R,
        *setup,
        f'answer <- selected_within(raw,cols,level,{draws},{seed},"{policy}",limits)',
        "print(answer)",
        "",
    ])


def record_within(response, result, n_before, meta):
    from src.analysis.anova import repeated_inference

    n = result.n_subjects
    response.update(n=n, n_range=[n, n])
    prep = response["preprocessing"]
    prep.update(n_before=n_before, n_after=n, rows_removed=n_before-n)
    if meta.get("strategy") == "mean_imputation":
        prep["imputed_cells"] = meta.get("imputed_cells", {})
        prep["oob_intercepted"] = meta.get("oob_intercepted", {})
    df1, df2, p = repeated_inference(result)
    effect = result.table.iloc[0]
    corrected = result.corrected_table is not None
    stats = response["statistics"]
    stats.pop("is_welch", None)
    stats.update(
        f_stat=float(effect["F"]), df1=float(df1), df2=float(df2), p_value=float(p),
        p_uncorrected=float(effect["p"]), eta_p=float(effect["η²p"]), eta_g=float(result.effect_size),
        correction="Greenhouse-Geisser" if corrected else "none",
        bootstrap_valid=result.bootstrap_valid, bootstrap_requested=result.bootstrap_requested,
        bootstrap_seed=result.bootstrap_seed,
    )
    for table in response["tables"]:
        if corrected and table["title"] == "方差分析表":
            table["title"] = "未校正方差分析表（对照）"
        if table["title"] == "重复测量报告":
            table["columns"].extend(["F", "偏 η²"])
            table["rows"][0].extend([stats["f_stat"], stats["eta_p"]])
    if corrected:
        reason = ("球形性无法检验" if result.sphericity["passed"] is None else "球形性检验未通过")
        response["warnings"].append(f"{reason}，请使用重复测量报告中的 Greenhouse-Geisser 校正自由度与 p。")
    if 0 < result.bootstrap_requested < 100:
        response["warnings"].append("整行重抽次数少于 100，区间端点可能不稳定。正式报告前请增加重抽次数。")
    if result.bootstrap_valid < result.bootstrap_requested:
        response["warnings"].append(
            f"有效重抽 {result.bootstrap_valid}/{result.bootstrap_requested} 次。"
            "重抽后无总变异的样本已排除，有效次数不足两次时不报告区间。"
        )

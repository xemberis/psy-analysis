"""Validated parameters shared by t tests and between-subjects ANOVA exports."""
from math import isfinite
from numbers import Integral, Real


def settings_key(method):
    if method in ("meta", "meta_analysis"):
        return "meta_settings"
    if method in ("hlm", "hierarchical_linear_model", "mixed_effects"):
        return "hlm_settings"
    if method in ("cohens_kappa", "fleiss_kappa"):
        return "rating_settings"
    if method in ("binary_logistic", "ordinal_logistic", "multinomial_logistic", "logistic_regression"):
        return "logistic_settings"
    if method in ("mediation", "serial_mediation", "moderated_mediation"):
        return "mediation_settings"
    if method == "moderation":
        return "moderation_settings"
    if method in ("pearson_corr", "spearman_corr", "partial_corr", "point_biserial",
                  "pearson_correlation", "spearman_correlation", "partial_correlation"):
        return "correlation_settings"
    if method in ("manova", "mancova"):
        return "manova_settings"
    if method == "ancova":
        return "ancova_settings"
    if method in ("mann_whitney", "mann_whitney_u", "wilcoxon", "wilcoxon_signed_rank",
                  "kruskal_wallis", "friedman"):
        return "rank_settings"
    if method in ("cronbach_alpha", "split_half", "icc", "test_retest", "omega", "mcdonald_omega", "mcdonalds_omega",
                  "efa", "exploratory_factor_analysis", "common_method_bias", "harman", "cmv"):
        return "scale_settings"
    if method in ("linear_regression", "multiple_regression", "hierarchical_regression"):
        return "regression_settings"
    if method == "chi_square_gof":
        return "gof_settings"
    if method == "mixed_anova":
        return "mixed_settings"
    if method in ("repeated_measures_anova", "repeated_anova", "rm_anova"):
        return "within_settings"
    if method in ("two_way_anova", "factorial_anova"):
        return "factorial_settings"
    if method in ("one_way_anova", "welch_anova"):
        return "oneway_settings"
    if method in ("independent_ttest", "paired_ttest", "one_sample_ttest",
                  "independent_t_test", "paired_t_test"):
        return "t_settings"
    return None


def _number(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError("分析参数必须是有限数值。")
    return float(value)


def r_string(value):
    import json
    return json.dumps(str(value), ensure_ascii=False)


def contrast_settings(plan, fitted=None):
    """Settings shared by the direct download and the paper bundle."""
    if getattr(plan, "test_type", "") == "chi_square_gof" or getattr(fitted, "test_type", "") == "gof":
        from .frequency_scripts import frequency_settings
        return {"frequency_settings": frequency_settings(plan, fitted)}
    confidence = _number(getattr(fitted, "confidence_level", getattr(plan, "confidence_level", .95)))
    if not 0 < confidence < 1:
        raise ValueError("置信水平应介于 0 和 1 之间。")
    strategy = getattr(plan, "missing_strategy", None) or "listwise"
    if strategy not in ("pairwise", "listwise", "drop_column", "mean_imputation"):
        raise ValueError("不支持的缺失值处理方法。")
    settings = {"confidence_level": confidence, "missing_strategy": strategy}
    if getattr(plan, "test_type", "") == "one_sample_ttest":
        mu = getattr(fitted, "test_value", None)
        if mu is None:
            mu = getattr(plan, "test_value", None)
        settings["test_value"] = 0 if mu is None else _number(mu)
    key = settings_key(getattr(plan, "test_type", ""))
    repeated = key in ("within_settings", "mixed_settings")
    if key == "mixed_settings":
        long = len(getattr(plan, "independent_vars", None) or []) > 1
        settings["grouping_var"] = getattr(plan, "grouping_var", None) or ("subject" if long else None)
    if repeated:
        count = getattr(fitted, "bootstrap_requested", getattr(plan, "n_bootstrap", 5000))
        seed = getattr(fitted, "bootstrap_seed", getattr(plan, "bootstrap_seed", 42))
        if (isinstance(count, bool) or not isinstance(count, Integral) or count < 0 or count == 1
                or isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed <= 2147483647):
            raise ValueError("重抽次数或随机种子无效。")
        settings.update(n_bootstrap=int(count), bootstrap_seed=int(seed))
    if strategy == "mean_imputation":
        measures = list(getattr(plan, "dependent_vars", None) or [])
        all_items = repeated or key in ("scale_settings", "ancova_settings", "manova_settings", "correlation_settings")
        if key == "moderation_settings":
            all_items = True
            measures = (measures[:1] + list(getattr(plan, "independent_vars", None) or [])[:2]
                        + list(getattr(plan, "covariates", None) or []))
        if key == "mediation_settings":
            all_items = True
            measures.extend(getattr(plan, "independent_vars", None) or [])
            measures.extend(getattr(plan, "covariates", None) or [])
            if getattr(plan, "grouping_var", None):
                measures.append(plan.grouping_var)
        if key == "manova_settings":
            measures.extend(getattr(plan, "covariates", None) or [])
        if key == "ancova_settings":
            measures = measures[:1] + list(getattr(plan, "covariates", None) or [])
        if not all_items and getattr(plan, "test_type", "") not in {"paired_ttest", "paired_t_test"}:
            measures = measures[:1]
        bounds = getattr(plan, "item_ranges", None) or {}
        settings["item_ranges"] = {}
        for col in (measures if all_items else measures[:2]):
            if col not in bounds:
                continue
            low, high = map(_number, bounds[col])
            if low > high:
                raise ValueError("测量范围的最小值大于最大值。")
            settings["item_ranges"][col] = [low, high]
    return settings


def scale_settings(plan, output):
    from .listwise_scripts import listwise_settings

    fitted = output.get("result")
    meta = output.get("missing_meta")
    efa = getattr(plan, "test_type", "") in ("efa", "exploratory_factor_analysis")
    cmv = getattr(plan, "test_type", "") in ("common_method_bias", "harman", "cmv")
    if cmv:
        from .cmv_scripts import cmv_settings
        return cmv_settings(plan, output)
    if efa and fitted is not None:
        from types import SimpleNamespace
        from .efa_scripts import fitted_settings
        fit = fitted_settings(fitted)
        plan = SimpleNamespace(test_type="efa", dependent_vars=fit["items"], efa_fit=fit,
                               missing_strategy=output.get("missing_strategy") or getattr(plan, "missing_strategy", None),
                               item_ranges=(meta or {}).get("measurement_bounds", getattr(plan, "item_ranges", None)))
    elif getattr(fitted, "rating_columns", None):
        from types import SimpleNamespace
        plan = SimpleNamespace(
            test_type=fitted.test_type, dependent_vars=list(fitted.rating_columns),
            missing_strategy=output.get("missing_strategy") or getattr(plan, "missing_strategy", None),
            item_ranges=(meta or {}).get("measurement_bounds", getattr(plan, "item_ranges", None)))
    settings = contrast_settings(plan, fitted)
    if efa and getattr(plan, "efa_fit", None) is not None:
        settings["efa_fit"] = plan.efa_fit
    if getattr(plan, "test_type", "") in ("omega", "mcdonald_omega", "mcdonalds_omega"):
        count = getattr(fitted, "bootstrap_requested", getattr(plan, "n_bootstrap", 5000))
        seed = getattr(fitted, "bootstrap_seed", getattr(plan, "bootstrap_seed", 42))
        if any(isinstance(v, bool) or not isinstance(v, Integral) or v < 0 for v in (count, seed)):
            raise ValueError("ω 的重抽次数和随机种子必须为非负整数。")
        settings.update(n_bootstrap=int(count), bootstrap_seed=int(seed))
    if getattr(fitted, "test_type", None) == "icc":
        settings["icc_type"] = fitted.icc_type
    sample = getattr(plan, "scale_sample", None)
    if meta is not None:
        sample = dict(listwise_settings(meta), recorded=True)
    n = getattr(fitted, "n_cases", None)
    if n is not None:
        sample = dict(sample or {}, n=int(n))
    if sample is not None:
        settings["scale_sample"] = sample
    return settings

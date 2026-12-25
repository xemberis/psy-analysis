"""协调论文向导、快捷入口和自由分析共享的当前结果。"""

from src.ui.wizard_artifacts import WIZARD_EXPORT_KEYS, clear_generated


def _failed(output):
    return any(err.get("severity") == "error" for err in output.get("errors", []))


def detach_wizard_output(state):
    """其他入口接管当前结果时保留题目和选列，不准使用过期上下文写论文。"""
    wizard = state.get("undergrad_wizard_data")
    if not isinstance(wizard, dict):
        return
    plan = wizard.get("plan")
    if getattr(plan, "test_type", None):
        wizard["last_wizard_settings"] = {
            "method": plan.test_type, "dependent": list(plan.dependent_vars),
            "independent": list(plan.independent_vars), "confidence": plan.confidence_level,
        }
    for key in ("analysis_output", "plan", "wizard_results_context", "df", "inspector",
                "method_text", "result_text"):
        wizard.pop(key, None)
    clear_generated(state, WIZARD_EXPORT_KEYS)
    if (state.get("undergrad_step") or 0) >= 6:
        state["undergrad_step"] = 5 if wizard.get("recommended_method") else 4
        wizard["review_required"] = True


def apply_free_analysis(state, plan, output):
    """返回是否接纳本次结果。已有成功分析时，失败尝试不得替换或自动保存它。"""
    previous = state.get("analysis_output")
    state.pop("_confirmed_multi_run", None)
    if _failed(output) and previous and not _failed(previous):
        return False
    detach_wizard_output(state)
    state["analysis_output"] = output
    state["plan"] = plan
    for key in ("_analysis_cache_key", "_ws_export_json", "_ws_export_ts"):
        state.pop(key, None)
    return True


def resume_wizard(state):
    """切回向导或恢复旧断点前检查该步骤需要的数据。"""
    if state.get("undergrad_path") is None:
        return
    step = state.get("undergrad_step") or 1
    wizard = state.get("undergrad_wizard_data") or {}
    if step >= 3 and (state.get("df") is None or not state.get("inspector")):
        step = 2
    elif step >= 6 and (wizard.get("review_required") or not state.get("analysis_output")):
        step = 5
    if step == 5 and not wizard.get("recommended_method"):
        step = 4
    state["undergrad_step"] = step

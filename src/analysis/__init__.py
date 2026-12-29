"""分析子包。

在首次使用 factor_analyzer 前安装 sklearn 兼容垫片（见 _sklearn_compat.py）：本机 scikit-learn 已把
check_array(force_all_finite=...) 改名为 ensure_all_finite，而 factor_analyzer 仍按旧名调用，
会让 EFA / McDonald ω / CFA 载荷回退全部抛 TypeError。垫片只做参数改名转发，不改数值语义。
任何异常都不允许影响子包导入。
"""

def ensure_sklearn_compat() -> bool:
    """Install the parameter shim only for a path that needs factor_analyzer."""
    try:  # pragma: no cover - missing optional dependency is handled by caller
        from . import _sklearn_compat

        return _sklearn_compat.install()
    except Exception:  # pragma: no cover
        return False

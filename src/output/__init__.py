"""输出系统 — 分析结果格式化、解释和报告生成"""

from .snapshot import (
    SnapshotConfig,
    create_snapshot,
    load_snapshot,
)

_PLOTLY_EXPORTS = (
    "plotly_correlation_heatmap", "plotly_interaction_plot", "plotly_meta_forest", "HAS_PLOTLY",
)

# Reset cached optional exports on reload, just as the old eager import did.
for _name in _PLOTLY_EXPORTS:
    globals().pop(_name, None)


def __getattr__(name):
    if name not in _PLOTLY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        from . import plotly_renderers

        values = {key: getattr(plotly_renderers, key) for key in _PLOTLY_EXPORTS}
    except Exception:
        values = {key: False if key == "HAS_PLOTLY" else None for key in _PLOTLY_EXPORTS}
    globals().update(values)
    return values[name]


def __dir__():
    return sorted(set(globals()) | set(_PLOTLY_EXPORTS))

__all__ = [
    "SnapshotConfig",
    "create_snapshot",
    "load_snapshot",
    "plotly_correlation_heatmap",
    "plotly_interaction_plot",
    "plotly_meta_forest",
    "HAS_PLOTLY",
]

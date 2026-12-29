"""Normalize saved, scripted and interactive longitudinal specifications."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Panel:
    x: tuple[str, ...]
    y: tuple[str, ...]
    random_intercept: bool

    @property
    def columns(self):
        return [name for pair in zip(self.x,self.y) for name in pair]


@dataclass(frozen=True)
class Growth:
    waves: tuple[str, ...]
    times: tuple[float, ...]
    predictors: tuple[str, ...]

    @property
    def columns(self):
        return [*self.waves,*self.predictors]


def _names(items):
    if not isinstance(items,(list,tuple)) or any(not isinstance(s,str) or not s.strip() for s in items):
        raise ValueError("请按测量顺序指定有效的列名。")
    return tuple(items)


def _distinct(columns):
    if len(columns)!=len(set(columns)):
        raise ValueError("波次和预测变量不得共用同一列。")


def panel_spec(x_waves, y_waves, random_intercept=False):
    x,y = _names(x_waves),_names(y_waves)
    if not isinstance(random_intercept,bool):
        raise ValueError("随机截距设置须为布尔值。")
    if len(x)<2 or len(x)!=len(y):
        raise ValueError("CLPM 需要两组等长的波次列，至少 2 波。")
    if random_intercept and len(x)<3:
        raise ValueError("随机截距交叉滞后模型（RI-CLPM）至少需要 3 波。")
    _distinct(x+y)
    return Panel(x,y,random_intercept)


def growth_spec(waves, times=None, predictors=None):
    names = _names(waves)
    covs = _names([] if predictors is None else predictors)
    if len(names)<3:
        raise ValueError("潜增长曲线模型（LGCM）至少需要 3 个波次列。")
    _distinct(names+covs)
    if times is None:
        times = list(range(len(names)))
    if (not isinstance(times,(list,tuple)) or len(times)!=len(names)
            or any(isinstance(t,bool) for t in times)):
        raise ValueError("每个波次应有一个对应的时间值。")
    try:
        time = tuple(map(float,times))
    except (ValueError,TypeError,OverflowError) as exc:
        raise ValueError("时间值必须为有限数。") from exc
    if not all(map(math.isfinite,time)) or any(a>=b for a,b in zip(time,time[1:])):
        raise ValueError("测量时间须为严格递增的有限数。")
    return Growth(names,time,covs)


def from_plan(plan, method=None):
    kind = method or plan.test_type
    data = getattr(plan,"longitudinal_waves",None) or []
    meta = getattr(plan,"meta_cols",None) or {}
    ivs = getattr(plan,"independent_vars",None) or []
    dvs = getattr(plan,"dependent_vars",None) or []
    if isinstance(data,dict):
        data = [data]
    if not isinstance(data,(list,tuple)):
        raise ValueError("无法读取纵向测量的波次设置。")
    spec = data[0] if len(data)==1 and isinstance(data[0],dict) else None
    if kind in ("clpm","ri_clpm","cross_lagged"):
        ri = meta.get("random_intercept",getattr(plan,"test_type","")=="ri_clpm")
        if spec is not None:
            return panel_spec(spec.get("x_waves",[]),spec.get("y_waves",[]),spec.get("random_intercept",ri))
        if data:
            if len(data)!=2:
                raise ValueError("请提供 X 和 Y 的两组完整测量波次。")
            return panel_spec(data[0],data[1],ri)
        return panel_spec(ivs,dvs,ri)
    if kind not in ("lgcm","latent_growth"):
        raise ValueError("未知纵向模型。")
    pred = getattr(plan,"covariates",None) or ivs
    times = meta.get("time_scores",getattr(plan,"time_scores",None))
    if spec is not None:
        return growth_spec(spec.get("waves",[]),spec.get("time_scores",times),spec.get("predictors",pred))
    return growth_spec(data or dvs,times,pred)


def growth_syntax(spec):
    observed = [f"z{i+1}" for i in range(len(spec.waves))]
    lines = ["i =~ " + " + ".join(f"1*{c}" for c in observed),
             "s =~ " + " + ".join(f"{t:.17g}*{c}" for t,c in zip(spec.times,observed)), "i ~~ s"]
    if spec.predictors:
        rhs = " + ".join(f"c{i+1}" for i in range(len(spec.predictors)))
        lines.extend([f"i ~ {rhs}",f"s ~ {rhs}"])
    return "\n".join(lines)

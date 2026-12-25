"""方案B 后台保存 worker（2026-09-11，B-079/psy-snapshot-perf-20260911.md §③）。

分工：
- 主线程（Streamlit UI 线程，autosave.trigger_autosave 内）按引用捕获大表与图像，
  浅拷贝可编辑的收藏和论文元数据容器，不捕获下载缓存；
- 本模块的单 worker 线程把捕获 dict 当作 session_state，喂给
  ``src.utils.workspace.build_workspace_snapshot`` 的私有模块副本执行真实配方，
  再经 project_manager.save_workspace 原子落盘 —— 序列化 + 写盘全部离开 UI 线程；
- 单 worker 只合并同一会话、同一项目的待保存版本。回执也由会话独立持有，
  主线程取出后再更新保存标签。worker 等待下一次任务时不保留上个项目的引用。

约束与前提：
- 不跨线程读 st.session_state：捕获发生在主线程；worker 只碰普通 dict；
- 不全局 monkeypatch streamlit：st 替换发生在 workspace 的私有模块副本上
  （importlib 加载、不注册 sys.modules，主线程用的原模块对象不受影响）；
- 被捕获的大对象（df 等）按 Streamlit 惯例「整体替换、不就地改」；若未来引入
  就地变更，捕获需改为浅拷贝（见 KNOWN_ISSUES「大工作区快照」条目跟进）。
"""

from __future__ import annotations

import importlib.util
import logging
import threading
import time
import types
from collections import OrderedDict
from datetime import datetime
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

_SRC_MODULE = 'src.utils.workspace'

# 换案监控阈值（2026-09-12 h912-06 实测入码，替代设计稿 5MB 假设）。
# 实测基准（tmp/measure_snapshot_threshold_h91206.py，DataFrame.to_csv + base64，
# 与 workspace.build_workspace_snapshot 的序列化配方一致，.venv python 单线程）：
#   CSV 0.37MB→95ms / 5.2MB→1119ms / 21.8MB→4253ms / 44.9MB→8410ms（≈190ms/MB，线性）
#   驻留内存峰值 ≈ 5.2×CSV 体量（21.8MB→114MB / 44.9MB→234MB）
# 阈值取 CSV 10MB ≈ worker 单次序列化 ~2s、内存峰值 ~52MB；超过即日志告警，
# 建议按 docs/insights/psy-snapshot-bg-queue-20260911.md §五 评估方案 A（增量资产化）。
SNAPSHOT_WORKER_CSV_MB_THRESHOLD = 10.0
SNAPSHOT_WORKER_B64_BYTES_THRESHOLD = int(SNAPSHOT_WORKER_CSV_MB_THRESHOLD * 1048576 * 4 / 3)

_lock = threading.Lock()
_cond = threading.Condition(_lock)
_pending = OrderedDict()
MAX_PENDING_SAVES = 8
_busy_project = None
_default_receipt = {}  # 保留直接调用 submit / drain_result 的脚本接口
_last_worker_ms = 0.0
_thread: Optional[threading.Thread] = None
_dropped_coalesced = 0  # 被 newer 捕获覆盖掉的 pending 数（观测用）
_private_mod = None  # workspace 私有副本（懒加载，单 worker 独占）


def _get_private_builder():
    """加载 workspace 私有副本并缓存；其 st 替换为捕获 dict 的壳，配方与源码永远一致。"""
    global _private_mod
    if _private_mod is None:
        spec = importlib.util.find_spec(_SRC_MODULE)
        mod = importlib.util.module_from_spec(spec)
        # workspace.py 内部均为绝对导入，exec 期间复用 sys.modules 缓存；
        # 副本不注册进 sys.modules，主线程 import src.utils.workspace 拿到的仍是原模块。
        spec.loader.exec_module(mod)
        mod.st = types.SimpleNamespace(session_state={})
        _private_mod = mod
    return _private_mod


def _save(project_id, refs):
    """每次保存独立栈帧，释放大表、缓存快照和会话引用。"""
    from src.utils import project_manager as pm

    mod = _get_private_builder()
    mod.st.session_state = refs
    try:
        ws = mod.build_workspace_snapshot()
    finally:
        mod.st.session_state = {}
    b64 = ws.get('df_b64') or ''
    df_mb = round(len(b64) * 3 / 4 / 1048576, 2)
    if len(b64) > SNAPSHOT_WORKER_B64_BYTES_THRESHOLD:
        logger.warning(
            'autosave-bg: 快照 df 序列化体量 %.1fMB 超换案阈值 %.0fMB（CSV 口径），'
            '建议评估方案 A 增量资产化',
            df_mb, SNAPSHOT_WORKER_CSV_MB_THRESHOLD,
        )
    return pm.save_workspace(project_id, ws), df_mb


def _worker_loop():
    global _busy_project, _last_worker_ms
    while True:
        with _cond:
            while not _pending:
                _cond.wait()
            _, (project_id, refs, receipt, ticket) = _pending.popitem(last=False)
            _busy_project = project_id
        t0 = time.perf_counter()
        try:
            ok, df_mb = _save(project_id, refs)
        except Exception:
            logger.debug('autosave-bg: 后台保存失败', exc_info=True)
            ok, df_mb = False, 0.0
        finally:
            del refs
        error = None if ok else '自动保存写入失败，请检查磁盘空间或导出快照'
        with _cond:
            if ticket == receipt["ticket"]:
                receipt["result"] = {
                    'ok': ok, 'error': error, 'project_id': project_id, 'df_b64_mb': df_mb,
                    'saved_at': datetime.now().strftime("%Y-%m-%d %H:%M") if ok else None,
                }
            del receipt
            _last_worker_ms = (time.perf_counter() - t0) * 1000
            _busy_project = None
            _cond.notify_all()


def _ensure_thread() -> None:
    global _thread
    with _cond:
        if _thread is None or not _thread.is_alive():
            _thread = threading.Thread(target=_worker_loop, name='psy-autosave-bg', daemon=True)
            _thread.start()


def submit(project_id: str, refs: Dict[str, Any], *, receipt=None) -> bool:
    """只替换同一会话中同一项目的旧任务。队列满时明确返回未受理。"""
    global _dropped_coalesced
    if receipt is None:
        receipt = _default_receipt
    key = project_id, id(receipt)
    _ensure_thread()
    with _cond:
        if key in _pending:
            _dropped_coalesced += 1
        elif len(_pending) >= MAX_PENDING_SAVES:
            return False
        receipt["ticket"] = receipt.get("ticket", 0) + 1
        receipt.pop("result", None)
        _pending[key] = (project_id, refs, receipt, receipt["ticket"])
        _pending.move_to_end(key)
        _cond.notify_all()
    return True


def drain_result(receipt=None) -> Optional[Dict[str, Any]]:
    """仅取走当前回执对应的结果。"""
    if receipt is None:
        receipt = _default_receipt
    with _cond:
        return receipt.pop("result", None)


def flush(timeout: float = 10.0, *, project_id=None) -> Tuple[bool, float]:
    """切换时仅等待指定项目（包括其他标签页）；退出钩子仍等待整个队列。"""
    def idle():
        if project_id is None:
            return not _pending and _busy_project is None
        return _busy_project != project_id and not any(key[0] == project_id for key in _pending)

    with _cond:
        return _cond.wait_for(idle, timeout=timeout), _last_worker_ms

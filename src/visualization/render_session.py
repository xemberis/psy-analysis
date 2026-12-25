"""一个导出请求共用一个本地 Kaleido 实例。不同会话之间不共享页面、文件或事件循环。"""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack, contextmanager
from contextvars import ContextVar
import logging
from pathlib import Path


_active = ContextVar("psy_figure_render_session", default=None)
_log = logging.getLogger(__name__)


class FigureRenderError(RuntimeError):
    """单张图表绘制失败，不阻断同一批次的其他图表。"""


class _Session:
    def __init__(self):
        self._loop = None
        self._exit = AsyncExitStack()
        self._browser = None
        self._failed_start = False

    async def _render(self, factory, config, fig, opts):
        if self._browser is None:
            self._browser = await self._exit.enter_async_context(factory(n=1, **config))
        return await self._browser.calc_fig(fig, opts=opts)

    def image(self, fig, opts, browser_path):
        import kaleido
        import plotly

        factory = getattr(kaleido, "Kaleido", None)
        if factory is None:
            # 兼容项目允许的 Kaleido 0.2，沿用打包的图形引擎。
            return fig.to_image(**opts)
        if self._failed_start:
            raise RuntimeError("本次导出的图形渲染器未能启动。")

        script = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"
        if not script.is_file():
            raise RuntimeError("缺少本地 Plotly 脚本。")
        config = {"plotlyjs": script.as_uri(), "mathjax": False}
        if browser_path is not None:
            config["path"] = str(browser_path)
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            # 已运行异步循环的宿主不能再启动内嵌循环。沿用库的同步桥接。
            return kaleido.calc_fig_sync(fig, opts=opts, kopts=config)

        if self._loop is None:
            self._loop = asyncio.new_event_loop()
        try:
            return self._loop.run_until_complete(self._render(factory, config, fig, opts))
        except Exception as exc:
            if self._browser is None:
                self._failed_start = True
                raise
            raise FigureRenderError("当前图表未能生成，请检查图表设置和渲染组件。") from exc

    def close(self):
        if self._loop is None:
            return
        try:
            self._loop.run_until_complete(self._exit.aclose())
        except Exception as exc:
            _log.warning("图表渲染器关闭异常（%s）。", type(exc).__name__)
        finally:
            try:
                self._loop.run_until_complete(self._loop.shutdown_asyncgens())
                self._loop.run_until_complete(self._loop.shutdown_default_executor())
            finally:
                self._loop.close()


@contextmanager
def figure_batch():
    """按需启动本地渲染进程。外层导出结束（包括异常退出）时释放资源。"""
    existing = _active.get()
    if existing is not None:
        yield existing
        return
    session = _Session()
    token = _active.set(session)
    try:
        yield session
    finally:
        _active.reset(token)
        session.close()

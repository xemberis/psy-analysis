"""Measure one native desktop launch with an empty local workspace and synthetic data.

Run from the repository root with python -B -m scripts.desk_first_result.
Each invocation is a new sample. Do not compare timings across machines.
"""

import json
import os
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
import time
from urllib.parse import urlsplit


def measure(root: Path):
    from src.desk.launcher import desktop, local_app

    timings = {}
    errors = []

    def interact(window):
        def wait(expression):
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                if window.evaluate_js(expression):
                    return
                time.sleep(0.1)
            raise TimeoutError(expression)

        def click(label):
            wait(
                "(() => {const b = Array.from(document.querySelectorAll('button'))"
                ".find(b => b.offsetWidth && !b.disabled && b.innerText.trim() === "
                + json.dumps(label)
                + "); if (!b) return false; b.click(); return true})()"
            )

        try:
            window.events.loaded.wait(8)
            wait(
                "!!document.querySelector('.launch-screen') && !!window.pywebview?.api?.set_unsaved"
            )
            opened = time.monotonic()
            timings["window_s"] = round(opened - start, 3)
            click("体验示例项目")
            click("开始统计分析")
            planned = time.monotonic()
            timings["demo_s"] = round(planned - opened, 3)
            window.evaluate_js("""
                document.addEventListener('click', e => {
                  if (e.target.closest('button')?.innerText.trim() === '确认并运行')
                    window.actualClick = performance.now()
                }, true); true
            """)
            click("确认并运行")
            wait(
                "document.querySelector('.an-output')?.innerText.includes('有效 N = 80')"
                " && document.querySelector('.an-pair b')?.innerText === '-0.626'"
            )
            timings["confirm_ms"] = window.evaluate_js(
                "Math.round(performance.now() - window.actualClick)"
            )
            if not isinstance(timings["confirm_ms"], (int, float)):
                raise RuntimeError("未捕获确认按钮事件")
            shown = time.monotonic()
            timings["first_result_s"] = round(shown - planned, 3)
            timings["total_s"] = round(shown - start, 3)
            click("加入论文")
            wait(
                "document.querySelector('.an-output')?.innerText.includes('已加入论文')"
            )
            click("查看论文与交付 →")
            wait("document.querySelector('.paper-run')?.innerText.includes('-0.626')")
        except Exception as exc:
            errors.append(exc)
        finally:
            window.confirm_close = False
            window.destroy()

    start = time.monotonic()
    with local_app(root) as (url, server):
        port = urlsplit(url).port
        desktop(url, hidden=True, on_ready=interact)
    if errors:
        raise errors[0]
    if "total_s" not in timings or server.is_alive() or list(root.glob("*.lock")):
        raise RuntimeError("示例未完成，或本机服务未正常关闭")
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            raise RuntimeError("测试端口仍在监听")
    return timings


def main():
    with TemporaryDirectory(prefix="psy-first-") as tmp:
        home = Path(tmp)
        os.environ.update(
            PSY_ANALYSIS_HOME=tmp,
            PSY_ANALYSIS_ARCHIVE_DIR=str(home / "archive"),
            PSY_ANALYSIS_LOG_DIR=str(home / "logs"),
            PSY_ANALYSIS_RECENT_DIR=str(home / "recent"),
            LITERATURE_FEED_DATA_ROOT=str(home / "feed"),
            PYTHON_DOTENV_DISABLED="1",
        )
        result = measure(home / "desk")
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()

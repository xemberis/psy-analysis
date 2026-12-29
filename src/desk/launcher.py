"""One loopback listener per desktop, with a single-use session handshake."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path
import secrets
import socket
import threading
import time


@contextmanager
def local_app(root: Path):
    import uvicorn
    from .api import DIST, create_app
    from .bundle import verify_bundle

    verify_bundle(DIST)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        origin = "http://127.0.0.1:" + str(listener.getsockname()[1])
        ticket = secrets.token_urlsafe(32)
        app = create_app(root, origin=origin, ticket=ticket)
        server = uvicorn.Server(
            uvicorn.Config(
                app,
                host="127.0.0.1",
                access_log=False,
                proxy_headers=False,
                ws="none",
                log_level="warning",
                timeout_graceful_shutdown=8,
                lifespan="on",
            )
        )
        thread = threading.Thread(
            target=server.run, kwargs={"sockets": [listener]}, name="desk-http"
        )
        thread.start()
        try:
            deadline = time.monotonic() + 45
            while not server.started:
                if not thread.is_alive() or time.monotonic() >= deadline:
                    raise RuntimeError(
                        "本机服务未能启动，请检查是否已经打开工作台或目录无法写入。"
                    )
                time.sleep(0.025)
            # Overlap dependency imports with opening the window. The queue
            # releases this process early when no data or analysis is opened.
            app.state.service.queue.prepare(startup=True)
            yield origin + "/#launch=" + ticket, thread
        finally:
            server.should_exit = True
            thread.join(timeout=18)
            if thread.is_alive():
                raise RuntimeError("工作台仍在退出，请等待数据写入结束。")


def desktop(url: str, *, hidden=False, on_ready=None):
    import webview

    webview.settings["ALLOW_DOWNLOADS"] = True
    window = webview.create_window(
        "Psy Analysis · 心理学研究工作台",
        url,
        width=1360,
        height=880,
        min_size=(800, 560),
        hidden=hidden,
        localization={
            "global.quitConfirmation": "有尚未保存的编辑，关闭后可能丢失。仍然关闭？"
        },
    )

    # FormClosing is synchronous on Windows. Never wait on JavaScript from it.
    def set_unsaved(value):
        window.confirm_close = value is True

    window.expose(set_unsaved)
    webview.start(on_ready, window, private_mode=True, debug=False)


def main():
    parser = argparse.ArgumentParser(description="Psy Analysis 本地研究工作台")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--browser", action="store_true", help="用默认浏览器代替桌面窗口")
    mode.add_argument(
        "--smoke",
        action="store_true",
        help="在临时目录验证桌面首算和论文引用，完成后自动退出",
    )
    args = parser.parse_args()
    if args.smoke:
        from scripts.desk_first_result import main as measure_desktop

        measure_desktop()
        return
    from src.utils.app_paths import APP_HOME

    with local_app(APP_HOME / "desk") as (url, thread):
        if args.browser:
            import webbrowser

            if not webbrowser.open(url, new=1):
                raise RuntimeError("未能打开默认浏览器，请检查浏览器设置。")
            print("本机研究工作台运行中。保存后按 Ctrl+C 停止本机服务。")
            try:
                while thread.is_alive():
                    thread.join(timeout=0.5)
            except KeyboardInterrupt:
                pass
        else:
            desktop(url)

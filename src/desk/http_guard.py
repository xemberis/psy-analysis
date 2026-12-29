"""Same-origin, single launch capability for a loopback-only SPA."""

from __future__ import annotations

from secrets import compare_digest, token_urlsafe
from threading import Lock

from fastapi import Request
from fastapi.responses import JSONResponse


class LocalGuard:
    def __init__(self, origin, ticket):
        self.origin = origin
        self.host = origin.removeprefix("http://")
        self.ticket = ticket
        self.session = token_urlsafe(32)
        self.cookie = "psy_" + token_urlsafe(10)
        self.lock = Lock()

    async def __call__(self, request: Request, call_next):
        h = request.headers
        if h.get("host") != self.host or h.get("origin", self.origin) != self.origin:
            return JSONResponse({"detail": "仅允许当前本机工作台访问。"}, 403)
        if request.url.path.startswith("/v1/"):
            if h.get("x-psy-client") != "desktop" or h.get(
                "sec-fetch-site", "same-origin"
            ) not in ("same-origin", "none"):
                return JSONResponse({"detail": "无效的访问来源。"}, 403)
            if request.method not in {"GET", "HEAD"}:
                length = h.get("content-length", "")
                if (
                    not length.isdecimal()
                    or len(length) > 10
                    or int(length) > 205 * 1024**2
                ):
                    return JSONResponse(
                        {"detail": "请使用有明确大小且不超过 200 MB 的文件。"}, 413
                    )
            if request.url.path == "/v1/session" and request.method == "POST":
                with self.lock:
                    provided = h.get("x-psy-ticket", "")
                    if (
                        not self.ticket
                        or not provided.isascii()
                        or not compare_digest(provided, self.ticket)
                    ):
                        return JSONResponse(
                            {"detail": "启动链接已失效，请重新打开工作台。"}, 401
                        )
                    self.ticket = None
                response = JSONResponse({"ok": True})
                response.set_cookie(
                    self.cookie,
                    self.session,
                    httponly=True,
                    samesite="strict",
                    path="/v1",
                )
                response.headers["Cache-Control"] = "no-store"
                return response
            provided = request.cookies.get(self.cookie, "")
            if not provided.isascii() or not compare_digest(provided, self.session):
                return JSONResponse(
                    {"detail": "工作台会话已结束，请从启动器重新进入。"}, 401
                )
        response = await call_next(request)
        response.headers.update(
            {
                "Cache-Control": "no-store",
                "Referrer-Policy": "no-referrer",
                "X-Content-Type-Options": "nosniff",
                "X-Frame-Options": "DENY",
                "Content-Security-Policy": "default-src 'self'; connect-src 'self'; script-src 'self'; "
                "img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; object-src 'none'; "
                "frame-ancestors 'none'; form-action 'none'; base-uri 'none'",
            }
        )
        return response

"""HTTP boundary for the desktop and local browser."""

from __future__ import annotations
from contextlib import asynccontextmanager
import os
from pathlib import Path
import stat
from threading import Lock
from typing import Literal

from fastapi import APIRouter, FastAPI, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from . import collection, datasets, item_review, manuscript, power
from .experiment import routes as experiment_routes
from .http_guard import LocalGuard
from .service import DeskService, find
from .store import ConflictError
from .table_download import attachment, safe_filename
from src.utils.atomic_files import atomic_write_bytes
from src.utils.cache_manager import _is_link
from src.utils.instance_lock import project_lock

DIST = Path(__file__).resolve().parents[2] / "desktop" / "dist"
STUDY = "/projects/{pid}/studies/{sid}"
_active_roots = set()
_guard = Lock()


class Edit(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    revision: int = Field(ge=0, strict=True)


class Name(BaseModel):
    name: str = Field(min_length=1, max_length=200)


class AddStudy(Edit, Name):
    pass


class Rename(Edit):
    project_name: str = Field(min_length=1, max_length=200)
    study_id: str
    study_name: str = Field(min_length=1, max_length=200)


class Mode(Edit):
    mode: Literal["manual", "confirm", "auto"]


class Select(Edit):
    study_id: str
    dataset_id: str | None = None
    version_id: str | None = None


class Location(BaseModel):
    pid: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,96}$")
    sid: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,96}$")
    page: Literal["home", "literature", "design", "data", "analysis", "paper"]


class Task(Edit):
    dataset_id: str
    version_id: str
    plan: dict
    request_id: str = Field(min_length=1, max_length=100)


class Recipe(Edit, Name):
    dataset_id: str
    version_id: str
    plan: dict
    reapply: bool = False


def create_app(root: Path, *, origin: str, ticket: str, dist: Path = DIST) -> FastAPI:
    @asynccontextmanager
    async def lifecycle(app):
        root.mkdir(parents=True, exist_ok=True)
        canonical = root.resolve()
        with _guard:
            if canonical in _active_roots:
                raise RuntimeError("同一个研究目录已经在本机服务中打开。")
            _active_roots.add(canonical)
        try:
            # The cross-process lock also covers recovery. Give a concurrent
            # creator time to write its PID before treating an empty lock as stale.
            with project_lock(canonical, stale_seconds=2):
                app.state.service = DeskService(canonical)
                try:
                    yield
                finally:
                    app.state.service.close()
        finally:
            with _guard:
                _active_roots.discard(canonical)

    app = FastAPI(lifespan=lifecycle, docs_url=None, redoc_url=None, openapi_url=None)
    app.middleware("http")(LocalGuard(origin, ticket))
    router = APIRouter()
    cursor = root / "location.json"
    location_lock = Lock()

    @app.exception_handler(ValueError)
    async def invalid(request: Request, exc):
        return JSONResponse(
            {"detail": str(exc)[:400]}, 409 if isinstance(exc, ConflictError) else 422
        )

    @app.exception_handler(KeyError)
    async def not_found(request: Request, exc):
        return JSONResponse(
            {"detail": "未找到相应记录，请核对项目、研究及数据版本。"}, 404
        )

    @app.exception_handler(RequestValidationError)
    async def wrong_input(request: Request, exc):
        return JSONResponse({"detail": "参数不完整或格式错误，请核对输入。"}, 422)

    @app.exception_handler(OSError)
    async def io_error(request: Request, exc):
        return JSONResponse(
            {"detail": "无法读写本机文件，请检查可用空间和目录权限。"}, 503
        )

    @app.get("/health")
    def health():
        return {"ready": True}

    @router.get("/projects")
    def projects():
        result = {"projects": app.state.service.store.list_projects()}
        try:
            if not _is_link(cursor.parent) and not _is_link(cursor):
                with open(cursor, "rb") as f:
                    if stat.S_ISREG(os.fstat(f.fileno()).st_mode):
                        raw = f.read(4097)
                        if len(raw) <= 4096:
                            result["location"] = Location.model_validate_json(
                                raw
                            ).model_dump()
        except (OSError, ValueError):
            pass
        return result

    @router.post("/location")
    def location(body: Location):
        with location_lock:
            if _is_link(cursor.parent) or _is_link(cursor):
                raise OSError("位置记录文件不可为符号链接或目录联接。")
            atomic_write_bytes(cursor, body.model_dump_json().encode("utf-8"))
        return {"ok": True}

    @router.post("/projects")
    def create(body: Name):
        return app.state.service.store.create_project(body.name)

    @router.post("/demo")
    def demo():
        app.state.service.queue.prepare()
        from .demo import example

        return example(app.state.service)

    @router.get("/projects/{pid}")
    def project(pid: str, known_revision: int | None = None, wait: bool = False):
        if known_revision is not None and not 0 <= known_revision < 2**53:
            raise ValueError("项目版本号无效。")
        if wait and known_revision is not None:
            return app.state.service.store.wait_for_change(pid, known_revision)
        return app.state.service.store.get_changed(pid, known_revision)

    @router.post("/projects/{pid}/mode")
    def mode(pid: str, body: Mode):
        return app.state.service.mutate(
            pid, body.revision, lambda p: p.update(mode=body.mode)
        )

    @router.post("/projects/{pid}/rename")
    def rename(pid: str, body: Rename):
        def apply(p):
            p["name"] = body.project_name.strip()
            find(p["studies"], body.study_id)["name"] = body.study_name.strip()

        return app.state.service.mutate(pid, body.revision, apply)

    @router.post("/projects/{pid}/studies")
    def add_study(pid: str, body: AddStudy):
        return app.state.service.add_study(pid, body.revision, body.name)

    @router.post("/projects/{pid}/select")
    def select(pid: str, body: Select):
        return app.state.service.select(
            pid, body.revision, body.study_id, body.dataset_id, body.version_id
        )

    @router.get("/projects/{pid}/backup")
    def backup(pid: str):
        return Response(
            app.state.service.store.backup(pid),
            media_type="application/zip",
            headers={
                "Content-Disposition": 'attachment; filename="research-backup.zip"',
                "X-Content-Type-Options": "nosniff",
            },
        )

    @router.post("/projects/{pid}/legacy-original")
    def legacy_original(pid: str, body: Edit):
        data = app.state.service.store.legacy_original(pid, body.revision)
        compressed = data.startswith(b"PK")
        suffix = "zip" if compressed else "json"
        return Response(
            data,
            media_type="application/zip" if compressed else "application/json",
            headers={
                "Content-Disposition": f'attachment; filename="legacy-original.{suffix}"',
                "X-Content-Type-Options": "nosniff",
            },
        )

    @router.post("/restore")
    def restore(file: UploadFile):
        return app.state.service.store.restore(file.file.read(200 * 1024**2 + 1))

    @router.get(STUDY + "/backup")
    def backup_study(pid: str, sid: str):
        return Response(
            app.state.service.store.backup(pid, sid),
            media_type="application/zip",
            headers={
                "Content-Disposition": 'attachment; filename="study-backup.zip"',
                "X-Content-Type-Options": "nosniff",
            },
        )

    @router.post("/legacy")
    def legacy(file: UploadFile, name: str = Form("")):
        safe_name = safe_filename(file.filename or "旧版项目", "旧版项目")
        label = name.strip() or Path(safe_name).stem + " · 副本"
        return app.state.service.store.import_legacy(
            file.file.read(200 * 1024**2 + 1), label
        )

    @router.get("/compute/status")
    def compute_status():
        return app.state.service.queue.status()

    @router.post("/compute/prepare")
    def prepare():
        app.state.service.queue.prepare()
        return compute_status()

    @router.get("/methods")
    def methods():
        app.state.service.queue.prepare()
        from . import engine

        return engine.catalog()

    @router.get("/methods/compatibility")
    def compatibility():
        from . import engine

        return engine.compatibility()

    @router.post(STUDY + "/runs")
    def run(pid: str, sid: str, body: Task):
        return app.state.service.run(
            pid,
            body.revision,
            sid,
            body.dataset_id,
            body.version_id,
            body.plan,
            body.request_id,
        )

    @router.post(STUDY + "/runs/{rid}/cancel")
    def cancel(pid: str, sid: str, rid: str):
        return app.state.service.cancel(pid, sid, rid)

    @router.get(STUDY + "/runs/{rid}/syntax/{language}")
    def syntax(pid: str, sid: str, rid: str, language: Literal["python", "r"]):
        study = find(app.state.service.get(pid)["studies"], sid)
        run = find(study["runs"], rid)
        if run.get("legacy_summary") or run["status"] != "success":
            raise ValueError("请先完成分析。")
        from . import engine

        return {"code": engine.generate_run_code(run, language)}

    @router.post(STUDY + "/runs/{rid}/r-input")
    def r_input(pid: str, sid: str, rid: str):
        from .service import selection
        from .r_reference import export_csv

        svc = app.state.service
        project = svc.get(pid)
        run = find(find(project["studies"], sid)["runs"], rid)
        if run.get("legacy_summary") or run["status"] != "success":
            raise ValueError("请先完成分析。")
        from . import engine

        engine.generate_run_code(run, "r")
        _, _, ver = selection(project, sid, run["dataset_id"], run["version_id"])
        payload = export_csv(svc.store.frame(pid, ver["asset"]), run["plan"])
        return attachment(payload, "data.csv", "text/csv")

    @router.post(STUDY + "/recipes")
    def recipe(pid: str, sid: str, body: Recipe):
        return app.state.service.recipe(
            pid,
            body.revision,
            sid,
            body.dataset_id,
            body.version_id,
            body.name,
            body.plan,
            reapply=body.reapply,
        )

    @router.post(STUDY + "/recipes/{rid}/remove")
    def remove_recipe(pid: str, sid: str, rid: str, body: Edit):
        def remove(p):
            rules = find(p["studies"], sid).get("recipes", [])
            rules.remove(find(rules, rid))

        return app.state.service.mutate(pid, body.revision, remove)

    for routes in (
        router,
        datasets.router,
        collection.router,
        experiment_routes.router,
        manuscript.router,
        power.router,
        item_review.router,
    ):
        app.include_router(routes, prefix="/v1")
    if (dist / "index.html").is_file():
        app.mount("/", StaticFiles(directory=dist, html=True), name="desktop")
    return app

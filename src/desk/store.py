"""Versioned local projects and immutable table assets, independent of the UI."""

from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sqlite3
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
import uuid
import zipfile
import zlib
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from tempfile import TemporaryFile

from typing import BinaryIO, TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd


MAX_ARCHIVE = 200 * 1024 * 1024
MAX_DOCUMENT = 24 * 1024 * 1024
FORMAT = "psy-analysis.desk.v1"
_ID = re.compile(r"[a-zA-Z0-9_-]{1,96}\Z")


class ConflictError(ValueError):
    """The caller edited an older project revision."""


@dataclass
class _ReceiptAssets:
    pid: str
    streams: ExitStack
    frames: dict[str, tuple[BinaryIO, tuple[int, str, int, str]]] = field(default_factory=dict)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def uid():
    return uuid.uuid4().hex


def new_study(name: str) -> dict:
    return {
        "id": uid(),
        "name": _name(name),
        "datasets": [],
        "active_dataset_id": None,
        "runs": [],
    }


def _name(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 250:
        raise ValueError("名称应为 1 到 250 个字符。")
    return value.strip()


def _read_bounded(z: zipfile.ZipFile, name: str, limit: int) -> bytes:
    with z.open(name) as stream:
        blob = stream.read(limit + 1)
    if len(blob) > limit:
        raise ValueError("备份解压后超过大小限制。")
    return blob


def _identifier(value):
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError("项目或资源编号无效。")
    return value


def _pairs(pairs):
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("备份存在重复字段。")
    return out


def _decode(blob):
    if len(blob) > MAX_DOCUMENT:
        raise ValueError("项目记录超过大小限制。")
    try:
        return json.loads(
            blob,
            object_pairs_hook=_pairs,
            parse_constant=lambda _: (_ for _ in ()).throw(ValueError("非有限数值")),
        )
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("项目内容损坏。") from exc


def _encode(project):
    try:
        blob = json.dumps(
            project, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode("utf-8")
    except (ValueError, TypeError, RecursionError) as exc:
        raise ValueError("项目包含无法保存的字段。") from exc
    if len(blob) > MAX_DOCUMENT:
        raise ValueError("项目记录超过大小限制。")
    return blob


def _text(value, label, maximum=200000):
    if not isinstance(value, str) or len(value) > maximum:
        raise ValueError(label + "格式无效。")


def _strings(value, label):
    if not isinstance(value, list) or any(not isinstance(v, str) for v in value):
        raise ValueError(label + "应为文本列表。")


def _plan(plan):
    if not isinstance(plan, dict):
        raise ValueError("分析设置格式无效。")
    _text(plan.get("method"), "分析方法", 100)
    _strings(plan.get("variables", []), "分析变量")
    _strings(plan.get("groups", []), "分组变量")
    if not isinstance(plan.get("options", {}), dict):
        raise ValueError("分析选项格式无效。")


def _result(result):
    if not isinstance(result, dict):
        raise ValueError("分析结果格式无效。")
    for key in ("title", "summary"):
        if key in result:
            _text(result[key], "结果文字")
    if "n" in result and (
        type(result["n"]) not in (int, float)
        or not math.isfinite(result["n"])
        or result["n"] < 0
    ):
        raise ValueError("分析样本量无效。")
    _strings(result.get("warnings", []), "结果提示")
    tables = result.get("tables", [])
    if not isinstance(tables, list):
        raise ValueError("结果表列表无效。")
    for table in tables:
        if not isinstance(table, dict):
            raise ValueError("结果表格式无效。")
        _text(table.get("title", ""), "结果表标题", 1000)
        cols, rows = table.get("columns"), table.get("rows")
        _strings(cols, "结果表列名")
        if not isinstance(rows, list) or any(
            not isinstance(r, list) or len(r) != len(cols) for r in rows
        ):
            raise ValueError("结果表行列不一致。")
        for row in rows:
            for cell in row:
                if cell is not None and (
                    type(cell) not in (str, bool, int, float)
                    or type(cell) is float
                    and not math.isfinite(cell)
                ):
                    raise ValueError("结果表单元格格式无效。")


def _paper_literature(p):
    paper = p["paper"]
    _text(paper.get("title", ""), "论文标题", 500)
    sections = paper.get("sections", {})
    if not isinstance(sections, dict) or len(sections) > 100:
        raise ValueError("论文段落格式无效。")
    for key, value in sections.items():
        _text(key, "段落编号", 200)
        _text(value, "论文段落")
    _strings(paper.get("refs", []), "论文结果引用")
    if len(paper.get("refs", [])) != len(set(paper.get("refs", []))):
        raise ValueError("论文含重复结果引用。")
    if paper.get("reference_style", "apa7") not in ("apa7", "gbt7714"):
        raise ValueError("参考文献样式无效。")
    ids, keys = set(), set()
    for entry in p["literature"]:
        if not isinstance(entry, dict):
            raise ValueError("文献条目格式无效。")
        identifier = _identifier(entry.get("id"))
        if identifier in ids:
            raise ValueError("文献编号重复。")
        ids.add(identifier)
        _text(entry.get("title"), "文献标题", 50000)
        if not entry["title"].strip():
            raise ValueError("文献标题为空。")
        _strings(entry.get("authors", []), "文献作者")
        for field in (
            "year",
            "journal",
            "volume",
            "issue",
            "pages",
            "doi",
            "url",
            "abstract",
            "evidence",
            "locator",
            "note",
            "key",
        ):
            _text(entry.get(field, ""), "文献字段", 50000)
        key = entry.get("key", "")
        if key and key in keys:
            raise ValueError("文献引用键重复。")
        if key:
            keys.add(key)
        if entry.get("source_level", "metadata") not in (
            "metadata",
            "abstract",
            "fulltext",
        ):
            raise ValueError("文献来源层级无效。")
        if "verified" in entry and type(entry["verified"]) is not bool:
            raise ValueError("文献核对状态无效。")


def _validate(p):
    if not isinstance(p, dict):
        raise ValueError("项目格式无效。")
    _identifier(p.get("id"))
    _name(p.get("name"))
    if type(p.get("revision")) is not int or p["revision"] < 0:
        raise ValueError("项目版本无效。")
    if p.get("mode") not in ("manual", "confirm", "auto"):
        raise ValueError("执行模式无效。")
    studies = p.get("studies")
    if not isinstance(studies, list) or not studies:
        raise ValueError("项目至少需要一项研究。")
    ids = set()

    def unique(identifier):
        _identifier(identifier)
        if identifier in ids:
            raise ValueError("项目内存在重复资源编号。")
        ids.add(identifier)

    for study in studies:
        if not isinstance(study, dict):
            raise ValueError("研究格式无效。")
        unique(study.get("id"))
        _name(study.get("name"))
        if not isinstance(study.get("datasets"), list) or not isinstance(
            study.get("runs"), list
        ):
            raise ValueError("研究的数据与分析列表无效。")
        dataset_ids, version_ids, dataset_versions = set(), set(), {}
        for ds in study["datasets"]:
            if not isinstance(ds, dict):
                raise ValueError("数据集格式无效。")
            unique(ds.get("id"))
            dataset_ids.add(ds["id"])
            _name(ds.get("name"))
            if not isinstance(ds.get("versions"), list) or not ds["versions"]:
                raise ValueError("数据集缺少版本。")
            local_versions = set()
            for ver in ds["versions"]:
                if not isinstance(ver, dict):
                    raise ValueError("数据版本格式无效。")
                unique(ver.get("id"))
                version_ids.add(ver["id"])
                local_versions.add(ver["id"])
                _identifier(ver.get("asset"))
                if type(ver.get("rows")) is not int or ver["rows"] < 0:
                    raise ValueError("数据行数无效。")
                cols = ver.get("columns")
                if (
                    not isinstance(cols, list)
                    or not all(isinstance(c, str) for c in cols)
                    or len(cols) != len(set(cols))
                ):
                    raise ValueError("变量名无效或重复。")
                for key in ("rules", "summary", "meta"):
                    if key in ver and not isinstance(ver[key], dict):
                        raise ValueError("数据版本的处理规则或摘要无效。")
                    value = ver.get(key, {})
                    if "dictionary" in value and (
                        not isinstance(value["dictionary"], dict)
                        or any(
                            not isinstance(item, dict)
                            for item in value["dictionary"].values()
                        )
                    ):
                        raise ValueError("数据版本的变量字典无效。")
            _identifier(ds.get("active_version_id"))
            if ds.get("active_version_id") not in local_versions:
                raise ValueError("当前数据版本不存在。")
            dataset_versions[ds["id"]] = local_versions
        if study.get("active_dataset_id") is not None:
            _identifier(study["active_dataset_id"])
            if study["active_dataset_id"] not in dataset_ids:
                raise ValueError("当前数据集不存在。")
        for run in study["runs"]:
            if not isinstance(run, dict):
                raise ValueError("分析记录格式无效。")
            unique(run.get("id"))
            for key in ("study_id", "dataset_id", "version_id"):
                _identifier(run.get(key))
            if (
                run.get("study_id") != study["id"]
                or run.get("dataset_id") not in dataset_ids
                or run.get("version_id")
                not in dataset_versions.get(run.get("dataset_id"), set())
            ):
                raise ValueError("分析记录引用了其他研究或不存在的数据。")
            if run.get("status") not in (
                "queued",
                "running",
                "success",
                "failed",
                "cancelled",
                "interrupted",
            ):
                raise ValueError("分析执行状态无效。")
            if "plan" in run:
                _plan(run["plan"])
            if run.get("result") is not None:
                _result(run["result"])
            if "stale" in run and type(run["stale"]) is not bool:
                raise ValueError("分析过期标记无效。")
        protocol_ids = set()
        protocols = study.get("protocols", [])
        if not isinstance(protocols, list):
            raise ValueError("方案版本列表无效。")
        for protocol in protocols:
            if not isinstance(protocol, dict):
                raise ValueError("研究方案格式无效。")
            unique(protocol.get("id"))
            protocol_ids.add(protocol["id"])
            for key in (
                "question",
                "title",
                "hypotheses",
                "sample_rationale",
                "preregistration",
                "exclusion_criteria",
            ):
                _text(protocol.get(key, ""), "研究方案", 12000)
            for key in ("variables", "literature"):
                rows = protocol.get(key, [])
                if not isinstance(rows, list) or any(
                    not isinstance(row, dict) for row in rows
                ):
                    raise ValueError("方案变量或文献无效。")
            _strings(protocol.get("literature_refs", []), "方案文献")
        if (
            study.get("active_protocol_id") is not None
            and study["active_protocol_id"] not in protocol_ids
        ):
            raise ValueError("当前方案版本不存在。")
        for key in ("designs", "recipes", "power_plans", "item_reviews"):
            values = study.get(key, [])
            if not isinstance(values, list) or any(
                not isinstance(value, dict) for value in values
            ):
                raise ValueError("研究设计或自动规则列表无效。")
            for value in values:
                unique(value.get("id"))
                if key == "power_plans" and (
                    not isinstance(value.get("settings"), dict)
                    or not isinstance(value.get("result"), dict)
                ):
                    raise ValueError("功效分析记录无效。")
                if key == "item_reviews":
                    surveys = {
                        d["id"]
                        for d in study.get("designs", [])
                        if d.get("kind") == "survey"
                    }
                    rows = value.get("rows")
                    if (
                        value.get("design_id") not in surveys
                        or not isinstance(rows, list)
                        or not rows
                    ):
                        raise ValueError("评阅记录未关联本研究的问卷。")
                    for field in (
                        "construct",
                        "definition",
                        "role_name",
                        "created_at",
                        "source",
                        "fingerprint",
                    ):
                        _text(value.get(field), "评阅条件", 4000)
                    for i, row in enumerate(rows, 1):
                        if (
                            not isinstance(row, dict)
                            or row.get("item_idx") != i
                            or (
                                "relevance" in row
                                and (
                                    type(row["relevance"]) is not int
                                    or not 1 <= row["relevance"] <= 4
                                )
                            )
                        ):
                            raise ValueError("题号或评分无效。")
                        for field in ("text", "dimension", "suggestion"):
                            _text(row.get(field, ""), "评阅题项")
                        _strings(row.get("flags"), "题项提示")
                if (
                    key == "designs"
                    and value.get("protocol_id") is not None
                    and value["protocol_id"] not in protocol_ids
                ):
                    raise ValueError("采集设计关联的方案不属于该研究。")
                if key == "recipes":
                    steps = value.get("steps", [])
                    if (
                        not isinstance(steps, list)
                        or len(steps) > 24
                        or any(not isinstance(r, dict) for r in steps)
                    ):
                        raise ValueError("自动规则的清洗步骤无效。")
                    _identifier(value.get("dataset_id"))
                    if (
                        value["dataset_id"] not in dataset_ids
                        or type(value.get("enabled")) is not bool
                    ):
                        raise ValueError("自动规则的数据归属或启用状态无效。")
                    _plan(value.get("plan"))
                    if not isinstance(value.get("rules", {}), dict) or not isinstance(
                        value.get("schema", []), list
                    ):
                        raise ValueError("自动规则的字段配置无效。")
                    if any(
                        not isinstance(field, list)
                        or len(field) != 2
                        or any(not isinstance(v, str) for v in field)
                        for field in value.get("schema", [])
                    ):
                        raise ValueError("自动规则的字段类型无效。")
    _identifier(p.get("active_study_id"))
    if p.get("active_study_id") not in {s["id"] for s in studies}:
        raise ValueError("当前研究不存在。")
    if not isinstance(p.get("paper"), dict) or not isinstance(
        p.get("literature"), list
    ):
        raise ValueError("论文或文献字段无效。")
    _paper_literature(p)


def _assets(project):
    return {
        v["asset"]
        for s in project["studies"]
        for d in s["datasets"]
        for v in d["versions"]
    }


def _legacy_original_sha(project):
    migration = project.get("migration")
    return migration.get("source_sha256") if isinstance(migration, dict) else None


def _verify_legacy_original(data, expected):
    if data is None:
        raise ValueError("备份缺少迁移记录所声明的旧项目原件。")
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("旧项目原件与导入记录不符。")


class Store:
    def __init__(self, root: Path):
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._committed = threading.Condition(self._lock)
        self._readers = threading.BoundedSemaphore(6)
        self._receipt_batch = ContextVar("receipt_batch", default=None)

    @contextmanager
    def receipt_assets(self, pid):
        """Hold unpublished Parquet streams for one offline receipt mutation."""
        with ExitStack() as streams:
            token = self._receipt_batch.set(_ReceiptAssets(pid, streams))
            try:
                yield
            finally:
                self._receipt_batch.reset(token)

    def _dir(self, pid):
        path = self.root / _identifier(pid)
        if path.is_symlink() or (path.exists() and path.resolve().parent != self.root):
            raise ValueError("项目目录无效。")
        return path

    def _db(self, pid):
        folder = self._dir(pid)
        path = folder / "project.sqlite"
        if not path.is_file():
            raise KeyError(pid)
        if path.is_symlink():
            raise ValueError("项目数据库路径无效。")
        con = sqlite3.connect(path, timeout=10)
        con.execute("PRAGMA busy_timeout=10000")
        con.execute("PRAGMA foreign_keys=ON")
        return con

    def _create(self, project, files=None):
        _validate(project)
        folder = self._dir(project["id"])
        staging = self.root / (".staging-" + uid())
        staging.mkdir()
        try:
            (staging / "assets").mkdir()
            for name, data in (files or {}).items():
                target = staging / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
            con = sqlite3.connect(staging / "project.sqlite")
            try:
                con.execute(
                    "CREATE TABLE project (singleton INTEGER PRIMARY KEY CHECK(singleton=1), revision INTEGER NOT NULL, document BLOB NOT NULL)"
                )
                con.execute(
                    "CREATE TABLE assets (id TEXT PRIMARY KEY, size INTEGER NOT NULL, sha256 TEXT NOT NULL, rows INTEGER NOT NULL, columns_json TEXT NOT NULL)"
                )
                for file, data in (files or {}).items():
                    if file.startswith("assets/"):
                        import pandas as pd

                        frame = pd.read_parquet(io.BytesIO(data), engine="pyarrow")
                        con.execute(
                            "INSERT INTO assets VALUES (?, ?, ?, ?, ?)",
                            (
                                Path(file).stem,
                                len(data),
                                hashlib.sha256(data).hexdigest(),
                                len(frame),
                                json.dumps(list(frame.columns)),
                            ),
                        )
                con.execute(
                    "INSERT INTO project VALUES (1, ?, ?)",
                    (project["revision"], _encode(project)),
                )
                con.commit()
            finally:
                con.close()
            os.rename(staging, folder)
            return copy.deepcopy(project)
        finally:
            if staging.exists():
                shutil.rmtree(staging)

    def create_project(self, name: str) -> dict:
        study = new_study("研究一")
        return self._create(
            {
                "id": uid(),
                "name": _name(name),
                "revision": 0,
                "created_at": stamp(),
                "updated_at": stamp(),
                "mode": "confirm",
                "active_study_id": study["id"],
                "studies": [study],
                "paper": {"title": name, "sections": {}, "refs": []},
                "literature": [],
            }
        )

    def list_projects(self) -> list[dict]:
        projects = []
        for folder in self.root.iterdir():
            if (
                folder.is_dir()
                and _ID.fullmatch(folder.name)
                and (folder / "project.sqlite").is_file()
            ):
                try:
                    p = self.get(folder.name)
                    projects.append(
                        {k: p[k] for k in ("id", "name", "updated_at", "revision")}
                    )
                except (ValueError, KeyError, sqlite3.DatabaseError):
                    continue
        return sorted(projects, key=lambda x: x["updated_at"], reverse=True)

    def get(self, pid) -> dict:
        return self.get_changed(pid, None)

    def wait_for_change(self, pid, revision):
        # Check and subscribe under the same lock as the commit notification.
        # Leave thread-pool capacity for writes and cancellation even with
        # multiple windows waiting for an analysis.
        if not self._readers.acquire(blocking=False):
            return self.get_changed(pid, revision)
        try:
            with self._committed:
                result = self.get_changed(pid, revision)
                if result is not None:
                    return result
                self._committed.wait(timeout=2.5)
                return self.get_changed(pid, revision)
        finally:
            self._readers.release()

    def get_changed(self, pid, known_revision: int | None) -> dict | None:
        """Read the document only when the caller does not have this revision."""
        with self._lock:
            con = self._db(pid)
            try:
                row = con.execute(
                    "SELECT revision, CASE WHEN revision IS NOT ? THEN document END "
                    "FROM project WHERE singleton=1",
                    (known_revision,),
                ).fetchone()
            finally:
                con.close()
        if row is None:
            raise ValueError("项目记录不完整。")
        if known_revision is not None and row[0] == known_revision:
            return None
        p = _decode(row[1])
        _validate(p)
        if p["id"] != pid:
            raise ValueError("项目归属不一致。")
        return p

    def _asset_path(self, pid, asset):
        folder = self._dir(pid) / "assets"
        if folder.is_symlink():
            raise ValueError("数据目录无效。")
        path = folder / (_identifier(asset) + ".parquet")
        if path.is_symlink():
            raise ValueError("数据资源无效。")
        return path

    def save(self, project: dict) -> dict:
        p = copy.deepcopy(project)
        _validate(p)
        assets = _assets(p)
        batch = self._receipt_batch.get()
        staged = {}
        if batch and batch.pid == p["id"]:
            staged = {aid: item for aid, item in batch.frames.items() if aid in assets}
        for asset in assets - staged.keys():
            if not self._asset_path(p["id"], asset).is_file():
                raise ValueError("数据版本引用的文件缺失。")
        previous = p["revision"]
        p["revision"] += 1
        p["updated_at"] = stamp()
        payload = _encode(p)
        with self._lock:
            con = self._db(p["id"])
            try:
                if staged:
                    self._save_receipt(con, p, payload, previous, staged)
                else:
                    with con:
                        self._write_project(con, p, payload, previous)
                self._committed.notify_all()
            finally:
                con.close()
        return p

    @staticmethod
    def _write_project(con, project, payload, previous):
        asset_index = {
            aid: (rows, cols_json)
            for aid, rows, cols_json in con.execute("SELECT id, rows, columns_json FROM assets")
        }
        for study in project["studies"]:
            for dataset in study["datasets"]:
                for version in dataset["versions"]:
                    info = asset_index.get(version["asset"])
                    if (info is None or info[0] != version["rows"]
                            or json.loads(info[1]) != version["columns"]):
                        raise ValueError("数据版本与资源记录不一致。")
        cursor = con.execute(
            "UPDATE project SET revision=?, document=? WHERE singleton=1 AND revision=?",
            (project["revision"], payload, previous),
        )
        if cursor.rowcount != 1:
            raise ConflictError("项目已更新，请刷新后重新应用修改。")

    def _save_receipt(self, con, project, payload, previous, staged):
        pid = project["id"]
        published = {}
        commit_started = False
        try:
            con.execute("BEGIN IMMEDIATE")
            con.executemany("INSERT INTO assets VALUES (?, ?, ?, ?, ?)", (
                (aid, *metadata) for aid, (_, metadata) in staged.items()
            ))
            self._write_project(con, project, payload, previous)
            for asset, (stream, metadata) in staged.items():
                self._publish_receipt_file(pid, asset, stream, metadata, published)
            for asset, identity in published.items():
                if not self._owns_receipt_file(self._asset_path(pid, asset), identity):
                    raise ValueError("回收数据文件已变更，请核对项目目录后重试。")
            commit_started = True
            con.commit()
        except BaseException:
            try:
                # Keep the SQLite write lock until ownership-checked cleanup ends.
                # Once COMMIT starts, an exception cannot prove the write was rolled back.
                if not commit_started and con.in_transaction:
                    self._discard_receipt_files(pid, published)
            finally:
                con.rollback()
            raise

    def _publish_receipt_file(self, pid, asset, stream, metadata, published):
        stream.seek(0)
        blob = stream.read()
        if len(blob) != metadata[0] or hashlib.sha256(blob).hexdigest() != metadata[1]:
            raise ValueError("待保存的回收数据已变更，请重新导入。")
        path = self._asset_path(pid, asset)
        directory = path.parent.lstat()
        try:
            with path.open("xb", buffering=0) as target:
                try:
                    if target.write(blob) != len(blob):
                        raise OSError("回收数据未完整写入。")
                    os.fsync(target.fileno())
                finally:
                    identity = os.fstat(target.fileno())
                    digest = metadata[1] if identity.st_size == len(blob) else hashlib.sha256(
                        blob[:identity.st_size]
                    ).hexdigest()
                    published[asset] = (directory, identity, digest)
        except OSError as exc:
            raise ValueError(
                "数据类型无法无损保存，请先明确变量类型；原始数据未改变。"
            ) from exc

    @staticmethod
    def _owns_receipt_file(path, identities):
        directory, identity, digest = identities
        if not directory.st_ino or not os.path.samestat(directory, path.parent.lstat()):
            return False
        if not identity.st_ino or not os.path.samestat(identity, path.lstat()):
            return False
        with path.open("rb") as file:
            current = os.fstat(file.fileno())
            if not os.path.samestat(identity, current) or identity.st_size != current.st_size:
                return False
            checksum = hashlib.sha256()
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                checksum.update(chunk)
            return (checksum.hexdigest() == digest and os.path.samestat(identity, path.lstat())
                    and os.path.samestat(directory, path.parent.lstat()))

    def _discard_receipt_files(self, pid, published):
        for asset, identities in published.items():
            try:
                path = self._asset_path(pid, asset)
                if self._owns_receipt_file(path, identities):
                    path.unlink()
            except (OSError, ValueError):
                # A changed or inaccessible path is not safe to remove.
                continue

    def put_frame(self, pid, df: pd.DataFrame) -> str:
        import pandas as pd

        self.get(pid)
        if (
            not isinstance(df, pd.DataFrame)
            or not df.columns.is_unique
            or not all(isinstance(c, str) for c in df.columns)
        ):
            raise ValueError("数据需要唯一的文本变量名。")
        asset = uid()
        batch = self._receipt_batch.get()
        if batch and batch.pid == pid:
            try:
                stream = batch.streams.enter_context(TemporaryFile())
                df.to_parquet(stream, engine="pyarrow", index=True)
                stream.seek(0)
                restored = pd.read_parquet(stream, engine="pyarrow")
                pd.testing.assert_frame_equal(df, restored, check_exact=True)
                stream.seek(0)
                blob = stream.read()
                metadata = (
                    len(blob), hashlib.sha256(blob).hexdigest(), len(df), json.dumps(list(df.columns))
                )
                batch.frames[asset] = (stream, metadata)
            except (TypeError, ValueError, AssertionError, OSError) as exc:
                raise ValueError(
                    "数据类型无法无损保存，请先明确变量类型；原始数据未改变。"
                ) from exc
            return asset
        path = self._asset_path(pid, asset)
        temp = path.with_suffix(".tmp")
        try:
            df.to_parquet(temp, engine="pyarrow", index=True)
            restored = pd.read_parquet(temp, engine="pyarrow")
            pd.testing.assert_frame_equal(df, restored, check_exact=True)
            os.replace(temp, path)
            blob = path.read_bytes()
            con = self._db(pid)
            try:
                with con:
                    con.execute(
                        "INSERT INTO assets VALUES (?, ?, ?, ?, ?)",
                        (
                            asset,
                            len(blob),
                            hashlib.sha256(blob).hexdigest(),
                            len(df),
                            json.dumps(list(df.columns)),
                        ),
                    )
            finally:
                con.close()
        except (TypeError, ValueError, AssertionError, OSError) as exc:
            raise ValueError(
                "数据类型无法无损保存，请先明确变量类型；原始数据未改变。"
            ) from exc
        finally:
            temp.unlink(missing_ok=True)
        return asset

    def frame(self, pid, asset) -> pd.DataFrame:
        import pandas as pd

        self.get(pid)
        batch = self._receipt_batch.get()
        if batch and batch.pid == pid and asset in batch.frames:
            stream, _ = batch.frames[asset]
            try:
                stream.seek(0)
                return pd.read_parquet(stream, engine="pyarrow")
            except (OSError, ValueError, TypeError) as exc:
                raise ValueError("数据文件无法读取。") from exc
        path = self._asset_path(pid, asset)
        if not path.is_file():
            raise ValueError("数据文件缺失。")
        data = self._asset_bytes(pid, asset)
        try:
            return pd.read_parquet(io.BytesIO(data), engine="pyarrow")
        except (OSError, ValueError, TypeError) as exc:
            raise ValueError("数据文件无法读取。") from exc

    def _asset_bytes(self, pid, asset):
        path = self._asset_path(pid, asset)
        con = self._db(pid)
        try:
            row = con.execute(
                "SELECT size, sha256 FROM assets WHERE id=?", (asset,)
            ).fetchone()
        finally:
            con.close()
        if row is None:
            raise ValueError("数据版本没有校验记录。")
        if path.is_symlink() or not path.is_file():
            raise ValueError("数据文件缺失。")
        try:
            if row[0] > MAX_ARCHIVE or path.stat().st_size != row[0]:
                raise ValueError("数据版本校验失败。")
            data = path.read_bytes()
        except OSError as exc:
            raise ValueError("数据文件缺失。") from exc
        if len(data) != row[0] or hashlib.sha256(data).hexdigest() != row[1]:
            raise ValueError("数据版本校验失败。")
        return data

    def export_frame(self, pid, asset):
        with self._lock:
            return self._asset_bytes(pid, asset)

    def legacy_original(self, pid, revision):
        """Return the exact imported bytes after validating their project binding."""
        if type(revision) is not int or revision < 0:
            raise ValueError("项目版本无效。")
        with self._lock:
            project = self.get(pid)
            if project["revision"] != revision:
                raise ConflictError("项目已有更新，请刷新后重新核对。")
            migration = project.get("migration")
            path = self._dir(pid) / "legacy-original.bin"
            if (
                not isinstance(migration, dict)
                or path.is_symlink()
                or not path.is_file()
                or path.stat().st_size > MAX_ARCHIVE
            ):
                raise ValueError("找不到完整的旧项目原件，请使用原始文件核对。")
            data = path.read_bytes()
            _verify_legacy_original(data, _legacy_original_sha(project))
            return data

    def backup(self, pid, study_id=None) -> bytes:
        with self._lock:
            p = self.get(pid)
            if study_id is not None:
                study = next((s for s in p["studies"] if s["id"] == study_id), None)
                if not study:
                    raise KeyError(study_id)
                records = {
                    k: v
                    for k, v in p.get("collection_versions", {}).items()
                    if v.get("study_id") == study_id
                }
                # The raw wizard snapshot may carry project-wide manuscript and library data.
                study.pop("legacy_workspace", None)
                p = dict(
                    id=pid,
                    name=study["name"],
                    revision=p["revision"],
                    mode="confirm",
                    created_at=p["created_at"],
                    updated_at=p["updated_at"],
                    active_study_id=study_id,
                    studies=[study],
                    collection_source_ids=p.get("collection_source_ids", []),
                    collection_versions=records,
                    collection_receipts=list(records),
                    paper=dict(title=study["name"], sections={}, refs=[]),
                    literature=[],
                )
            files = {"project.json": _encode(p)}
            for asset in _assets(p):
                files["assets/" + asset + ".parquet"] = self._asset_bytes(pid, asset)
            legacy = self._dir(pid) / "legacy-original.bin"
            if study_id is None:
                if _legacy_original_sha(p) is not None:
                    files[legacy.name] = self.legacy_original(pid, p["revision"])
                elif legacy.is_file() and not legacy.is_symlink():
                    if legacy.stat().st_size > MAX_ARCHIVE:
                        raise ValueError("备份超过 200 MiB，请分开导出研究数据。")
                    files[legacy.name] = legacy.read_bytes()
        if sum(map(len, files.values())) > MAX_ARCHIVE:
            raise ValueError("备份超过 200 MiB，请分开导出研究数据。")
        manifest = {
            "format": FORMAT,
            "files": {
                n: {"bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()}
                for n, b in files.items()
            },
        }
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
            for name, blob in files.items():
                z.writestr(name, blob)
            z.writestr("manifest.json", _encode(manifest))
        if (
            buffer.tell() > MAX_ARCHIVE
            or sum(map(len, files.values())) + len(_encode(manifest)) > MAX_ARCHIVE
        ):
            raise ValueError("备份含清单后超过 200 MiB，请分研究备份。")
        return buffer.getvalue()

    def restore(self, payload: bytes) -> dict:
        import pandas as pd

        try:
            if not isinstance(payload, bytes) or len(payload) > MAX_ARCHIVE:
                raise ValueError("备份超过大小限制。")
            with zipfile.ZipFile(io.BytesIO(payload)) as z:
                infos = z.infolist()
                names = [x.filename for x in infos]
                if (
                    len(names) != len(set(names))
                    or len(names) > 10000
                    or sum(x.file_size for x in infos) > MAX_ARCHIVE
                    or "manifest.json" not in names
                ):
                    raise ValueError("备份成员重复、过多或过大。")
                for x in infos:
                    path = PurePosixPath(x.filename)
                    if (
                        path.is_absolute()
                        or ".." in path.parts
                        or "\\" in x.filename
                        or x.flag_bits & 1
                        or x.compress_type
                        not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                    ):
                        raise ValueError("备份包含不安全的文件路径或压缩方式。")
                remaining = MAX_ARCHIVE
                manifest_blob = _read_bounded(z, "manifest.json", remaining)
                remaining -= len(manifest_blob)
                manifest = _decode(manifest_blob)
                if not isinstance(manifest, dict):
                    raise ValueError("备份清单格式无效。")
                index = manifest.get("files")
                if (
                    manifest.get("format") != FORMAT
                    or not isinstance(index, dict)
                    or set(index) != set(names) - {"manifest.json"}
                ):
                    raise ValueError("备份清单不完整。")
                files = {}
                for name, entry in index.items():
                    if name not in (
                        "project.json",
                        "legacy-original.bin",
                    ) and not re.fullmatch(
                        r"assets/[A-Za-z0-9_-]{1,96}\.parquet", name
                    ):
                        raise ValueError("备份包含未知文件。")
                    if not isinstance(entry, dict):
                        raise ValueError("备份校验信息无效。")
                    blob = _read_bounded(z, name, remaining)
                    remaining -= len(blob)
                    if len(blob) != entry.get("bytes") or hashlib.sha256(
                        blob
                    ).hexdigest() != entry.get("sha256"):
                        raise ValueError("备份文件校验失败。")
                    files[name] = blob
            p = _decode(files.pop("project.json"))
            _validate(p)
            legacy_sha = _legacy_original_sha(p)
            if legacy_sha is not None:
                _verify_legacy_original(files.get("legacy-original.bin"), legacy_sha)
            expected = {"assets/" + a + ".parquet" for a in _assets(p)}
            if set(files) - {"legacy-original.bin"} != expected:
                raise ValueError("备份数据与项目引用不一致。")
            for name in expected:
                frame = pd.read_parquet(io.BytesIO(files[name]), engine="pyarrow")
                asset = PurePosixPath(name).stem
                for study in p["studies"]:
                    for dataset in study["datasets"]:
                        for version in dataset["versions"]:
                            if version["asset"] == asset and (
                                len(frame) != version["rows"]
                                or list(frame.columns) != version["columns"]
                            ):
                                raise ValueError("备份数据形状与项目记录不一致。")
            p["restored_from"] = p["id"]
            sources = p.get("collection_source_ids", [])
            if not isinstance(sources, list) or not all(
                isinstance(x, str) and _ID.fullmatch(x) for x in sources
            ):
                raise ValueError("备份采集来源无效。")
            p["collection_source_ids"] = list(dict.fromkeys([*sources, p["id"]]))
            p["id"] = uid()
            p["revision"] = 0
            p["updated_at"] = stamp()
            for s in p["studies"]:
                for run in s["runs"]:
                    if run.get("status") in ("queued", "running"):
                        run["status"] = "interrupted"
            return self._create(p, files)
        except (
            zipfile.BadZipFile,
            KeyError,
            TypeError,
            OSError,
            EOFError,
            RuntimeError,
            zlib.error,
        ) as exc:
            raise ValueError("备份损坏或格式不支持，未修改已有项目。") from exc

    def import_legacy(self, payload: bytes, name: str) -> dict:
        from .migration import import_legacy

        return import_legacy(self, payload, name)

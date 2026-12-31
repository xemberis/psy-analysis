"""Application operations shared by the desktop and local browser interfaces."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from threading import RLock

from .store import ConflictError, Store, new_study, stamp, uid
from .worker import ComputeQueue
from .automation import external_batch, lineage, replay, source_signature

ACTIVE = ("queued", "running")


def find(items, identifier):
    for item in items:
        if item["id"] == identifier:
            return item
    raise KeyError("记录不存在或不属于本研究。")


def selection(project, sid, did=None, vid=None):
    study = find(project["studies"], sid)
    ds = find(study["datasets"], did or study["active_dataset_id"])
    version = find(ds["versions"], vid or ds["active_version_id"])
    return study, ds, version


def contains_synthetic(ds, version):
    """Check version metadata too, including pre-existing example projects."""
    return bool(
        ds.get("synthetic")
        or (version.get("summary") or {}).get("synthetic")
        or (version.get("meta") or {}).get("synthetic")
    )


def _invalidate(study, ds):
    for run in study["runs"]:
        if run["dataset_id"] == ds["id"]:
            run["stale"] = (
                bool(run.get("legacy_summary"))
                or run["version_id"] != ds["active_version_id"]
            )


def _version(asset, df, rules, summary, **extra):
    return dict(
        id=uid(),
        created_at=stamp(),
        asset=asset,
        rows=len(df),
        columns=list(df.columns),
        rules=rules,
        summary=summary,
        **extra,
    )


def _dictionary(parent, rules, columns):
    source = (
        parent.get("summary", {}).get("dictionary")
        or parent.get("meta", {}).get("dictionary")
        or {}
    )
    rename = rules.get("rename") or {}
    reverse = {entry["column"] for entry in rules.get("reverse", [])}
    result = {}
    for name, item in source.items():
        column = rename.get(name, name)
        if column in columns and isinstance(item, dict):
            result[column] = dict(item)
            if column in reverse:
                result[column]["reverse"] = not item.get("reverse", False)
    return result


def _levels(frame, plan):
    """Group labels must keep their meaning. Don't copy observed labels to project metadata."""
    import hashlib

    categorical = list(plan.get("groups", []))
    if (
        plan["method"] in ("logistic", "multinomial_logistic")
        and plan.get("options", {}).get("reference_category") is None
    ):
        codes = set(frame[plan["variables"][0]].dropna().astype(str))
        if plan["method"] != "logistic" or codes not in (
            {"0", "1"},
            {"False", "True"},
            {"0.0", "1.0"},
        ):
            raise ValueError(
                "保存自动规则前，请在专业设置中明确参照类别，以免新批次改变比较方向。"
            )
    if plan["method"] in ("logistic", "ordinal_logistic", "multinomial_logistic"):
        categorical += plan["variables"][:1]
    if plan["method"] in (
        "chi_square",
        "chi_square_gof",
        "fisher_exact",
        "cohens_kappa",
    ):
        categorical += plan["variables"]
    return {
        col: hashlib.sha256(
            json.dumps(
                list(dict.fromkeys(frame[col].dropna().astype(str)))
                if (
                    col in plan.get("groups", [])
                    and plan["method"] != "known_groups_validity"
                )
                or plan["method"] in ("chi_square_gof", "fisher_exact", "cohens_kappa")
                else sorted(set(frame[col].dropna().astype(str))),
                ensure_ascii=False,
            ).encode()
        ).hexdigest()
        for col in categorical
    }


def _check_plan(plan, columns):
    from .engine import catalog, effective_definition

    method = effective_definition(find(catalog(), plan["method"]), plan)
    variables, groups = plan["variables"], plan.get("groups", [])
    if not isinstance(variables, list) or not isinstance(groups, list):
        raise ValueError("请选择分析变量。")
    if not all(isinstance(v, str) and v in columns for v in variables + groups):
        raise ValueError("有变量未在此版本中找到，请重新核对。")
    if len(set(variables + groups)) != len(variables + groups):
        raise ValueError("同一变量不能重复分配。")
    if len(variables) < method["min_vars"] or (
        method["max_vars"] and len(variables) > method["max_vars"]
    ):
        raise ValueError("该方法所选变量数量不合适，请检查变量提示。")
    if len(groups) != method["group_count"]:
        raise ValueError("分组变量数量与统计方法不匹配。")
    if not isinstance(plan.get("options", {}), dict):
        raise ValueError("分析参数必须为一组设置。")
    json.dumps(plan, allow_nan=False)


def _new_run(study, ds, ver, plan, key):
    _check_plan(plan, ver["columns"])
    run = dict(
        id=uid(),
        study_id=study["id"],
        dataset_id=ds["id"],
        version_id=ver["id"],
        plan=copy.deepcopy(plan),
        request_id=key,
        status="queued",
        created_at=stamp(),
        result=None,
        stale=False,
    )
    if contains_synthetic(ds, ver):
        run["synthetic"] = True
    study["runs"].append(run)
    return run


class DeskService:
    def __init__(self, root: Path):
        self.store = Store(root)
        self.lock = RLock()
        self._recover()
        self.queue = ComputeQueue(self.store.root, self._claim, self._finish)

    @staticmethod
    def interrupt(project):
        changed = False
        for study in project["studies"]:
            for run in study["runs"]:
                if run["status"] in ACTIVE:
                    run.update(
                        status="interrupted", error="上次执行被中断，可重新运行。"
                    )
                    changed = True
        return changed

    def _recover(self):
        for info in self.store.list_projects():
            p = self.get(info["id"])
            if self.interrupt(p):
                self.store.save(p)

    def close(self):
        self.queue.close()
        with self.lock:
            self._recover()

    def get(self, pid):
        return self.store.get(pid)

    def _current(self, pid, rev):
        if type(rev) is not int or rev < 0:
            raise ValueError("项目版本号无效。")
        project = self.get(pid)
        if project["revision"] != rev:
            raise ConflictError("项目版本已变化，请刷新并核对后重试。")
        return project

    def mutate(self, pid, revision, fn):
        pending = []
        with self.lock:
            p = self._current(pid, revision)
            counts = {
                d["id"]: len(d["versions"]) for s in p["studies"] for d in s["datasets"]
            }
            fn(p)
            if p["mode"] == "auto":
                for study in p["studies"]:
                    for ds in study["datasets"]:
                        old = counts.get(ds["id"])
                        if old and len(ds["versions"]) > old:
                            self._schedule_version(pid, study, ds, pending)
            saved = self.store.save(p)
        for job in pending:
            self.queue.jobs.put(job)
        return saved

    def _schedule_version(self, pid, study, ds, pending):
        recipes = [
            r
            for r in study.get("recipes", [])
            if r["enabled"] and r["dataset_id"] == ds["id"]
        ]
        if not recipes:
            return
        ver = find(ds["versions"], ds["active_version_id"])
        frame = self.store.frame(pid, ver["asset"])
        if not ver["rules"] and any(r.get("steps") for r in recipes):
            try:
                transformed = replay(frame, ver, recipes)
            except (ValueError, TypeError, KeyError) as exc:
                for recipe in recipes:
                    recipe["notice"] = (
                        str(exc)[:220]
                        if isinstance(exc, ValueError)
                        else "原始数据与处理规则不匹配，请核对。"
                    )
                return
            for next_frame, rules, summary in transformed:
                if not summary.get("dictionary"):
                    summary["dictionary"] = _dictionary(ver, rules, next_frame.columns)
                summary["automatic"] = True
                if contains_synthetic(ds, ver):
                    summary["synthetic"] = True
                ver = _version(
                    self.store.put_frame(pid, next_frame),
                    next_frame,
                    rules,
                    summary,
                    parent_id=ver["id"],
                )
                ds["versions"].append(ver)
                ds["active_version_id"] = ver["id"]
                frame = next_frame
            _invalidate(study, ds)
        schema = [[k, str(t)] for k, t in frame.dtypes.items()]
        for recipe in recipes:
            if recipe.get("steps") and lineage(ds, ver)[1] != recipe["steps"]:
                recipe["notice"] = "处理过程与保存的步骤不一致，请核对。"
                continue
            if recipe.get("schema") != schema or recipe.get("rules") != ver["rules"]:
                recipe["notice"] = "字段类型或处理规则发生变化，请先核对再保存新规则。"
                continue
            if (
                "collection_status" in frame
                and not frame["collection_status"].eq("completed").fillna(False).all()
            ):
                recipe["notice"] = "本次回收含中断记录，请核对纳入规则后运行。"
                continue
            try:
                if _levels(frame, recipe["plan"]) != recipe.get("levels", {}):
                    recipe["notice"] = (
                        "分组或类别编码变化，请核对顺序和类别后保存新规则。"
                    )
                    continue
                run = _new_run(study, ds, ver, recipe["plan"], uid())
            except (KeyError, ValueError):
                recipe["notice"] = "原分析设置与新数据不匹配，请核对。"
            else:
                recipe.pop("notice", None)
                run["recipe_id"] = recipe["id"]
                pending.append((pid, study["id"], run["id"]))

    def add_study(self, pid, revision, name):
        def add(p):
            study = new_study(name)
            p["studies"].append(study)
            p["active_study_id"] = study["id"]

        return self.mutate(pid, revision, add)

    def select(self, pid, revision, sid, did=None, vid=None):
        def change(p):
            study = find(p["studies"], sid)
            p["active_study_id"] = sid
            if did or vid:
                _, ds, ver = selection(p, sid, did, vid)
                study["active_dataset_id"] = ds["id"]
                ds["active_version_id"] = ver["id"]
                _invalidate(study, ds)

        return self.mutate(pid, revision, change)

    def add_data(self, pid, revision, sid, name, df, meta):
        def add(p):
            study = find(p["studies"], sid)
            v = _version(self.store.put_frame(pid, df), df, {}, {}, meta=meta)
            ds = dict(id=uid(), name=name, versions=[v], active_version_id=v["id"])
            if meta.get("synthetic"):
                ds["synthetic"] = True
                v["summary"]["synthetic"] = True
            study["datasets"].append(ds)
            study["active_dataset_id"] = ds["id"]
            p["active_study_id"] = sid

        return self.mutate(pid, revision, add)

    def change_table(self, pid, revision, sid, did, vid, df, rules, summary, meta=None):
        if df.empty:
            raise ValueError(
                "没有保留可用记录，请调整规则后再保存。当前数据版本未改变。"
            )

        def change(p):
            study, ds, parent = selection(p, sid, did, vid)
            if ds["active_version_id"] != parent["id"]:
                raise ConflictError("预览所用的数据版本已变，请重新预览。")
            if meta is None and not summary.get("dictionary"):
                inherited = _dictionary(parent, rules, df.columns)
                if inherited:
                    summary["dictionary"] = inherited
            # An uploaded replacement is a fresh source, even inside a collection dataset.
            # The versions list keeps the history independently of transformation ancestry.
            imported = meta is not None or summary.get("kind") == "import"
            parent_summary = {} if imported or external_batch(ds, parent) else parent.get("summary") or {}
            if contains_synthetic(ds, parent):
                summary["synthetic"] = True
            for inherit_key in (
                "design_id",
                "design_version",
                "design_title",
                "design_contract",
                "engine",
                "paradigm",
            ):
                if inherit_key not in summary and inherit_key in parent_summary:
                    summary[inherit_key] = copy.deepcopy(parent_summary[inherit_key])
            ver = _version(
                self.store.put_frame(pid, df),
                df,
                rules,
                summary,
                parent_id=None if imported else parent["id"],
                meta=meta or {},
            )
            ds["versions"].append(ver)
            ds["active_version_id"] = ver["id"]
            study["active_dataset_id"] = did
            _invalidate(study, ds)

        return self.mutate(pid, revision, change)

    def recipe(self, pid, revision, sid, did, vid, name, plan, *, reapply=False):
        def add(p):
            study, ds, v = selection(p, sid, did, vid)
            if ds["active_version_id"] != vid:
                raise ConflictError("数据版本已切换。")
            _check_plan(plan, v["columns"])
            recipes = study.setdefault("recipes", [])
            extra = {}
            if reapply:
                source, steps = lineage(ds, v)
                if not steps:
                    raise ValueError("请在已处理版本中保存清洗步骤。")
                extra = dict(
                    steps=steps,
                    source_signature=source_signature(
                        source, self.store.frame(pid, source["asset"])
                    ),
                )
            if any(
                x["dataset_id"] == did
                and x["plan"] == plan
                and x.get("rules") == v["rules"]
                and x.get("steps") == extra.get("steps")
                and not x.get("notice")
                for x in recipes
            ):
                raise ValueError("已保存相同的分析规则。")
            frame = self.store.frame(pid, v["asset"])
            schema = [[k, str(t)] for k, t in frame.dtypes.items()]
            recipes.append(
                dict(
                    id=uid(),
                    name=name,
                    dataset_id=did,
                    plan=plan,
                    rules=v["rules"],
                    schema=schema,
                    levels=_levels(frame, plan),
                    created_at=stamp(),
                    enabled=True,
                    **extra,
                )
            )

        return self.mutate(pid, revision, add)

    def run(self, pid, revision, sid, did, vid, plan, key):
        with self.lock:
            p = self.get(pid)
            study, ds, ver = selection(p, sid, did, vid)
            for run in study["runs"]:
                if run.get("request_id") == key:
                    if (run["dataset_id"], run["version_id"], run["plan"]) != (
                        did,
                        vid,
                        plan,
                    ):
                        raise ConflictError("请求标识已被其他参数使用。")
                    return p
            if p["revision"] != revision or ds["active_version_id"] != vid:
                raise ConflictError("当前数据或项目已变化，请刷新后重新核对。")
            run = _new_run(study, ds, ver, plan, key)
            saved = self.store.save(p)
            self.queue.jobs.put((pid, sid, run["id"]))
            return saved

    def _claim(self, pid, sid, rid):
        with self.lock:
            p = self.get(pid)
            run = find(find(p["studies"], sid)["runs"], rid)
            if run["status"] != "queued":
                return None
            study, ds, ver = selection(p, sid, run["dataset_id"], run["version_id"])
            rule_ok = not run.get("recipe_id") or (
                p["mode"] == "auto"
                and any(
                    r["id"] == run["recipe_id"] and r["enabled"]
                    for r in study.get("recipes", [])
                )
            )
            if ds["active_version_id"] != ver["id"] or not rule_ok:
                run.update(status="cancelled", error="数据版本或执行模式已变化。")
                self.store.save(p)
                return None
            run.update(status="running", started_at=stamp())
            self.store.save(p)
            return pid, ver["asset"], run["plan"]

    def _finish(self, pid, sid, rid, status, output):
        with self.lock:
            p = self.get(pid)
            run = find(find(p["studies"], sid)["runs"], rid)
            if run["status"] not in ACTIVE:
                return
            run.update(status=status, finished_at=stamp())
            if status == "success":
                run["result"] = output
                if run.get("recipe_id"):
                    from .publication import correlation_result_text, sample_description

                    text = (
                        correlation_result_text(output, run["plan"])
                        or output["summary"]
                    )
                    run["suggestion"] = (
                        f"{output['title']}，实际使用 {sample_description(output)}。{text}"
                    )
            else:
                run["error"] = output
            self.store.save(p)

    def cancel(self, pid, sid, rid):
        with self.lock:
            p = self.get(pid)
            run = find(find(p["studies"], sid)["runs"], rid)
            if run["status"] not in ACTIVE:
                return p
            run.update(status="cancelled", finished_at=stamp())
            saved = self.store.save(p)
            self.queue.cancel((pid, sid, rid))
            return saved

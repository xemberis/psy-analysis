"""Manuscript and shared literature routes. No external service calls."""

import base64
import json

from fastapi import APIRouter, Request
from fastapi.responses import Response

from src.desk.publication import (
    all_runs,
    analysis_reference_issue,
    clean_entry,
    draft_sections,
    draft_targets,
    export_file,
    export_literature,
    literature_entries,
    now,
    paper_status,
    reference,
    stale_run,
)
from src.desk.publication_lineage import ROLE_LABELS, reference_roles, run_lineage
from src.desk.publication_refs import (
    preserve_cited_entries,
    reject_new_citation_conflicts,
)
from src.desk.table_download import attachment
from src.utils.privacy_ethics import export_pre_check

router = APIRouter()


def service(request):
    return request.app.state.service


def checked_text(value, limit=200000):
    if not isinstance(value, str) or len(value) > limit:
        raise ValueError("文本格式不正确或内容过长。")
    return value


def _revision(body: dict) -> int:
    rev = body.get("revision")
    if type(rev) is not int or rev < 0:
        raise ValueError("项目版本号无效。")
    return rev


@router.get("/projects/{pid}/paper/status")
def status(pid: str, request: Request):
    return paper_status(service(request).get(pid))


@router.get("/projects/{pid}/paper/suggestions")
def suggestions(pid: str, request: Request):
    p = service(request).get(pid)
    return {"revision": p["revision"], "sections": draft_sections(p)}


@router.post("/projects/{pid}/paper/save")
def save_paper(pid: str, body: dict, request: Request):
    title = checked_text(body.get("title", ""), 500)
    sections = body.get("sections", {})
    if not isinstance(sections, dict) or len(sections) > 100:
        raise ValueError("论文段落格式不正确。")
    sections = {checked_text(k, 200): checked_text(v) for k, v in sections.items()}
    style = body.get("reference_style", "apa7")
    if style not in {"apa7", "gbt7714"}:
        raise ValueError("请选择 APA 7 或 GB/T 7714。")

    def change(p):
        paper = p.setdefault("paper", {})
        paper.update(
            title=title, sections=sections, reference_style=style, edited_at=now()
        )

    return service(request).mutate(pid, _revision(body), change)


@router.post("/projects/{pid}/paper/refs")
def refs(pid: str, body: dict, request: Request):
    requested_role = body.get("role")
    if requested_role is not None and (
        not isinstance(requested_role, str) or requested_role not in ROLE_LABELS
    ):
        raise ValueError("分析角色应为主要分析或补充分析。")

    def change(p):
        paper = p.setdefault("paper", {})
        current = paper.setdefault("refs", [])
        roles = reference_roles(p)
        rid, action = str(body.get("run_id", "")), body.get("action", "add")
        if action not in {"add", "replace", "remove", "role"}:
            raise ValueError("不支持此引用操作。")
        status = paper_status(p)
        candidate = next((r for r in status["available_runs"] if r["id"] == rid), None)
        if action == "remove":
            paper["refs"] = [x for x in current if x != rid]
            roles.pop(rid, None)
        elif action == "role":
            if rid not in current or body.get("role") not in ROLE_LABELS:
                raise ValueError("请选择已采用的分析和有效引用角色。")
            roles[rid] = body["role"]
        elif action in {"add", "replace"}:
            if not candidate:
                raise ValueError("只能引用成功且数据版本有效的分析。")
            if issue := analysis_reference_issue(candidate, stale=candidate["stale"]):
                raise ValueError(issue)
            if action == "replace":
                old = body.get("replace_id")
                if old not in current:
                    raise ValueError("要替换的旧引用已变化，请刷新后重试。")
                paper["refs"] = list(
                    dict.fromkeys(rid if x == old else x for x in current)
                )
                roles[rid] = body.get("role") or roles.pop(old, "supplementary")
            elif rid not in current:
                current.append(rid)
                has_primary = any(
                    roles.get(r["id"]) == "primary"
                    and r["study_id"] == candidate["study_id"]
                    for r in status["refs"]
                )
                roles[rid] = body.get("role") or (
                    "supplementary" if has_primary else "primary"
                )
            if roles.get(rid) not in ROLE_LABELS:
                raise ValueError("分析角色应为主要分析或补充分析。")
        paper["ref_roles"] = {
            key: value for key, value in roles.items() if key in paper["refs"]
        }

    return service(request).mutate(pid, _revision(body), change)


@router.post("/projects/{pid}/paper/ack")
def acknowledge(pid: str, body: dict, request: Request):
    def change(p):
        s = paper_status(p)
        if s["ambiguous_citations"]:
            raise ValueError("正文含文献引用标记冲突，请核对文献库和正文。")
        if s["issues"] or s["missing_citations"]:
            raise ValueError("请先修复失效分析或缺失文献，才能确认论文。")
        p.setdefault("paper", {})["review_fingerprint"] = s["fingerprint"]
        p["paper"]["reviewed_at"] = now()

    return service(request).mutate(pid, _revision(body), change)


@router.post("/projects/{pid}/paper/draft")
def draft(pid: str, body: dict, request: Request):
    def change(p):
        generated = draft_targets(p, draft_sections(p))
        paper = p.setdefault("paper", {})
        sections = paper.setdefault("sections", {})
        for key, text in generated.items():
            if not sections.get(key, "").strip():
                sections[key] = text
        paper["generated_at"] = now()

    return service(request).mutate(pid, _revision(body), change)


def _source(project, rid):
    run = next((r for r in all_runs(project) if r["id"] == rid), None)
    if not run:
        raise KeyError("分析记录不存在或不属于这个项目。")
    if run.get("status") != "success" or not run.get("result"):
        raise ValueError("此分析尚未生成可查看的结果。")
    return run


@router.get("/projects/{pid}/runs/{rid}/provenance")
def provenance(pid: str, rid: str, request: Request):
    p = service(request).get(pid)
    return run_lineage(p, _source(p, rid))


@router.get("/projects/{pid}/runs/{rid}/figures")
def run_figures(pid: str, rid: str, request: Request):
    from src.desk.publication_figures import figures

    p = service(request).get(pid)
    run = _source(p, rid)
    display = {
        "id": run["id"],
        "study_name": run["study_name"],
        "version_id": run["version_id"],
        "result": {
            key: run["result"].get(key)
            for key in ("tables", "settings", "method", "title")
        },
    }
    display["result"]["tables"] = display["result"].get("tables") or []
    display["result"]["settings"] = display["result"].get("settings") or {}
    if not export_pre_check(json.dumps(display, ensure_ascii=False), "结果图形")[
        "safe"
    ]:
        raise ValueError("图形标签含可能识别个人的信息，请先核对变量和结果表。")
    output = []
    for figure in figures({"runs": [display]}):
        data = figure.get("data")
        output.append(
            {
                **{
                    key: figure.get(key)
                    for key in ("title", "source", "note", "filename", "pairs", "kind")
                },
                "data_url": "data:image/png;base64,"
                + base64.b64encode(data).decode("ascii")
                if data
                else None,
                "historical": stale_run(p, run),
            }
        )
    return output


@router.post("/projects/{pid}/exports/{fmt}")
def export(pid: str, fmt: str, body: dict, request: Request):
    project = service(request).get(pid)
    if project["revision"] != _revision(body):
        raise ValueError("项目已更新，请刷新后导出。")
    payload, media, name = export_file(project, fmt)
    return attachment(payload, name, media)


@router.get("/projects/{pid}/literature/preview")
def literature(pid: str, request: Request):
    p = service(request).get(pid)
    return [
        {
            **e,
            "formatted": reference(
                e, p.get("paper", {}).get("reference_style", "apa7")
            ),
        }
        for e in literature_entries(p)
    ]


@router.post("/projects/{pid}/literature/export/{fmt}")
def literature_download(pid: str, fmt: str, body: dict, request: Request):
    p = service(request).get(pid)
    if p["revision"] != _revision(body):
        raise ValueError("文献库已更新，请刷新后再导出。")
    payload, media, filename = export_literature(p, fmt)
    return attachment(payload, filename, media)


@router.post("/projects/{pid}/literature/add")
def add_entry(pid: str, body: dict, request: Request):
    entry = clean_entry(body.get("entry", {}))

    def change(p):
        previous = literature_entries(p)
        entries = previous.copy()
        existing = next(
            (i for i, e in enumerate(entries) if e["id"] == entry["id"]), None
        )
        if existing is None:
            if entry.get("doi") and any(
                e.get("doi", "").strip().lower() == entry["doi"].lower()
                for e in entries
            ):
                raise ValueError("这篇 DOI 已存在，请编辑已有条目。")
            entries.append(entry)
        else:
            entries[existing] = entry
        reject_new_citation_conflicts(previous, entries)
        preserve_cited_entries(p.get("paper", {}).get("sections", {}), previous, entries)
        p["literature"] = entries

    return service(request).mutate(pid, _revision(body), change)


@router.post("/projects/{pid}/literature/import")
def import_entries(pid: str, body: dict, request: Request):
    from src.desk.literature_review import append_selected, review_import, source_hash

    text = checked_text(body.get("text", ""), 2_000_000)
    fmt = body.get("format", "ris")
    if "selected" in body and not isinstance(body["selected"], list):
        raise ValueError("请勾选需要新增的文献。")
    if "selected" in body and body.get("source_hash") != source_hash(text, fmt):
        raise ValueError("导入文件与预览不一致，请重新预览后再选择。")

    def change(p):
        review = review_import(p, text, fmt)
        append_selected(p, review, body.get("selected"))

    return service(request).mutate(pid, _revision(body), change)


@router.post("/projects/{pid}/literature/review")
def review_entries(pid: str, body: dict, request: Request):
    from src.desk.literature_review import review_import

    p = service(request).get(pid)
    if p["revision"] != _revision(body):
        raise ValueError("文献库已更新，请刷新后重新预览。")
    return review_import(
        p, checked_text(body.get("text", ""), 2_000_000), body.get("format", "ris")
    )


@router.post("/projects/{pid}/literature/remove")
def remove_entry(pid: str, body: dict, request: Request):
    def change(p):
        previous = literature_entries(p)
        kept = [e for e in previous if e["id"] != body.get("id")]
        preserve_cited_entries(p.get("paper", {}).get("sections", {}), previous, kept)
        p["literature"] = kept

    return service(request).mutate(pid, _revision(body), change)

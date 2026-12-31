"""Synthetic citation identity checks through the local manuscript handlers."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from src.desk import manuscript, publication
from src.desk.store import Store


class LocalStudy:
    def __init__(self, store, pid):
        self.store = store
        self.pid = pid
        self.request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(service=self)))

    def get(self, pid):
        return self.store.get(pid)

    def mutate(self, pid, revision, change):
        project = self.get(pid)
        assert project["revision"] == revision
        change(project)
        return self.store.save(project)

    def call(self, fn, **fields):
        body = {"revision": self.get(self.pid)["revision"], **fields}
        return fn(self.pid, body, self.request)


@pytest.fixture
def study(tmp_path, monkeypatch):
    # Run the real formatter without initializing unrelated search and workflow modules.
    module_name = "src.paper_writer.literature_manager"
    module_path = Path(__file__).resolve().parents[1] / "src/paper_writer/literature_manager.py"
    spec = spec_from_file_location(module_name, module_path)
    formatter = module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, formatter)
    spec.loader.exec_module(formatter)
    store = Store(tmp_path)
    return LocalStudy(store, store.create_project("合成引用实验")["id"])


def entry(id, key, title, author="Nebulor, A.", year="2094"):
    return {"id": id, "key": key, "title": title, "authors": [author], "year": year}


@pytest.mark.parametrize(("identifier", "key"), [("beta-id", "alpha-id"), ("alpha-key", "beta-key")])
def test_literature_edit_rejects_new_cross_alias_collisions(study, identifier, key):
    saved = study.call(manuscript.add_entry, entry=entry("alpha-id", "alpha-key", "Fictional Alpha"))
    with pytest.raises(ValueError, match="文献引用标记冲突"):
        study.call(manuscript.add_entry, entry=entry(identifier, key, "Fictional Beta"))
    assert study.get(study.pid)["revision"] == saved["revision"]


@pytest.mark.parametrize("style", ["apa7", "gbt7714"])
def test_legacy_conflict_preserves_edits_and_blocks_both_export_styles(study, style):
    legacy = study.get(study.pid)
    legacy["literature"] = [
        publication.clean_entry(entry("alpha-id", "", "Fictional Alpha")),
        publication.clean_entry(entry("beta-id", "alpha-id", "Fictional Beta", "Quasivo, B.", "2095")),
    ]
    sections = {"results": "手写结论 [@alpha-id]", "discussion": "手写讨论。"}
    legacy["paper"].update(sections=sections, reference_style=style)
    legacy["paper"]["review_fingerprint"] = publication.fingerprint(legacy)
    study.store.save(legacy)

    saved = study.call(manuscript.save_paper, title="手写标题", sections=sections, reference_style=style)
    assert saved["paper"]["sections"] == sections
    status = publication.paper_status(saved)
    assert status["ambiguous_citations"] == ["alpha-id"]
    assert status["missing_citations"] == [] and not status["can_export"]
    with pytest.raises(ValueError, match="文献引用标记冲突"):
        publication.export_parts(saved)
    with pytest.raises(ValueError, match="文献引用标记冲突"):
        study.call(manuscript.acknowledge)

    study.call(manuscript.add_entry, entry=entry("alpha-id", "", "Fictional Alpha revised", "Nebulor, A.", "2094"))
    study.call(manuscript.add_entry, entry=entry("gamma-id", "gamma", "Fictional Gamma"))
    repaired = study.call(manuscript.add_entry, entry=entry("beta-id", "beta-key", "Fictional Beta", "Quasivo, B.", "2095"))
    assert repaired["paper"]["sections"] == sections
    fixed_sections = {**sections, "results": "手写结论 [@beta-key]"}
    study.call(manuscript.save_paper, title="手写标题", sections=fixed_sections, reference_style=style)
    approved = study.call(manuscript.acknowledge)
    parts = publication.export_parts(approved)
    actual = parts["sections"]["results"]
    assert actual.endswith("（Quasivo，2095）" if style == "apa7" else "[2]")
    assert parts["sections"]["discussion"] == "手写讨论。"


def test_import_preview_reserves_existing_ids_and_preserves_existing_citations(study):
    study.call(manuscript.add_entry, entry=entry("alpha-id", "", "Fictional Alpha"))
    text = "@article{alpha-id, title={Fictional Beta}, author={Quasivo, B.}, year={2095}}"
    preview = study.call(manuscript.review_entries, text=text, format="bibtex")
    assert preview["rows"][0]["key_change"] == {"from": "alpha-id", "to": "alpha-id_import2"}
    project = study.call(manuscript.import_entries, text=text, format="bibtex", selected=[0],
                         source_hash=preview["source_hash"])
    assert [record["key"] for record in project["literature"]] == ["", "alpha-id_import2"]
    study.call(manuscript.save_paper, title="虚构稿", sections={"results": "甲 [@alpha-id]，乙 [@alpha-id_import2]"})
    parts = publication.export_parts(study.call(manuscript.acknowledge))
    assert parts["sections"]["results"] == "甲 （Nebulor，2094），乙 （Quasivo，2095）"


def test_same_entry_id_and_key_is_unambiguous(study):
    study.call(manuscript.add_entry, entry=entry("alpha-id", "alpha-id", "Fictional Alpha"))
    study.call(manuscript.save_paper, title="虚构稿", sections={"results": "甲 [@alpha-id]"})
    approved = study.call(manuscript.acknowledge)
    assert publication.paper_status(approved)["can_export"]
    assert publication.export_parts(approved)["sections"]["results"] == "甲 （Nebulor，2094）"


def test_ambiguous_literature_does_not_block_analysis_suggestions():
    project = {
        "id": "synthetic-project", "name": "虚构项目",
        "literature": [entry("alpha-id", "", "Fictional Alpha"), entry("beta-id", "alpha-id", "Fictional Beta")],
        "paper": {"refs": ["run"], "sections": {"discussion": "手写 [@alpha-id]"}},
        "studies": [{"id": "study", "name": "虚构研究",
                     "datasets": [{"id": "data", "active_version_id": "v1", "versions": [{"id": "v1"}]}],
                     "runs": [{"id": "run", "status": "success", "dataset_id": "data", "version_id": "v1",
                               "plan": {"variables": ["虚构变量"]},
                               "result": {"title": "虚构分析", "summary": "虚构结果。", "n": 3}}]}],
    }
    assert publication.paper_status(project)["ambiguous_citations"] == ["alpha-id"]
    assert "虚构结果" in publication.draft_sections(project)["results"]
    assert project["paper"]["sections"]["discussion"] == "手写 [@alpha-id]"


def test_apa7_same_author_year_uses_the_same_suffix_in_text_and_references(study):
    study.call(manuscript.add_entry, entry=entry("beta-id", "beta", "Fictional Beta"))
    study.call(manuscript.add_entry, entry=entry("alpha-id", "alpha", "Fictional Alpha"))
    study.call(manuscript.save_paper, title="虚构稿", sections={"results": "乙 [@beta]，甲 [@alpha]"})
    approved = study.call(manuscript.acknowledge)
    parts = publication.export_parts(approved)
    assert parts["sections"]["results"] == "乙 （Nebulor，2094b），甲 （Nebulor，2094a）"
    assert any("(2094a). Fictional Alpha." in text for text in parts["references"])
    assert any("(2094b). Fictional Beta." in text for text in parts["references"])
    assert [record["year"] for record in parts["literature_evidence"]] == ["2094", "2094"]


def test_apa7_preserves_a_group_with_existing_year_suffixes(study):
    study.call(manuscript.add_entry, entry=entry("a", "a", "Fictional Alpha"))
    study.call(manuscript.add_entry, entry=entry("b", "b", "Fictional Beta"))
    study.call(manuscript.add_entry, entry=entry("c", "c", "Fictional Gamma", year="2094a"))
    study.call(manuscript.save_paper, title="虚构稿", sections={"results": "甲 [@a]，乙 [@b]，丙 [@c]"})
    parts = publication.export_parts(study.call(manuscript.acknowledge))
    assert parts["sections"]["results"] == "甲 （Nebulor，2094），乙 （Nebulor，2094），丙 （Nebulor，2094a）"
    assert sum("2094a" in text for text in parts["references"]) == 1

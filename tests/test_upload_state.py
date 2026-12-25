"""同名文件替换与安全提交测试。"""

from src.ui.upload_state import commit_loaded_dataset, uploaded_file_identity


class FakeUpload:
    def __init__(self, data: bytes, *, name="data.csv", file_id=None):
        self._data = data
        self.name = name
        self.size = len(data)
        self.file_id = file_id

    def getbuffer(self):
        return memoryview(self._data)


def test_same_name_and_size_with_different_file_id_is_a_replacement():
    first = FakeUpload(b"a,b\n1,2", file_id="first")
    second = FakeUpload(b"a,b\n3,4", file_id="second")
    assert uploaded_file_identity(first) != uploaded_file_identity(second)


def test_identity_falls_back_to_content_hash():
    first = FakeUpload(b"one")
    second = FakeUpload(b"two")
    assert uploaded_file_identity(first) != uploaded_file_identity(second)


def test_commit_replaces_dataset_only_after_caller_has_validated_everything():
    old_df = object()
    new_df = object()
    state = {
        "df": old_df,
        "analysis_output": {"old": True},
        "plan": object(),
        "_upload_error": "old error",
    }
    identity = ("data.csv", 10, "new")
    commit_loaded_dataset(
        state,
        dataframe=new_df,
        meta={"rows": 1},
        inspector={"x": {}},
        file_name="data.csv",
        identity=identity,
    )
    assert state["df"] is new_df
    assert state["analysis_output"] is None
    assert state["plan"] is None
    assert state["_uploaded_file_identity"] == identity
    assert "_upload_error" not in state


def test_template_replacement_drives_readiness_and_diagnostics_with_the_new_table():
    import pandas as pd
    from src.utils.feedback_logger import generate_diagnostic_package
    from src.utils.readiness_scorer import compute_readiness

    original = pd.DataFrame({"old": [1]})
    current = pd.DataFrame({"score": range(15), "other": range(15)})
    state = {"df": original, "uploaded_df": original, "current_file_name": "sample.csv"}
    commit_loaded_dataset(
        state, dataframe=current, meta={}, inspector={}, file_name="new.csv", identity=("new.csv", 15, "1"),
    )
    assert "uploaded_df" not in state and "current_file_name" not in state
    for prior in (None, original):
        combined = {**state, "uploaded_df": prior}
        health = next(r for r in compute_readiness(combined).items if r.dimension == "数据健康")
        assert health.status == "good" and "n=15" in health.detail
        assert generate_diagnostic_package(combined)["system_state"]["data_shape"] == [15, 2]
        combined["df"] = None
        assert not generate_diagnostic_package(combined)["system_state"]["has_data"]
    assert original.columns.tolist() == ["old"]


def test_practice_samples_support_bundled_csv_and_generator_when_not_shipped(tmp_path, monkeypatch):
    from src.ui import data_upload

    monkeypatch.setattr(data_upload, "__file__", str(tmp_path / "src/ui/data_upload.py"))
    for name in ("sample_ttest.csv", "sample_anova.csv", "sample_survey.csv"):
        generated = data_upload.prepare_practice_table(name)
        assert generated["meta"]["is_demo"] and generated["meta"]["source_type"] == "本地模拟"
        assert len(generated["dataframe"]) == generated["meta"]["row_count"]
    folder = tmp_path / "tests/fixtures"
    folder.mkdir(parents=True)
    (folder / "sample_ttest.csv").write_bytes(b"a,b\n1,2\n3,4\n")
    bundled = data_upload.prepare_practice_table("sample_ttest.csv")
    assert bundled["meta"]["is_demo"] and bundled["dataframe"]["b"].tolist() == [2, 4]

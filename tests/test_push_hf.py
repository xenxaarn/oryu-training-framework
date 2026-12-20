from __future__ import annotations

import sys
import types
from pathlib import Path

from oryu.push_hf import push_model_folder


def _write_bundle(folder: Path) -> None:
    folder.mkdir()
    required = (
        "README.md", "config.json", "model.safetensors", "tokenizer.json",
        "tokenizer_config.json", "generation_config.json", "export_manifest.json",
        "configuration_oryu.py", "modeling_oryu.py", "modeling_oryu_native.py",
        "tokenization_oryu.py",
    )
    for name in required:
        (folder / name).write_text("test", encoding="utf-8")


def test_push_hf_creates_private_repo_and_uploads_bundle(tmp_path: Path, monkeypatch) -> None:
    calls = []

    class FakeApi:
        def create_repo(self, **kwargs):
            calls.append(("create", kwargs))

        def upload_folder(self, **kwargs):
            calls.append(("upload", kwargs))

    module = types.ModuleType("huggingface_hub")
    module.HfApi = FakeApi
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)
    folder = tmp_path / "bundle"
    _write_bundle(folder)

    url = push_model_folder(
        folder,
        "test-org/Oryu-1B",
        private=True,
        create_repo=True,
        commit_message="test upload",
    )

    assert url == "https://huggingface.co/test-org/Oryu-1B"
    assert calls[0] == (
        "create",
        {"repo_id": "test-org/Oryu-1B", "repo_type": "model", "private": True, "exist_ok": True},
    )
    assert calls[1][0] == "upload"
    assert calls[1][1]["repo_id"] == "test-org/Oryu-1B"
    assert calls[1][1]["folder_path"] == str(folder.resolve())


def test_push_hf_rejects_incomplete_export(tmp_path: Path) -> None:
    folder = tmp_path / "bundle"
    folder.mkdir()
    (folder / "README.md").write_text("partial", encoding="utf-8")
    try:
        push_model_folder(folder, "test-org/Oryu-1B")
    except FileNotFoundError as error:
        assert "model.safetensors" in str(error)
    else:
        raise AssertionError("Incomplete model bundle should not be uploaded.")

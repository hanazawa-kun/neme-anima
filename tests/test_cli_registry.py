"""`project create/register/list` keep the UI's project registry in sync.

Regression: a project made with the CLI existed on disk but the UI never showed
it, because only the UI's own endpoints wrote to ``~/.neme-anima/db.sqlite``.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from neme_anima.cli import app
from neme_anima.server.app import create_app
from neme_anima.server.registry import ProjectRegistry, default_registry, default_state_dir
from neme_anima.storage.project import Project

runner = CliRunner()


def _slugs() -> list[str]:
    return [e.slug for e in default_registry().list()]


def test_default_state_dir_honours_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("NEME_STATE_DIR", str(tmp_path / "x"))
    assert default_state_dir() == tmp_path / "x"
    monkeypatch.delenv("NEME_STATE_DIR")
    assert default_state_dir() == Path.home() / ".neme-anima"


def test_create_registers_in_the_ui_registry(tmp_path: Path):
    target = tmp_path / "fase4-tanpa-ref"
    res = runner.invoke(app, ["project", "create", str(target), "--name", "tanpa-ref"])
    assert res.exit_code == 0, res.output
    assert _slugs() == ["fase4-tanpa-ref"]
    entry = default_registry().get("fase4-tanpa-ref")
    assert entry is not None and entry.name == "tanpa-ref"
    assert os.path.samefile(entry.folder, target)


def test_cli_created_project_is_visible_through_the_ui_api(tmp_path: Path):
    """End to end: the exact symptom — the UI's GET /api/projects lists it."""
    runner.invoke(app, ["project", "create", str(tmp_path / "p1"), "--name", "P One"])
    client = TestClient(create_app())  # no state_dir: resolves like `neme-anima ui`
    rows = client.get("/api/projects").json()
    assert [(r["slug"], r["name"], r["missing"]) for r in rows] == [("p1", "P One", False)]
    assert client.get("/api/projects/p1").status_code == 200


def test_cli_create_uses_the_shared_threshold_defaults(tmp_path: Path):
    overrides = {"crop": {"pad_ratio": 0.2}}
    default_registry().set_threshold_defaults(overrides)
    target = tmp_path / "from-cli"
    result = runner.invoke(app, ["project", "create", str(target), "--name", "CLI"])
    assert result.exit_code == 0, result.output
    assert Project.load(target).thresholds_overrides == overrides


def test_create_refuses_slug_owned_by_another_live_folder(tmp_path: Path):
    runner.invoke(app, ["project", "create", str(tmp_path / "a" / "megumin"), "--name", "A"])
    res = runner.invoke(app, ["project", "create", str(tmp_path / "b" / "megumin"), "--name", "B"])
    assert res.exit_code == 1
    assert "megumin" in res.output
    # Nothing was created and the first entry still points at the first folder.
    assert not (tmp_path / "b" / "megumin").exists()
    assert os.path.samefile(default_registry().get("megumin").folder, tmp_path / "a" / "megumin")


def test_create_may_reuse_slug_whose_folder_is_gone(tmp_path: Path):
    runner.invoke(app, ["project", "create", str(tmp_path / "a" / "megumin"), "--name", "A"])
    (tmp_path / "a" / "megumin" / "project.json").unlink()
    res = runner.invoke(app, ["project", "create", str(tmp_path / "b" / "megumin"), "--name", "B"])
    assert res.exit_code == 0, res.output
    assert os.path.samefile(default_registry().get("megumin").folder, tmp_path / "b" / "megumin")


def test_register_adds_an_existing_unlisted_project(tmp_path: Path):
    Project.create(tmp_path / "old", name="Old")  # made the pre-fix way: no registry write
    assert _slugs() == []
    res = runner.invoke(app, ["project", "register", str(tmp_path / "old")])
    assert res.exit_code == 0, res.output
    assert _slugs() == ["old"]


def test_register_is_idempotent_for_the_same_folder(tmp_path: Path):
    Project.create(tmp_path / "old", name="Old")
    for _ in range(2):
        assert runner.invoke(app, ["project", "register", str(tmp_path / "old")]).exit_code == 0
    assert _slugs() == ["old"]


def test_register_rejects_a_folder_without_project_json(tmp_path: Path):
    (tmp_path / "empty").mkdir()
    res = runner.invoke(app, ["project", "register", str(tmp_path / "empty")])
    assert res.exit_code == 1
    assert _slugs() == []


def test_register_refuses_to_repoint_an_existing_slug(tmp_path: Path):
    Project.create(tmp_path / "a" / "dup", name="A")
    Project.create(tmp_path / "b" / "dup", name="B")
    assert runner.invoke(app, ["project", "register", str(tmp_path / "a" / "dup")]).exit_code == 0
    res = runner.invoke(app, ["project", "register", str(tmp_path / "b" / "dup")])
    assert res.exit_code == 1
    assert os.path.samefile(default_registry().get("dup").folder, tmp_path / "a" / "dup")


def test_list_shows_projects_and_missing_folders(tmp_path: Path):
    assert "no projects registered" in runner.invoke(app, ["project", "list"]).output
    runner.invoke(app, ["project", "create", str(tmp_path / "keep"), "--name", "Keep"])
    runner.invoke(app, ["project", "create", str(tmp_path / "gone"), "--name", "Gone"])
    (tmp_path / "gone" / "project.json").unlink()
    out = runner.invoke(app, ["project", "list"]).output
    assert "keep" in out and "gone" in out and "missing" in out


def test_create_survives_an_unusable_registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The registry is only pointers: a broken one must not stop project creation."""
    def boom(self, project):  # noqa: ANN001
        raise RuntimeError("database is locked")

    monkeypatch.setattr(ProjectRegistry, "register", boom)
    res = runner.invoke(app, ["project", "create", str(tmp_path / "p"), "--name", "p"])
    assert res.exit_code == 0, res.output
    assert (tmp_path / "p" / "project.json").exists()
    assert "project register" in res.output.replace("\n", " ")

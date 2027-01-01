from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from neme_anima import supervise
from neme_anima.extraction_cache import (
    is_complete,
    is_interrupted,
    mark_run_complete,
    mark_run_started,
)
from neme_anima.server.app import create_app
from neme_anima.storage.project import Project


def _project(tmp_path: Path, n: int = 3) -> Project:
    p = Project.create(tmp_path / "p", name="p")
    for i in range(n):
        f = tmp_path / f"ep{i}.mkv"
        f.write_bytes(b"")
        p.add_source(f)
    return Project.load(tmp_path / "p")


def test_run_markers(tmp_path):
    p = _project(tmp_path, 1)
    assert not is_complete(p, "ep0") and not is_interrupted(p, "ep0")
    mark_run_started(p, "ep0")
    assert is_interrupted(p, "ep0")
    mark_run_complete(p, "ep0")
    assert is_complete(p, "ep0") and not is_interrupted(p, "ep0")
    # cache stamped after tracking but identify never finished (old project, crashed)
    (p.cache_dir_for("ep1")).mkdir(parents=True)
    (p.cache_dir_for("ep1") / "tracklets.parquet").write_bytes(b"x")
    assert is_interrupted(p, "ep1")


def test_process_all_dry_run_then_queue(tmp_path):
    p = _project(tmp_path)
    (tmp_path / "ep2.mkv").unlink()
    app = create_app(state_dir=tmp_path / "state")
    app.state.registry.register(p)
    client = TestClient(app)  # no lifespan: jobs stay pending
    url = f"/api/projects/{p.slug}/sources/process-all"
    plan = client.post(url, json={"dry_run": True}).json()
    assert plan["selected"] == [0, 1] and plan["no_refs"] == 2 and plan["jobs"] == []
    assert plan["skipped"] == [{"source_idx": 2, "reason": "file missing"}]
    assert len(client.post(url, json={}).json()["jobs"]) == 2
    again = client.post(url, json={}).json()
    assert again["jobs"] == [] and again["skipped"][0]["reason"] == "already queued"


def _fake_spawn(script):
    """script: list of (exit_code, done, current, clean) per child launch."""
    calls = []

    def spawn(cmd, env):
        calls.append((cmd[cmd.index("--indices") + 1], env.get("NEME_GPU_CONCURRENCY")))
        code, done, current, clean = script[len(calls) - 1]
        Path(cmd[cmd.index("--state") + 1]).write_text(
            json.dumps({"done": done, "current": current, "clean": clean}))
        return code

    return spawn, calls


def test_supervisor_retries_then_skips(monkeypatch):
    monkeypatch.delenv("NEME_GPU_CONCURRENCY", raising=False)
    spawn, calls = _fake_spawn([
        (-11, [0], 1, False), (-11, [], 1, False), (0, [2], None, True)])
    said = []
    code = supervise.run_supervised(["x"], [0, 1, 2], {1: "ep1.mkv"}, said.append, spawn=spawn)
    assert code == 4
    assert calls == [("0,1,2", None), ("1,2", "1"), ("2", "1")]
    assert any("NOT extracted: ep1.mkv" in m for m in said)


def test_supervisor_keeps_handled_exit_codes_and_startup_crash():
    spawn, calls = _fake_spawn([(3, [], 0, True)])
    assert supervise.run_supervised(["x"], [0], {}, print, spawn=spawn) == 3
    spawn, calls = _fake_spawn([(-6, [], None, False)])
    assert supervise.run_supervised(["x"], [0], {}, print, spawn=spawn) == -6
    assert len(calls) == 1


def test_supervised_cli_real_child(tmp_path, monkeypatch):
    """The real command line + state file, with a child that fails with a Python error."""
    from typer.testing import CliRunner

    from neme_anima.cli import app

    monkeypatch.setenv("NEME_SUPERVISE", "1")
    _project(tmp_path, 2)  # empty video files: the child raises, no crash retry
    res = CliRunner().invoke(app, ["project", "extract", str(tmp_path / "p")])
    assert res.exit_code == 4 and "CRASH" not in res.output


def test_cluster_undo_restores_grouping_names_and_folders(tmp_path):
    from neme_anima.storage import cluster_store as cs
    from tests.test_phase6 import clustered

    p = clustered(tmp_path)

    def snapshot():
        members = {c["name"]: c["members"] for c in cs.list_clusters(p)}
        folders = sorted(f.relative_to(p.root).as_posix()
                         for f in (p.root / "output" / "discovered").rglob("*.png"))
        return members, folders

    original = snapshot()
    ids = [c["id"] for c in cs.list_clusters(p)]
    cs.rename(p, ids[0], "Mio")
    renamed = snapshot()
    cs.merge(p, ids[:2], force=True)
    cs.dissolve(p, ids[0])
    assert cs.undo(p)["label"] == "dissolve"
    assert cs.undo(p)["label"] == "merge"
    assert snapshot() == renamed
    cs.undo(p)
    assert snapshot() == original
    assert cs.edited_count(p) == 0 and cs.verify(p) == []
    assert cs.undo(p)["label"] == "clustering run"
    assert cs.list_clusters(p) == []

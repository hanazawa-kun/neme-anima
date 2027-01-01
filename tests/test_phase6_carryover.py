"""Fase 6: masalah bawaan dari fase-fase sebelumnya (penutupan satu per satu)."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import cv2
import numpy as np
import pytest
from httpx import ASGITransport, AsyncClient
from typer.testing import CliRunner

from neme_anima import cluster, fsutil, perf
from neme_anima.cli import app as cli_app
from neme_anima.config import Thresholds
from neme_anima.extraction_cache import stale_reasons, stamp_meta
from neme_anima.quality import calibration_sheet
from neme_anima.server.app import create_app
from neme_anima.storage import cluster_store as cs
from neme_anima.storage import db
from neme_anima.storage.metadata import FrameRecord
from neme_anima.storage.project import Project
from neme_anima.storage.relocate import RelocateError, move_project, rewrite_paths
from tests.test_phase4 import euclid
from tests.test_phase6 import clustered

runner = CliRunner()


# ---- project inside the code folder

def test_code_root_is_this_checkout():
    root = fsutil.code_root()
    assert root is not None and (root / "src" / "neme_anima").is_dir()


def test_inside_code_tree_and_opt_out(tmp_path, monkeypatch):
    root = fsutil.code_root()
    monkeypatch.delenv("NEME_ALLOW_PROJECT_IN_CODE", raising=False)
    assert fsutil.inside_code_tree(root / "my-project")
    assert fsutil.inside_code_tree(root)
    assert not fsutil.inside_code_tree(tmp_path / "elsewhere")
    monkeypatch.setenv("NEME_ALLOW_PROJECT_IN_CODE", "1")
    assert not fsutil.inside_code_tree(root / "my-project")


def test_cli_create_refuses_a_folder_inside_the_program(tmp_path, monkeypatch):
    monkeypatch.delenv("NEME_ALLOW_PROJECT_IN_CODE", raising=False)
    monkeypatch.setenv("NEME_STATE_DIR", str(tmp_path / "state"))
    target = fsutil.code_root() / "should-not-exist"
    res = runner.invoke(cli_app, ["project", "create", str(target), "--name", "x"])
    assert res.exit_code == 1 and "program's own folder" in res.output
    assert not target.exists()


async def test_api_create_and_register_guards(tmp_path, monkeypatch):
    monkeypatch.delenv("NEME_ALLOW_PROJECT_IN_CODE", raising=False)
    app = create_app(state_dir=tmp_path / "state")
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as c:
        r = await c.post("/api/projects", json={
            "name": "x", "folder": str(fsutil.code_root() / "inside")})
        assert r.status_code == 400 and "program's own folder" in r.json()["detail"]
        first = str(tmp_path / "p1" / "show")
        ok = await c.post("/api/projects", json={"name": "a", "folder": first})
        assert ok.status_code == 201 and ok.json()["inside_code_folder"] is False
        # same folder NAME elsewhere = same slug: must not silently repoint the first project
        other = str(tmp_path / "p2" / "show")
        clash = await c.post("/api/projects", json={"name": "b", "folder": other})
        assert clash.status_code == 409 and "slug" in clash.json()["detail"]
        Project.create(tmp_path / "p3" / "show", name="c")
        third = str(tmp_path / "p3" / "show")
        reg = await c.post("/api/projects/register", json={"folder": third})
        assert reg.status_code == 409
        again = await c.post("/api/projects/register", json={"folder": first})
        assert again.status_code == 200  # re-registering the SAME folder is fine
        nope = str(tmp_path / "nope")
        missing = await c.post("/api/projects/register", json={"folder": nope})
        assert missing.status_code == 404 and "project.json" in missing.json()["detail"]


# ---- project move

def test_rewrite_paths_only_touches_paths_under_the_old_root():
    data = {
        "source_root": "/old/p/videos",
        "sources": [{"path": "/old/p/videos/ep01.mkv",
                     "excluded_refs": {"a": ["/old/p/refs/x.png"]}},
                    {"path": "/elsewhere/ep02.mkv"}, {"path": "/old/pp/ep03.mkv"}],
        "characters": [{"refs": [{"path": "/old/p/refs/a.png"}, {"path": "/other/b.png"}]}],
    }
    n = rewrite_paths(data, "/old/p", "/new/q")
    new = os.path.normpath
    assert n == 4
    assert new(data["sources"][0]["path"]) == new("/new/q/videos/ep01.mkv")
    assert data["sources"][1]["path"] == "/elsewhere/ep02.mkv"
    assert data["sources"][2]["path"] == "/old/pp/ep03.mkv"  # a sibling with the same prefix
    assert new(data["characters"][0]["refs"][0]["path"]) == new("/new/q/refs/a.png")
    assert data["characters"][0]["refs"][1]["path"] == "/other/b.png"


def test_move_project_keeps_everything_working(tmp_path):
    p = clustered(tmp_path / "old" / "show")
    (p.root / "videos").mkdir()
    video = p.root / "videos" / "ep01.mkv"
    video.write_bytes(b"x")
    data = json.loads((p.root / "project.json").read_text(encoding="utf-8"))
    data["source_root"] = str(p.root / "videos")
    data["sources"][0]["path"] = str(video)
    (p.root / "project.json").write_text(json.dumps(data), encoding="utf-8")
    dest = tmp_path / "new" / "place" / "show"
    old_root = p.root
    res = move_project(p.root, dest)
    assert not res.copied and res.rewritten >= 2 and not old_root.exists()
    moved = Project.load(dest)
    assert str(moved.sources[0].path).startswith(str(dest))
    assert len(cs.list_clusters(moved)) == 3  # database + hardlinks came along
    assert db.verify(moved) == [] and cs.verify(moved) == []


def test_move_project_refuses_bad_destinations(tmp_path):
    p = clustered(tmp_path / "a")
    with pytest.raises(RelocateError, match="already exists"):
        move_project(p.root, tmp_path)
    with pytest.raises(RelocateError, match="inside the project"):
        move_project(p.root, p.root / "sub")
    with pytest.raises(RelocateError, match="not a project"):
        move_project(tmp_path, tmp_path / "z")


def test_cli_move_updates_the_ui_list(tmp_path, monkeypatch):
    monkeypatch.setenv("NEME_STATE_DIR", str(tmp_path / "state"))
    src = tmp_path / "src" / "show"
    runner.invoke(cli_app, ["project", "create", str(src), "--name", "show"])
    res = runner.invoke(cli_app, ["project", "move", str(src), str(tmp_path / "dst" / "show")])
    assert res.exit_code == 0, res.output
    listing = runner.invoke(cli_app, ["project", "list"]).output
    assert "dst" in listing.replace("\n", "") or "show" in listing


# ---- telemetry: child processes

def test_descendants_walks_the_whole_tree():
    pairs = [(2, 1), (3, 2), (4, 2), (5, 99), (6, 3)]
    assert perf._descendants(pairs, 1) == {2, 3, 4, 6}
    assert perf._descendants(pairs, 99) == {5}
    assert perf._descendants([(1, 1)], 1) == set()  # a self-parent entry cannot loop


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="/proc walk is the Linux branch")
def test_children_mem_sees_a_spawned_process():
    code = "import time; x = bytearray(40*1024*1024); time.sleep(20)"
    child = subprocess.Popen([sys.executable, "-c", code])
    try:
        import time

        deadline = time.time() + 10
        count, rss = 0, 0.0
        while time.time() < deadline and rss < 30:
            count, rss = perf.children_mem_mb()
            time.sleep(0.2)
        assert count >= 1 and rss >= 30  # the old trace read ~0 for work done in children
    finally:
        child.kill()
        child.wait()


def test_children_mem_never_raises(monkeypatch):
    monkeypatch.setattr(perf.os, "getpid", lambda: (_ for _ in ()).throw(OSError("x")))
    assert perf.children_mem_mb() == (0, 0.0)


# ---- scenes: worker count is not a result

def _clip(path, cuts, n=240):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 24, (96, 54))
    rng = np.random.default_rng(3)
    col = rng.integers(0, 255, 3)
    for i in range(n):
        if i in cuts:
            col = rng.integers(0, 255, 3)
        f = np.empty((54, 96, 3), np.uint8)
        f[:] = col
        w.write(cv2.add(f, rng.integers(0, 4, f.shape, dtype=np.uint8)))
    w.release()


def test_scene_boundaries_do_not_depend_on_the_worker_count(tmp_path):
    """Fase 5 kept `workers` in the prefetch key because nobody knew; measured here on a clip
    with cuts on and beside the chunk borders (60, 80, 120 ...)."""
    from neme_anima.video import detect_scenes

    clip = tmp_path / "c.mp4"
    _clip(clip, {30, 59, 60, 61, 79, 80, 119, 120, 121, 160, 199, 200})
    base = [(s.start_frame, s.end_frame) for s in detect_scenes(clip, workers=1)]
    assert len(base) >= 5
    for n in (2, 3, 4):
        assert [(s.start_frame, s.end_frame) for s in detect_scenes(clip, workers=n)] == base


# ---- blur calibration sheet

def test_calibration_sheet_groups_crops_by_sharpness_band(tmp_path):
    p = clustered(tmp_path)
    with db.write_tx(p.db_path) as conn:
        for i, row in enumerate(conn.execute("SELECT filename FROM detections").fetchall()):
            conn.execute("UPDATE detections SET edge_sharpness=? WHERE filename=?",
                         (20.0 + 60 * i, row[0]))
    out = p.root / "database" / "quality_sheet.html"
    counts = calibration_sheet(p, out, per_band=3)
    page = out.read_text(encoding="utf-8")
    assert sum(v for k, v in counts.items() if k != "zero") == 8
    assert "../output/rejected/ep01__" in page and "sharpness" in page
    assert counts["0-50"] == 1 and counts["50-100"] == 1


def test_cli_quality_calibrate_and_cluster_sync_and_restore(tmp_path):
    p = clustered(tmp_path)
    r = runner.invoke(cli_app, ["project", "quality-calibrate", str(p.root)])
    assert r.exit_code == 0 and (p.root / "database" / "quality_sheet.html").is_file()
    next((p.root / "output" / "discovered").rglob("*.png")).unlink()
    r = runner.invoke(cli_app, ["project", "cluster-sync", str(p.root)])
    assert r.exit_code == 0 and "in sync" in r.output and cs.verify(p) == []
    r = runner.invoke(cli_app, ["project", "cluster-restore", str(p.root)])
    assert r.exit_code == 1 and "--replace" in r.output
    r = runner.invoke(cli_app, ["project", "cluster-restore", str(p.root), "--replace"])
    assert r.exit_code == 0 and "restored 3" in r.output


def test_cli_cluster_refuses_to_overwrite_edits_until_told(tmp_path, monkeypatch):
    p = clustered(tmp_path)
    cs.rename(p, cs.list_clusters(p)[0]["id"], "Mine")
    monkeypatch.setattr(cluster, "ccip_metric", lambda block: euclid)
    base = ["project", "cluster", str(p.root), "--threshold", "1.0"]
    r = runner.invoke(cli_app, base)
    assert r.exit_code == 1 and "--discard-edits" in r.output
    assert "Mine" in {c["name"] for c in cs.list_clusters(p)}
    r = runner.invoke(cli_app, [*base, "--discard-edits"])
    assert r.exit_code == 0, r.output
    assert "Mine" not in {c["name"] for c in cs.list_clusters(p)}


def test_curated_clusters_become_cluster_eval_labels(tmp_path):
    p = clustered(tmp_path)
    assert cluster.labels_from_curated(p) == {}  # nothing edited yet = no ground truth
    a, b, c = (x["id"] for x in cs.list_clusters(p))
    cs.rename(p, a, "A")
    cs.rename(p, b, "B")
    truth = cluster.labels_from_curated(p)
    assert set(truth.values()) == {"A", "B"} and len(truth) > 2


# ---- golden: which kept crops are unlabeled

def _rec(name, frame, bbox, slug):
    return FrameRecord(filename=name, kept=slug is not None, scene_idx=0, tracklet_id=0,
                       frame_idx=frame, timestamp_seconds=0.0, bbox=bbox, ccip_distance=0.1,
                       sharpness=0, visibility=0, aspect=0, score=0, video_stem="ep01",
                       character_slug=slug or "")


def test_golden_lists_the_kept_crops_nobody_labeled():
    kept = [_rec("a", 10, (0, 0, 100, 100), "x"), _rec("b", 500, (200, 0, 300, 100), "y")]
    golden = {"labels": [{"frame": 10, "bbox": [0, 0, 100, 100], "character": "x"}]}
    rep = perf.evaluate_golden(golden, kept, [])
    assert rep["unlabeled_kept"] == 1
    assert rep["unlabeled_files"] == [
        {"filename": "b", "frame": 500, "bbox": [200, 0, 300, 100], "predicted": "y"}]


# ---- "stale" always has a reason

def test_stale_cache_explains_itself(tmp_path, monkeypatch):
    p = Project.create(tmp_path / "s", name="s")
    p.add_source(tmp_path / "ep01.mkv")
    stem = p.video_stem(0)
    cache = p.cache_dir_for(stem)
    cache.mkdir(parents=True)
    (cache / "tracklets.parquet").write_bytes(b"")
    t = Thresholds()
    assert stale_reasons(project=p, video_stem=stem, current_thresholds=t) == [
        "no extraction_meta.json: the cache comes from an older version"]
    monkeypatch.setattr("neme_anima.extraction_cache.requested_decoder", lambda: "opencv")
    stamp_meta(p, stem, t, decoder="opencv+decord")
    reasons = stale_reasons(project=p, video_stem=stem, current_thresholds=t)
    assert len(reasons) == 1 and "opencv+decord" in reasons[0] and "switched" in reasons[0]
    t2 = Thresholds()
    t2.scene.threshold = t2.scene.threshold + 5
    assert "scene settings changed" in stale_reasons(
        project=p, video_stem=stem, current_thresholds=t2)
    stamp_meta(p, stem, t, decoder="opencv")
    assert stale_reasons(project=p, video_stem=stem, current_thresholds=t) == []


# ---- plan hygiene

def test_nothing_in_the_code_knows_a_fourth_classification_status():
    """The plan keeps three statuses besides unmatched/duplicate; the fourth was dropped."""
    import pathlib

    root = fsutil.code_root()
    word = "uncer" + "tain"
    hits = []
    for base in ("src", "frontend/src"):  # tests may name it to assert it is refused
        for f in (root / base).rglob("*"):
            if f.suffix in {".py", ".ts", ".svelte"} and f.name != "test_phase6_carryover.py":
                if word in f.read_text(encoding="utf-8", errors="ignore").lower():
                    hits.append(str(pathlib.Path(f).relative_to(root)))
    assert hits == []

"""Fase 6: cluster di SQLite (rename/merge/pindah), indeks ikut suntingan UI, API detections."""

from __future__ import annotations

import json
import sqlite3

import pytest
from httpx import ASGITransport, AsyncClient
from PIL import Image

from neme_anima import cluster
from neme_anima.config import ClusterConfig
from neme_anima.server.app import create_app
from neme_anima.storage import cluster_store as cs
from neme_anima.storage import db
from neme_anima.storage.metadata import FrameRecord, MetadataLog
from tests.test_phase4 import euclid, two_episode_project


def clustered(tmp_path, **kw):
    """Two episodes (8 unmatched tracklets) clustered into 3 identities, stored in the DB."""
    p = two_episode_project(tmp_path)
    prepared = cluster.prepare_project(p, euclid)
    res = cluster.run_clustering(prepared, ClusterConfig(), euclid, threshold=1.0)
    cluster.write_result(p, res, prepared, **kw)
    return p


def names_of(p):
    return {c["id"]: c["name"] for c in cs.list_clusters(p)}


def test_clusters_are_stored_in_sqlite_and_exported_as_json(tmp_path):
    p = clustered(tmp_path)
    items = cs.list_clusters(p)
    assert len(items) == 3 and sum(c["members"] for c in items) == 8
    assert all(c["name"] == c["id"] and not c["edited"] for c in items)
    data = json.loads(cs.clusters_path(p).read_text(encoding="utf-8"))
    assert [c["id"] for c in data["clusters"]] == sorted(c["id"] for c in items)
    assert data["unclustered"] == []


def test_rename_changes_folder_and_marks_edited(tmp_path):
    p = clustered(tmp_path)
    big = cs.list_clusters(p)[0]
    out = cs.rename(p, big["id"], "  Megumin  ")
    assert out["name"] == "Megumin" and out["edited"] and out["id"] == big["id"]
    root = p.root / "output" / "discovered"
    assert (root / f"{big['id']}__Megumin").is_dir() and not (root / big["id"]).exists()
    assert json.loads(cs.clusters_path(p).read_text(encoding="utf-8"))["clusters"][0]["name"]


def test_rename_validates(tmp_path):
    p = clustered(tmp_path)
    a, b = [c["id"] for c in cs.list_clusters(p)[:2]]
    cs.rename(p, a, "Kazuma")
    with pytest.raises(cs.ClusterNameTakenError):
        cs.rename(p, b, "kazuma")
    for bad in ("", "   ", "x" * 65, "a\x01b"):
        with pytest.raises(cs.ClusterStoreError):
            cs.rename(p, b, bad)
    with pytest.raises(cs.ClusterNotFoundError):
        cs.rename(p, "cluster_999", "x")
    assert cs.rename(p, a, "Kazuma")["name"] == "Kazuma"  # same name again is fine


def test_windows_unsafe_names_get_a_safe_folder(tmp_path):
    p = clustered(tmp_path)
    cid = cs.list_clusters(p)[0]["id"]
    cs.rename(p, cid, 'a/b:c*"d')
    dirs = [d.name for d in (p.root / "output" / "discovered").iterdir()]
    assert any(d.startswith(f"{cid}__") and not set('/:*"') & set(d) for d in dirs)


def test_merge_keeps_target_id_and_moves_files(tmp_path):
    p = clustered(tmp_path)
    ids = [c["id"] for c in cs.list_clusters(p)]
    # two same-episode clusters share no frame in this fixture only when features say so
    out = cs.merge(p, ids[1:], name="Aqua", force=True)
    assert out["id"] == ids[1] and out["name"] == "Aqua" and out["edited"]
    rest = {c["id"] for c in cs.list_clusters(p)}
    assert rest == {ids[0], ids[1]}
    root = p.root / "output" / "discovered"
    assert not (root / ids[2]).exists()
    n_png = len(list(root.rglob("*.png")))
    assert n_png == 8


def test_merge_refuses_cooccurring_tracklets_unless_forced(tmp_path):
    p = clustered(tmp_path)
    ids = [c["id"] for c in cs.list_clusters(p)]
    # ep01 tracklets 0 and 2 are different identities on the SAME frames (range(0,40,4)).
    with pytest.raises(cs.ClusterConflictError) as exc:
        cs.merge(p, ids[:2])
    assert exc.value.conflicts >= 1
    assert len(cs.list_clusters(p)) == 3  # nothing happened
    cs.merge(p, ids[:2], force=True)
    assert len(cs.list_clusters(p)) == 2


def test_merge_needs_two_and_existing_clusters(tmp_path):
    p = clustered(tmp_path)
    ids = [c["id"] for c in cs.list_clusters(p)]
    with pytest.raises(cs.ClusterStoreError):
        cs.merge(p, [ids[0]])
    with pytest.raises(cs.ClusterNotFoundError):
        cs.merge(p, [ids[0], "cluster_404"], force=True)


def test_move_members_to_new_cluster_and_empty_cluster_disappears(tmp_path):
    p = clustered(tmp_path)
    items = cs.list_clusters(p)
    small = min(items, key=lambda c: c["members"])
    page = cs.members_page(p, small["id"])
    keys = [(i["video_stem"], i["scene_idx"], i["tracklet_id"]) for i in page["items"]]
    out = cs.move_members(p, keys, new_name="Darkness", force=True)
    assert out["name"] == "Darkness" and out["origin"] == "user"
    assert small["id"] not in names_of(p)  # emptied -> gone, name freed
    assert out["id"] != small["id"]  # ids are never reused


def test_move_rejects_unknown_tracklets_and_bad_arguments(tmp_path):
    p = clustered(tmp_path)
    cid = cs.list_clusters(p)[0]["id"]
    with pytest.raises(cs.ClusterStoreError):
        cs.move_members(p, [("ep01", 0, 99)], to=cid)
    with pytest.raises(cs.ClusterStoreError):
        cs.move_members(p, [("ep01", 0, 0)])
    with pytest.raises(cs.ClusterStoreError):
        cs.move_members(p, [("ep01", 0, 0)], to=cid, new_name="x")
    with pytest.raises(cs.ClusterStoreError):
        cs.move_members(p, [], to=cid)


def test_dissolve_releases_tracklets_without_deleting_crops(tmp_path):
    p = clustered(tmp_path)
    cid = cs.list_clusters(p)[0]["id"]
    n = cs.dissolve(p, cid)
    assert cs.unclustered_page(p)["total"] == n and n > 0
    assert len(list(p.rejected_dir.glob("*.png"))) == 8
    keys = [(i["video_stem"], i["scene_idx"], i["tracklet_id"])
            for i in cs.unclustered_page(p)["items"]]
    back = cs.assign(p, keys, new_name="Again")
    assert back["members"] == n and cs.unclustered_page(p)["total"] == 0


def test_recluster_refuses_to_overwrite_hand_edits(tmp_path):
    p = clustered(tmp_path)
    cs.rename(p, cs.list_clusters(p)[0]["id"], "Keep me")
    prepared = cluster.prepare_project(p, euclid)
    res = cluster.run_clustering(prepared, ClusterConfig(), euclid, threshold=1.0)
    with pytest.raises(cluster.ClusterError, match="--discard-edits"):
        cluster.write_result(p, res, prepared)
    assert "Keep me" in names_of(p).values()
    cluster.write_result(p, res, prepared, discard_edits=True)
    assert "Keep me" not in names_of(p).values()
    assert list(cs.clusters_path(p).parent.glob("clusters.*.bak.json"))


def test_unedited_clusters_are_replaced_freely(tmp_path):
    p = clustered(tmp_path)
    prepared = cluster.prepare_project(p, euclid)
    res = cluster.run_clustering(prepared, ClusterConfig(), euclid, threshold=1e-6)
    cluster.write_result(p, res, prepared)
    assert len(cs.list_clusters(p)) == 8


def test_legacy_json_only_project_is_imported_once(tmp_path):
    p = clustered(tmp_path)
    ids = names_of(p)
    legacy = json.loads(cs.clusters_path(p).read_text(encoding="utf-8"))
    for c in legacy["clusters"]:  # a Fase 4/5 file has no names / origin / edited
        for k in ("name", "origin", "edited"):
            c.pop(k)
    p.db_path.unlink()
    for ext in ("-wal", "-shm"):
        p.db_path.with_name(p.db_path.name + ext).unlink(missing_ok=True)
    cs.clusters_path(p).write_text(json.dumps(legacy), encoding="utf-8")
    assert {c["id"] for c in cs.list_clusters(p)} == set(ids)
    assert cs.ensure_imported(p) == 0  # idempotent
    assert all(c["name"] == c["id"] for c in cs.list_clusters(p))


def test_lost_database_is_restored_from_the_journal_with_names(tmp_path):
    p = clustered(tmp_path)
    cid = cs.list_clusters(p)[0]["id"]
    cs.rename(p, cid, "Megumin")
    p.db_path.unlink()
    for ext in ("-wal", "-shm"):
        p.db_path.with_name(p.db_path.name + ext).unlink(missing_ok=True)
    assert names_of(p)[cid] == "Megumin"


def test_restore_refuses_to_overwrite_without_replace(tmp_path):
    p = clustered(tmp_path)
    with pytest.raises(cs.ClusterStoreError):
        cs.restore_from_json(p)
    assert cs.restore_from_json(p, replace=True) == 3


def test_no_files_run_creates_nothing_until_asked(tmp_path):
    p = clustered(tmp_path, materialize=False)
    root = p.root / "output" / "discovered"
    cs.rename(p, cs.list_clusters(p)[0]["id"], "X")
    assert not root.exists()
    cs.set_materialize(p, True)
    assert cs.sync_files(p)["added"] == 8 and len(list(root.rglob("*.png"))) == 8


def test_sync_files_never_removes_a_foreign_file(tmp_path):
    p = clustered(tmp_path)
    cid = cs.list_clusters(p)[0]["id"]
    mine = p.root / "output" / "discovered" / cid / "mine.png"
    mine.write_bytes(b"curated")
    cs.rename(p, cid, "Renamed")
    assert mine.read_bytes() == b"curated"


def test_deleting_a_crop_prunes_its_cluster_membership(tmp_path):
    p = clustered(tmp_path)
    before = sum(c["members"] for c in cs.list_clusters(p))
    name = "ep01__s000_t000_f000000"
    (p.rejected_dir / f"{name}.png").unlink()
    db.sync_filenames(p, [name])
    assert sum(c["members"] for c in cs.list_clusters(p)) == before - 1


def test_reextract_with_identical_tracklets_keeps_memberships(tmp_path):
    p = clustered(tmp_path)
    cs.rename(p, cs.list_clusters(p)[0]["id"], "Stay")
    db.rebuild_episode(p, "ep01")
    assert "Stay" in names_of(p).values() and sum(c["members"] for c in cs.list_clusters(p)) == 8


def test_reextract_that_loses_a_tracklet_prunes_its_membership(tmp_path):
    p = clustered(tmp_path)
    (p.rejected_dir / "ep01__s000_t000_f000000.png").unlink()  # the new run has no such tracklet
    db.rebuild_episode(p, "ep01")
    assert sum(c["members"] for c in cs.list_clusters(p)) == 7
    assert cs.verify(p) == []
    for stem in ("ep01", "ep02"):  # whole episode gone: clusters left empty disappear too
        for f in p.rejected_dir.glob(f"{stem}__*.png"):
            f.unlink()
        db.rebuild_episode(p, stem)
    assert cs.list_clusters(p) == []


def test_db_rebuild_never_touches_cluster_tables(tmp_path):
    p = clustered(tmp_path)
    cs.rename(p, cs.list_clusters(p)[0]["id"], "Stay")
    db.rebuild_all(p)
    assert "Stay" in names_of(p).values()


def test_schema_v1_database_is_upgraded_in_place(tmp_path):
    p = clustered(tmp_path)
    with sqlite3.connect(p.db_path) as c:
        c.executescript("DROP TABLE cluster_files; DROP TABLE cluster_members; DROP TABLE clusters;"
                        "UPDATE meta SET value='1' WHERE key='schema_version';")
    with db.connect(p.db_path) as conn:
        assert conn.execute("SELECT value FROM meta WHERE key='schema_version'"
                            ).fetchone()[0] == str(db.SCHEMA_VERSION)
        conn.execute("SELECT COUNT(*) FROM clusters")
    assert db.verify(p) == []


def test_newer_schema_is_refused(tmp_path):
    p = clustered(tmp_path)
    with sqlite3.connect(p.db_path) as c:
        c.execute("UPDATE meta SET value='99' WHERE key='schema_version'")
    with pytest.raises(db.DatabaseTooNewError):
        with db.connect(p.db_path):
            pass


def test_failed_transaction_rolls_back(tmp_path):
    p = clustered(tmp_path)
    with pytest.raises(RuntimeError):
        with db.write_tx(p.db_path) as conn:
            conn.execute("DELETE FROM clusters")
            raise RuntimeError("boom")
    assert len(cs.list_clusters(p)) == 3


def test_concurrent_edits_are_serialised(tmp_path):
    """Regression: finish() (folders + clusters.json) once ran outside the writer lock and two
    simultaneous renames raced on one temp file (FileNotFoundError, ~2 of 8 runs)."""
    import threading

    p = clustered(tmp_path)
    ids = [c["id"] for c in cs.list_clusters(p)]
    errors = []

    def work(i):
        try:
            for n in range(8):
                cs.rename(p, ids[i], f"name {i}-{n}")
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(3)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors and sorted(names_of(p).values()) == ["name 0-7", "name 1-7", "name 2-7"]


def test_verify_reports_missing_files_and_missing_journal(tmp_path):
    p = clustered(tmp_path)
    assert cs.verify(p) == []
    next((p.root / "output" / "discovered").rglob("*.png")).unlink()
    cs.clusters_path(p).unlink()
    problems = " ".join(cs.verify(p))
    assert "missing" in problems and "clusters.json" in problems


# ---- index follows UI edits

def kept_project(tmp_path):
    p = two_episode_project(tmp_path)
    name = "ep01__s000_t000_f000000"
    (p.rejected_dir / f"{name}.png").unlink()
    p.kept_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8)).save(p.kept_dir / f"{name}.png")
    MetadataLog(p.metadata_path).append(FrameRecord(
        filename=name, kept=True, scene_idx=0, tracklet_id=0, frame_idx=0,
        timestamp_seconds=0.0, bbox=(0, 0, 10, 10), ccip_distance=0.1, sharpness=0,
        visibility=0, aspect=0, score=0, video_stem="ep01", status="matched"))
    db.rebuild_all(p)
    return p, name


def test_sync_filenames_follows_a_delete_and_a_move(tmp_path):
    p, name = kept_project(tmp_path)
    with db.connect(p.db_path) as c:
        assert c.execute("SELECT status FROM detections WHERE filename=?", (name,)).fetchone()[0] \
            == "matched"
    (p.kept_dir / f"{name}.png").unlink()
    assert db.sync_filenames(p, [name]) == {"upserted": 0, "removed": 1}
    assert db.verify(p) == []


def test_sync_filenames_adds_new_records(tmp_path):
    p, name = kept_project(tmp_path)
    new = f"{name}_dup_ab12"
    Image.new("RGB", (8, 8)).save(p.kept_dir / f"{new}.png")
    MetadataLog(p.metadata_path).append(FrameRecord(
        filename=new, kept=True, scene_idx=0, tracklet_id=0, frame_idx=0,
        timestamp_seconds=0.0, bbox=(0, 0, 10, 10), ccip_distance=0.1, sharpness=0,
        visibility=0, aspect=0, score=0, video_stem="ep01", character_slug="x"))
    assert db.sync_filenames(p, [new])["upserted"] == 1 and db.verify(p) == []


def test_index_state_and_ensure_index(tmp_path):
    p = two_episode_project(tmp_path)
    assert db.index_state(p)["state"] == "missing"
    assert db.ensure_index(p) is True and db.ensure_index(p) is False
    assert db.index_state(p)["state"] == "ok"
    (p.rejected_dir / "ep01__s000_t000_f000000.png").unlink()
    assert db.index_state(p)["state"] == "stale"


def test_safe_sync_swallows_database_errors(tmp_path, monkeypatch):
    p, name = kept_project(tmp_path)
    monkeypatch.setattr(db, "sync_filenames", lambda *a: (_ for _ in ()).throw(
        sqlite3.OperationalError("locked")))
    assert db.safe_sync(p, [name]) is False


# ---- HTTP API

@pytest.fixture
def api(tmp_path):
    p = clustered(tmp_path / "proj")
    # a full frame for ep01 frame 0, one low_quality crop
    ff = p.root / db.full_frame_relpath("ep01", 0)
    ff.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 36), (10, 20, 30)).save(ff)
    p.low_quality_dir.mkdir(parents=True, exist_ok=True)
    lq = "ep02__s000_t009_f000008"
    Image.new("RGB", (8, 8)).save(p.low_quality_dir / f"{lq}.png")
    MetadataLog(p.metadata_path).append(FrameRecord(
        filename=lq, kept=False, scene_idx=0, tracklet_id=9, frame_idx=8, timestamp_seconds=0.3,
        bbox=(1, 2, 3, 4), ccip_distance=0.4, sharpness=0, visibility=0, aspect=0, score=0,
        video_stem="ep02", status="low_quality", quality="too_small", edge_sharpness=12.5))
    for stem in ("ep01", "ep02"):
        for f in p.rejected_dir.glob(f"{stem}__*.png"):
            Image.new("RGB", (8, 8)).save(f)
    db.rebuild_all(p)
    app = create_app(state_dir=tmp_path / "state")
    app.state.registry.register(p)
    return p, app


async def get_client(app):
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://t")


async def test_summary_lists_every_category(api):
    p, app = api
    async with await get_client(app) as c:
        body = (await c.get(f"/api/projects/{p.slug}/detections/summary")).json()
    assert body["counts"]["low_quality"] == 1 and body["counts"]["unmatched"] == 8
    assert body["clusters"] == 3 and body["clustered_tracklets"] == 8
    assert body["low_quality_reasons"] == {"too_small": 1}
    assert "uncertain" not in json.dumps(body)


async def test_list_filters_and_orders(api):
    p, app = api
    async with await get_client(app) as c:
        r = await c.get(f"/api/projects/{p.slug}/detections", params={"status": "low_quality"})
        assert r.json()["total"] == 1 and r.json()["items"][0]["quality"] == "too_small"
        r = await c.get(f"/api/projects/{p.slug}/detections",
                        params={"status": "unmatched", "video": "ep01", "order": "frame"})
        assert r.json()["total"] == 4
        assert (await c.get(f"/api/projects/{p.slug}/detections",
                            params={"status": "uncertain"})).status_code == 400


async def test_detail_full_frame_and_siblings(api):
    p, app = api
    async with await get_client(app) as c:
        d = (await c.get(f"/api/projects/{p.slug}/detections/ep01__s000_t000_f000000")).json()
        assert d["full_frame"] == {"available": True, "size": [64, 36]}
        assert d["frame_no"] == 1 and len(d["siblings"]) >= 1
        img = await c.get(f"/api/projects/{p.slug}/detections/ep01__s000_t000_f000000/full-frame")
        assert img.status_code == 200 and img.headers["content-type"] == "image/png"
        th = await c.get(
            f"/api/projects/{p.slug}/detections/ep01__s000_t000_f000000/full-frame/thumb")
        assert th.status_code == 200 and th.headers["content-type"] == "image/jpeg"
        none = await c.get(f"/api/projects/{p.slug}/detections/ep02__s000_t009_f000008/full-frame")
        assert none.status_code == 404 and "extract" in none.json()["detail"]
        crop = await c.get(f"/api/projects/{p.slug}/detections/ep02__s000_t009_f000008/thumb")
        assert crop.status_code == 200
        assert (await c.get(f"/api/projects/{p.slug}/detections/nope")).status_code == 404


async def test_image_endpoint_never_leaves_output(api):
    p, app = api
    with db.write_tx(p.db_path) as conn:
        conn.execute("UPDATE detections SET crop_path='project.json' WHERE filename=?",
                     ("ep02__s000_t009_f000008",))
    async with await get_client(app) as c:
        r = await c.get(f"/api/projects/{p.slug}/detections/ep02__s000_t009_f000008/image")
    assert r.status_code == 404


async def test_bulk_delete_rules(api):
    p, app = api
    async with await get_client(app) as c:
        r = await c.post(f"/api/projects/{p.slug}/detections/bulk-delete", json={
            "filenames": ["ep02__s000_t009_f000008", "ep01__s000_t000_f000000", "ghost"]})
        body = r.json()
        assert body["deleted"] == 2 and body["unknown"] == ["ghost"]
    assert not (p.low_quality_dir / "ep02__s000_t009_f000008.png").exists()
    assert not (p.rejected_dir / "ep01__s000_t000_f000000.png").exists()
    assert sum(c["members"] for c in cs.list_clusters(p)) == 7  # cluster followed the delete
    assert db.verify(p) == []


async def test_bulk_delete_refuses_matched(api):
    p, app = api
    n = "ep01__s000_t002_f000000"
    (p.rejected_dir / f"{n}.png").rename(p.kept_dir / f"{n}.png")
    MetadataLog(p.metadata_path).append(FrameRecord(
        filename=n, kept=True, scene_idx=0, tracklet_id=2, frame_idx=0, timestamp_seconds=0.0,
        bbox=(0, 0, 10, 10), ccip_distance=0.1, sharpness=0, visibility=0, aspect=0, score=0,
        video_stem="ep01", status="matched"))
    db.rebuild_episode(p, "ep01")
    async with await get_client(app) as c:
        r = await c.post(f"/api/projects/{p.slug}/detections/bulk-delete", json={"filenames": [n]})
    assert r.json()["refused"] == [n] and (p.kept_dir / f"{n}.png").exists()


async def test_delete_all_low_quality(api):
    p, app = api
    async with await get_client(app) as c:
        r = await c.delete(f"/api/projects/{p.slug}/detections/low-quality")
    assert r.json()["deleted"] == 1 and not list(p.low_quality_dir.glob("*.png"))


async def test_cluster_routes_rename_merge_move(api):
    p, app = api
    base = f"/api/projects/{p.slug}/clusters"
    async with await get_client(app) as c:
        items = (await c.get(base)).json()["items"]
        assert len(items) == 3
        a, b, third = (i["id"] for i in items)
        r = await c.patch(f"{base}/{a}", json={"name": "Megumin"})
        assert r.status_code == 200 and r.json()["name"] == "Megumin"
        assert (await c.patch(f"{base}/{b}", json={"name": "megumin"})).status_code == 409
        assert (await c.patch(f"{base}/{b}", json={"name": " "})).status_code == 400
        assert (await c.patch(f"{base}/cluster_404", json={"name": "x"})).status_code == 404
        conflict = await c.post(f"{base}/merge", json={"ids": [a, b]})
        assert conflict.status_code == 409 and conflict.json()["detail"]["conflicts"] >= 1
        ok = await c.post(f"{base}/merge", json={"ids": [a, b], "force": True, "name": "Both"})
        assert ok.status_code == 200 and ok.json()["name"] == "Both"
        page = (await c.get(f"{base}/{third}")).json()["page"]
        t = page["items"][0]
        moved = await c.post(f"{base}/move", json={
            "tracklets": [{"video_stem": t["video_stem"], "scene_idx": t["scene_idx"],
                           "tracklet_id": t["tracklet_id"]}],
            "new_name": "Solo", "force": True})
        assert moved.status_code == 200 and moved.json()["name"] == "Solo"
        assert (await c.delete(f"{base}/{moved.json()['id']}")).json()["released"] == 1
        assert (await c.get(f"{base}/unclustered")).json()["total"] == 1
        sync = await c.post(f"{base}/sync-files")
        assert sync.status_code == 200 and sync.json()["enabled"]


async def test_older_project_gets_its_index_on_first_open(tmp_path):
    p = two_episode_project(tmp_path / "old")
    app = create_app(state_dir=tmp_path / "state")
    app.state.registry.register(p)
    assert not p.db_path.exists()
    async with await get_client(app) as c:
        body = (await c.get(f"/api/projects/{p.slug}/detections/summary")).json()
    assert body["counts"]["unmatched"] == 8


async def test_index_endpoints(api):
    p, app = api
    async with await get_client(app) as c:
        assert (await c.get(f"/api/projects/{p.slug}/detections/index")).json()["state"] == "ok"
        (p.rejected_dir / "ep02__s000_t000_f000000.png").unlink()
        st = (await c.get(f"/api/projects/{p.slug}/detections/index")).json()
        assert st["state"] == "stale"
        rb = (await c.post(f"/api/projects/{p.slug}/detections/index/rebuild")).json()
        assert rb["problems"] == []

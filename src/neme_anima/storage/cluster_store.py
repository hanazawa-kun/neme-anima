"""Cluster storage in SQLite (Fase 6): the authoritative home of discovered clusters.

``project cluster`` proposes clusters (``replace_auto``); a person curates them in the UI
(rename, merge, move tracklets). Both write the same tables, in one transaction each.

Why this is safe to depend on:

* **No silent loss of curation.** ``replace_auto`` refuses while a person-edited cluster
  exists (``ClusterEditedError``) unless the caller says to discard the edits, and then
  writes a ``clusters.<time>.bak.json`` first.
* **Survives a lost database.** Every mutation re-exports ``database/clusters.json``
  (names, members, the files we created); ``restore_from_json`` reads it back. A project
  made by Fase 4/5 (JSON only, no cluster tables) is imported automatically on first use.
* **Folders are a view.** ``output/discovered/<cluster>/<episode>/`` holds hardlinks that
  ``sync_files`` makes match the tables. Only files recorded in ``cluster_files`` are ever
  removed, so a file a person put there is never touched.
* **Ids are stable.** ``cluster_001`` keeps its id when renamed or when it absorbs another
  cluster; ids are never reused (``meta.cluster_seq``). Folder = id, or ``<id>__<name>``.
"""

from __future__ import annotations

import functools
import json
import logging
import os
import shutil
import sqlite3
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from neme_anima.fsutil import safe_filename, safe_unlink, write_text_atomic
from neme_anima.storage import db
from neme_anima.storage.features import FeatureStoreError, read_episode_features
from neme_anima.storage.project import Project

log = logging.getLogger("neme_anima.cluster_store")

JSON_VERSION = 1  # additive keys only (names, origin, edited); readers ignore unknown keys
MAX_NAME = 64
Key = tuple[str, int, int]  # (video_stem, scene_idx, tracklet_id)


class ClusterStoreError(ValueError):
    """Bad request (empty/duplicate name, unknown cluster, ...); ``str(e)`` says why."""


class ClusterNotFoundError(ClusterStoreError):
    pass


class ClusterNameTakenError(ClusterStoreError):
    pass


class ClusterEditedError(ClusterStoreError):
    """A person edited clusters; re-clustering would overwrite that work."""


class ClusterConflictError(ClusterStoreError):
    """Merging/moving would put two tracklets of one frame into the same cluster."""

    def __init__(self, message: str, conflicts: int):
        super().__init__(message)
        self.conflicts = conflicts


# ---------------------------------------------------------------- naming helpers

def clusters_path(project: Project) -> Path:
    return project.root / "database" / "clusters.json"


def cluster_name(index: int) -> str:
    return f"cluster_{index + 1:03d}"


def cluster_id_for(number: int) -> str:
    return f"cluster_{number:03d}"


def episode_dirs(project: Project, stems: list[str]) -> dict[str, str]:
    """``EP003`` when the episode number is unique among ``stems``, else ``V<source position>``."""
    numbers = {s: db.parse_episode_number(s) for s in stems}
    counts: dict[int, int] = defaultdict(int)
    for n in numbers.values():
        if n is not None:
            counts[n] += 1
    positions = {project.video_stem(i): i for i in range(len(project.sources) - 1, -1, -1)}
    out: dict[str, str] = {}
    for s in stems:
        n = numbers[s]
        if n is not None and counts[n] == 1:
            out[s] = f"EP{n:03d}"
        else:
            out[s] = f"V{positions.get(s, 0) + 1:03d}"
    return out


def normalize_name(raw: str) -> str:
    name = " ".join((raw or "").split())
    if not name:
        raise ClusterStoreError("cluster name must not be empty")
    if len(name) > MAX_NAME:
        raise ClusterStoreError(f"cluster name is longer than {MAX_NAME} characters")
    if any(ord(c) < 32 for c in name):
        raise ClusterStoreError("cluster name must not contain control characters")
    return name


def folder_name(cluster_id: str, name: str) -> str:
    if name == cluster_id:
        return cluster_id
    return f"{cluster_id}__{safe_filename(name, default='cluster')[:48]}"


def _now() -> str:
    return datetime.now(UTC).isoformat()


# ---------------------------------------------------------------- run metadata

def _meta_get(conn: sqlite3.Connection, key: str, default: str | None = None) -> str | None:
    row = conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return row[0] if row else default


def _meta_set(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute("INSERT INTO meta(key, value) VALUES(?, ?) "
                 "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, value))


def _next_seq(conn: sqlite3.Connection) -> int:
    seq = int(_meta_get(conn, "cluster_seq", "0") or 0) + 1
    _meta_set(conn, "cluster_seq", str(seq))
    return seq


def _run_meta(conn: sqlite3.Connection) -> dict:
    try:
        return json.loads(_meta_get(conn, "cluster_run", "{}") or "{}")
    except ValueError:
        return {}


# ---------------------------------------------------------------- reading

def has_clusters(project: Project) -> bool:
    if not project.db_path.is_file():
        return False
    with db.connect(project.db_path) as conn:
        return conn.execute("SELECT 1 FROM clusters LIMIT 1").fetchone() is not None


def edited_count(project: Project) -> int:
    if not project.db_path.is_file():
        return 0
    with db.connect(project.db_path) as conn:
        return int(conn.execute("SELECT COUNT(*) FROM clusters WHERE edited=1").fetchone()[0])


_MEMBER_JOIN = (
    "cluster_members m JOIN detections d ON d.video_stem=m.video_stem "
    "AND d.scene_idx=m.scene_idx AND d.tracklet_id=m.tracklet_id AND d.status='unmatched'")


def list_clusters(project: Project) -> list[dict]:
    """Every cluster, largest first, with the crop to show as its cover."""
    ensure_imported(project)
    with db.connect(project.db_path) as conn:
        rows = conn.execute(
            "SELECT c.cluster_id, c.name, c.origin, c.edited, "
            "COUNT(m.tracklet_id) AS members, COUNT(DISTINCT m.video_stem) AS episodes, "
            "(SELECT MIN(d.filename) FROM " + _MEMBER_JOIN + " "
            " WHERE m.cluster_id=c.cluster_id) AS cover "
            "FROM clusters c LEFT JOIN cluster_members m ON m.cluster_id=c.cluster_id "
            "GROUP BY c.cluster_id ORDER BY members DESC, c.cluster_id").fetchall()
    return [{"id": r["cluster_id"], "name": r["name"], "origin": r["origin"],
             "edited": bool(r["edited"]), "members": r["members"], "episodes": r["episodes"],
             "cover": r["cover"]} for r in rows]


def get_cluster(project: Project, cluster_id: str) -> dict:
    for c in list_clusters(project):
        if c["id"] == cluster_id:
            return c
    raise ClusterNotFoundError(f"unknown cluster: {cluster_id}")


_DET_COLUMNS = (
    "d.filename, d.video_stem, d.scene_idx, d.tracklet_id, d.status, d.character_slug, "
    "d.edge_sharpness, d.quality, f.frame_no, f.timestamp_s, f.full_frame_path")


def _detection_dict(r: sqlite3.Row) -> dict:
    return {"filename": r["filename"], "video_stem": r["video_stem"],
            "scene_idx": r["scene_idx"], "tracklet_id": r["tracklet_id"],
            "status": r["status"], "character_slug": r["character_slug"],
            "edge_sharpness": r["edge_sharpness"], "quality": r["quality"],
            "frame_no": r["frame_no"], "timestamp_seconds": r["timestamp_s"],
            "has_full_frame": bool(r["full_frame_path"])}


def members_page(project: Project, cluster_id: str, offset: int = 0, limit: int = 200) -> dict:
    get_cluster(project, cluster_id)
    with db.connect(project.db_path) as conn:
        total = conn.execute("SELECT COUNT(*) FROM cluster_members WHERE cluster_id=?",
                             (cluster_id,)).fetchone()[0]
        rows = conn.execute(
            f"SELECT {_DET_COLUMNS} FROM " + _MEMBER_JOIN +
            " JOIN frames f ON f.frame_uid=d.frame_uid WHERE m.cluster_id=? "
            "ORDER BY d.video_stem, d.scene_idx, d.tracklet_id LIMIT ? OFFSET ?",
            (cluster_id, limit, offset)).fetchall()
    return {"total": total, "items": [_detection_dict(r) for r in rows]}


def unclustered_page(project: Project, offset: int = 0, limit: int = 200) -> dict:
    """Unmatched crops whose tracklet belongs to no cluster (never clustered, or too few)."""
    ensure_imported(project)
    where = ("FROM detections d JOIN frames f ON f.frame_uid=d.frame_uid "
             "WHERE d.status='unmatched' AND NOT EXISTS (SELECT 1 FROM cluster_members m "
             "WHERE m.video_stem=d.video_stem AND m.scene_idx=d.scene_idx "
             "AND m.tracklet_id=d.tracklet_id)")
    with db.connect(project.db_path) as conn:
        total = conn.execute("SELECT COUNT(*) " + where).fetchone()[0]
        rows = conn.execute(
            f"SELECT {_DET_COLUMNS} " + where +
            " ORDER BY d.video_stem, d.scene_idx, d.tracklet_id LIMIT ? OFFSET ?",
            (limit, offset)).fetchall()
    return {"total": total, "items": [_detection_dict(r) for r in rows]}


# ---------------------------------------------------------------- undo history

HISTORY_LIMIT = 20


def history_dir(project: Project) -> Path:
    return project.root / "database" / "cluster_history"


def _history(project: Project) -> list[Path]:
    return sorted(history_dir(project).glob("*.json"))


def _content(data: dict) -> list:
    return [(c["id"], c["name"], c["edited"],
             [(t["stem"], t["scene"], t["id"]) for t in c["tracklets"]]) for c in data["clusters"]]


def _undoable(label: str):
    """Snapshot the tables before a mutation; keep it only if something changed."""
    def wrap(fn):
        @functools.wraps(fn)
        def inner(project: Project, *args, **kwargs):
            db.ensure_index(project)
            with db.exclusive(project.db_path):
                before = _export(project)
                result = fn(project, *args, **kwargs)
                if _content(before) != _content(_export(project)):
                    files = _history(project)
                    seq = int(files[-1].stem) + 1 if files else 1
                    history_dir(project).mkdir(parents=True, exist_ok=True)
                    write_text_atomic(history_dir(project) / f"{seq:06d}.json",
                                      json.dumps({"label": label, "at": _now(), "state": before}))
                    for old in _history(project)[:-HISTORY_LIMIT]:
                        safe_unlink(old)
                return result
        return inner
    return wrap


def undo_info(project: Project) -> dict | None:
    files = _history(project)
    if not files:
        return None
    entry = json.loads(files[-1].read_text(encoding="utf-8"))
    return {"label": entry["label"], "at": entry["at"], "steps": len(files)}


def undo(project: Project) -> dict:
    """Put clusters back as they were before the last change.

    Restores grouping and names only; deleted crop files do not come back. A member
    whose crop changed since (episode re-extracted) is dropped, never re-mapped.
    """
    db.ensure_index(project)
    with db.exclusive(project.db_path):
        files = _history(project)
        if not files:
            raise ClusterStoreError("nothing to undo")
        entry = json.loads(files[-1].read_text(encoding="utf-8"))
        state = entry["state"]
        dropped = 0
        with db.write_tx(project.db_path) as conn:
            crops = {(r[0], r[1], r[2]): r[3] for r in conn.execute(
                "SELECT video_stem, scene_idx, tracklet_id, crop_path FROM detections "
                "WHERE status='unmatched'")}
            for cluster in state["clusters"]:
                keep = [t for t in cluster["tracklets"]
                        if t["crop"] and crops.get((t["stem"], t["scene"], t["id"])) == t["crop"]]
                dropped += len(cluster["tracklets"]) - len(keep)
                cluster["tracklets"] = keep
            # The folder bookkeeping must describe what is on disk NOW, and ids stay unused.
            state["materialized"] = [r[0] for r in conn.execute("SELECT path FROM cluster_files")]
            state["materialize"] = _meta_get(conn, "cluster_materialize", "1") == "1"
            seq = int(_meta_get(conn, "cluster_seq", "0") or 0)
            conn.execute("DELETE FROM clusters")
            _import(conn, state)
            _meta_set(conn, "cluster_seq", str(max(seq, int(_meta_get(conn, "cluster_seq", "0")))))
            db.prune_cluster_members(conn)
        finish(project)
        safe_unlink(files[-1])
        with db.connect(project.db_path) as conn:
            n = conn.execute("SELECT COUNT(*) FROM clusters").fetchone()[0]
    return {"label": entry["label"], "clusters": n, "dropped": dropped}


# ---------------------------------------------------------------- writing

def _insert_cluster(conn: sqlite3.Connection, cid: str, name: str, *, origin: str,
                    edited: bool) -> None:
    now = _now()
    conn.execute("INSERT INTO clusters VALUES (?,?,?,?,?,?)",
                 (cid, name, origin, int(edited), now, now))


def _name_taken(conn: sqlite3.Connection, name: str, *, except_id: str | None = None) -> bool:
    for cid, existing in conn.execute("SELECT cluster_id, name FROM clusters"):
        if cid != except_id and existing.casefold() == name.casefold():
            return True
    return False


def _require(conn: sqlite3.Connection, cid: str) -> sqlite3.Row:
    row = conn.execute("SELECT * FROM clusters WHERE cluster_id=?", (cid,)).fetchone()
    if row is None:
        raise ClusterNotFoundError(f"unknown cluster: {cid}")
    return row


def _drop_empty(conn: sqlite3.Connection) -> list[str]:
    ids = [r[0] for r in conn.execute(
        "SELECT cluster_id FROM clusters WHERE NOT EXISTS "
        "(SELECT 1 FROM cluster_members m WHERE m.cluster_id=clusters.cluster_id)")]
    for cid in ids:
        conn.execute("DELETE FROM clusters WHERE cluster_id=?", (cid,))
    return ids


@_undoable("clustering run")
def replace_auto(
    project: Project, clusters: list[list[Key]], run: dict, *, materialize: bool,
    discard_edits: bool = False,
) -> None:
    """Store a fresh automatic clustering (one transaction).

    Raises :class:`ClusterEditedError` when a person already edited clusters, unless
    ``discard_edits``; then the old state is written to ``clusters.<time>.bak.json`` first.
    """
    ensure_imported(project)
    edited = edited_count(project)
    if edited and not discard_edits:
        raise ClusterEditedError(
            f"{edited} cluster(s) were renamed/merged by hand; clustering again would replace "
            "them. Pass --discard-edits to throw that work away (a backup is written first)")
    if edited and has_clusters(project):
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        backup = clusters_path(project).with_name(f"clusters.{stamp}.bak.json")
        write_text_atomic(backup, json.dumps(_export(project), indent=1))
        log.warning("discarding %d edited cluster(s); backup: %s", edited, backup)
    with db.write_tx(project.db_path) as conn:
        conn.execute("DELETE FROM clusters")  # cascades to cluster_members
        _meta_set(conn, "cluster_seq", "0")
        for members in clusters:
            cid = cluster_id_for(_next_seq(conn))
            _insert_cluster(conn, cid, cid, origin="auto", edited=False)
            conn.executemany(
                "INSERT OR REPLACE INTO cluster_members VALUES (?,?,?,?)",
                [(s, sc, t, cid) for s, sc, t in members])
        _meta_set(conn, "cluster_run", json.dumps(run))
        _meta_set(conn, "cluster_materialize", "1" if materialize else "0")


@_undoable("rename")
def rename(project: Project, cluster_id: str, new_name: str) -> dict:
    name = normalize_name(new_name)
    with db.write_tx(project.db_path) as conn:
        row = _require(conn, cluster_id)
        if _name_taken(conn, name, except_id=cluster_id):
            raise ClusterNameTakenError(f"another cluster is already named {name!r}")
        if row["name"] != name:
            conn.execute("UPDATE clusters SET name=?, edited=1, updated_at=? WHERE cluster_id=?",
                         (name, _now(), cluster_id))
    finish(project)
    return get_cluster(project, cluster_id)


def _keys_of(conn: sqlite3.Connection, cluster_id: str) -> list[Key]:
    return [(r[0], r[1], r[2]) for r in conn.execute(
        "SELECT video_stem, scene_idx, tracklet_id FROM cluster_members WHERE cluster_id=?",
        (cluster_id,))]


def cannot_link_conflicts(project: Project, a: list[Key], b: list[Key]) -> int | None:
    """Pairs (one tracklet from ``a``, one from ``b``) that share a frame. Two people on the
    same frame are two identities, so such a pair argues against merging. ``None`` = the
    feature files needed to know are missing."""
    frames: dict[Key, set[int]] = {}
    for stem in {k[0] for k in a} | {k[0] for k in b}:
        try:
            ef = read_episode_features(project, stem)
        except FeatureStoreError:
            return None
        if ef is None:
            return None
        for scene, tid, fr, _samples, _start, _count in ef.tracklets:
            frames[(stem, scene, tid)] = set(fr)
    count = 0
    for ka in a:
        fa = frames.get(ka)
        if not fa:
            continue
        for kb in b:
            if ka[0] == kb[0] and fa & frames.get(kb, set()):
                count += 1
    return count


@_undoable("merge")
def merge(
    project: Project, ids: list[str], *, name: str | None = None, force: bool = False,
) -> dict:
    """Fold ``ids[1:]`` into ``ids[0]`` (the surviving id). Co-occurring tracklets make it
    refuse (:class:`ClusterConflictError`) unless ``force``."""
    ids = list(dict.fromkeys(ids))
    if len(ids) < 2:
        raise ClusterStoreError("pick at least two clusters to merge")
    target, others = ids[0], ids[1:]
    new_name = normalize_name(name) if name is not None else None
    with db.connect(project.db_path) as conn:
        for cid in ids:
            _require(conn, cid)
        target_keys = _keys_of(conn, target)
        other_keys = [k for cid in others for k in _keys_of(conn, cid)]
    conflicts = cannot_link_conflicts(project, target_keys, other_keys)
    if conflicts and not force:
        raise ClusterConflictError(
            f"{conflicts} tracklet pair(s) in these clusters appear in the same frame, so they "
            "are different people; merge anyway only if one cluster is a duplicate", conflicts)
    with db.write_tx(project.db_path) as conn:
        for cid in ids:
            _require(conn, cid)
        for cid in others:
            conn.execute("UPDATE cluster_members SET cluster_id=? WHERE cluster_id=?",
                         (target, cid))
            conn.execute("DELETE FROM clusters WHERE cluster_id=?", (cid,))
        if new_name is not None:
            if _name_taken(conn, new_name, except_id=target):
                raise ClusterNameTakenError(f"another cluster is already named {new_name!r}")
            conn.execute("UPDATE clusters SET name=? WHERE cluster_id=?", (new_name, target))
        conn.execute("UPDATE clusters SET edited=1, updated_at=? WHERE cluster_id=?",
                     (_now(), target))
    finish(project)
    return get_cluster(project, target)


@_undoable("move")
def move_members(
    project: Project, keys: list[Key], *, to: str | None = None, new_name: str | None = None,
    force: bool = False,
) -> dict:
    """Move tracklets into cluster ``to`` or into a new cluster called ``new_name``."""
    if (to is None) == (new_name is None):
        raise ClusterStoreError("give exactly one of `to` (existing cluster) or `new_name`")
    keys = list(dict.fromkeys(tuple(k) for k in keys))
    if not keys:
        raise ClusterStoreError("no tracklets given")
    name = normalize_name(new_name) if new_name is not None else None
    if to is not None:
        with db.connect(project.db_path) as conn:
            _require(conn, to)
            dest_keys = [k for k in _keys_of(conn, to) if k not in set(keys)]
        conflicts = cannot_link_conflicts(project, keys, dest_keys)
        if conflicts and not force:
            raise ClusterConflictError(
                f"{conflicts} of these tracklets appear in the same frame as a tracklet already "
                "in the destination, so they are different people", conflicts)
    with db.write_tx(project.db_path) as conn:
        if to is None:
            if _name_taken(conn, name):
                raise ClusterNameTakenError(f"another cluster is already named {name!r}")
            dest = cluster_id_for(_next_seq(conn))
            _insert_cluster(conn, dest, name, origin="user", edited=True)
        else:
            dest = to
            _require(conn, dest)
        known = {(r[0], r[1], r[2]) for r in conn.execute(
            "SELECT video_stem, scene_idx, tracklet_id FROM cluster_members")}
        unknown = [k for k in keys if k not in known]
        if unknown:
            raise ClusterStoreError(
                f"{len(unknown)} tracklet(s) are not members of any cluster "
                f"(first: {unknown[0]}); unclustered ones are added with `assign`")
        for stem, scene, tid in keys:
            conn.execute("UPDATE cluster_members SET cluster_id=? WHERE video_stem=? "
                         "AND scene_idx=? AND tracklet_id=?", (dest, stem, scene, tid))
        conn.execute("UPDATE clusters SET edited=1, updated_at=? WHERE cluster_id=?",
                     (_now(), dest))
        _drop_empty(conn)
    finish(project)
    return get_cluster(project, dest)


@_undoable("assign")
def assign(
    project: Project, keys: list[Key], *, to: str | None = None, new_name: str | None = None,
) -> dict:
    """Put tracklets that are in no cluster into ``to`` (or a new cluster)."""
    if (to is None) == (new_name is None):
        raise ClusterStoreError("give exactly one of `to` (existing cluster) or `new_name`")
    keys = list(dict.fromkeys(tuple(k) for k in keys))
    if not keys:
        raise ClusterStoreError("no tracklets given")
    name = normalize_name(new_name) if new_name is not None else None
    with db.write_tx(project.db_path) as conn:
        if to is None:
            if _name_taken(conn, name):
                raise ClusterNameTakenError(f"another cluster is already named {name!r}")
            dest = cluster_id_for(_next_seq(conn))
            _insert_cluster(conn, dest, name, origin="user", edited=True)
        else:
            dest = to
            _require(conn, dest)
        for stem, scene, tid in keys:
            ok = conn.execute(
                "SELECT 1 FROM detections WHERE video_stem=? AND scene_idx=? AND tracklet_id=? "
                "AND status='unmatched'", (stem, scene, tid)).fetchone()
            if ok is None:
                raise ClusterStoreError(f"{(stem, scene, tid)} is not an unmatched tracklet")
            conn.execute("INSERT OR REPLACE INTO cluster_members VALUES (?,?,?,?)",
                         (stem, scene, tid, dest))
        conn.execute("UPDATE clusters SET edited=1, updated_at=? WHERE cluster_id=?",
                     (_now(), dest))
        _drop_empty(conn)
    finish(project)
    return get_cluster(project, dest)


@_undoable("dissolve")
def dissolve(project: Project, cluster_id: str) -> int:
    """Delete a cluster; its tracklets become unclustered (nothing else is deleted)."""
    with db.write_tx(project.db_path) as conn:
        _require(conn, cluster_id)
        n = conn.execute("SELECT COUNT(*) FROM cluster_members WHERE cluster_id=?",
                         (cluster_id,)).fetchone()[0]
        conn.execute("DELETE FROM clusters WHERE cluster_id=?", (cluster_id,))
    finish(project)
    return int(n)


def finish(project: Project) -> None:
    """After a change: drop empty clusters, update the folders, rewrite the JSON journal."""
    with db.exclusive(project.db_path):  # folders + journal must not interleave with another edit
        with db.write_tx(project.db_path) as conn:
            _drop_empty(conn)
        try:
            sync_files(project)
        except OSError as exc:  # the tables are right; `project cluster-sync` redoes the folders
            log.warning("cluster folders not updated (%s); run `project cluster-sync`", exc)
        export_json(project)


# ---------------------------------------------------------------- folders (a view)

def set_materialize(project: Project, enabled: bool) -> None:
    """Whether ``output/discovered`` is kept in step with the clusters (off after a
    ``--no-files`` run until a person asks for the folders)."""
    ensure_imported(project)
    with db.write_tx(project.db_path) as conn:
        _meta_set(conn, "cluster_materialize", "1" if enabled else "0")


def _link_or_copy(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def sync_files(project: Project, *, purge: bool = False) -> dict:
    with db.exclusive(project.db_path):
        return _sync_files(project, purge=purge)


def _sync_files(project: Project, *, purge: bool) -> dict:
    """Make ``output/discovered`` match the tables; returns counts.

    Removes only files recorded in ``cluster_files``; never overwrites a file it did not
    create. Disabled (no-op) when the last clustering ran with ``--no-files``; ``purge``
    removes everything it created and creates nothing.
    """
    with db.connect(project.db_path) as conn:
        enabled = purge or _meta_get(conn, "cluster_materialize", "1") == "1"
        tracked = {r[0] for r in conn.execute("SELECT path FROM cluster_files")}
        clusters = conn.execute("SELECT cluster_id, name FROM clusters").fetchall()
        rows = conn.execute(
            "SELECT m.cluster_id, d.video_stem, d.crop_path FROM " + _MEMBER_JOIN).fetchall()
    if not enabled:
        return {"enabled": False, "added": 0, "removed": 0, "missing": 0}
    if purge:
        rows = []
    names = {r["cluster_id"]: r["name"] for r in clusters}
    stems = sorted({r["video_stem"] for r in rows},
                   key=lambda s: next((i for i in range(len(project.sources))
                                       if project.video_stem(i) == s), 10**6))
    dirs = episode_dirs(project, stems)
    desired: dict[str, Path] = {}
    missing = 0
    for r in rows:
        src = project.root / r["crop_path"]
        if not src.is_file():
            missing += 1
            continue
        rel = (Path("output") / "discovered" / folder_name(r["cluster_id"], names[r["cluster_id"]])
               / dirs[r["video_stem"]] / src.name).as_posix()
        desired[rel] = src
    removed = 0
    dirs_to_try: set[Path] = set()
    for rel in sorted(tracked - desired.keys()):
        target = project.root / rel
        if target.is_file():
            safe_unlink(target)
            removed += 1
        dirs_to_try.update((target.parent, target.parent.parent))
    kept: set[str] = tracked & desired.keys()
    added = 0
    for rel, src in desired.items():
        dst = project.root / rel
        if rel in kept and dst.is_file():
            continue
        if dst.exists():
            kept.discard(rel)  # someone else's file: leave it, do not track it
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        _link_or_copy(src, dst)
        kept.add(rel)
        added += 1
    for d in sorted(dirs_to_try, key=lambda p: len(p.parts), reverse=True):
        try:
            d.rmdir()
        except OSError:
            continue
    with db.write_tx(project.db_path) as conn:
        conn.execute("DELETE FROM cluster_files")
        conn.executemany("INSERT INTO cluster_files VALUES (?)", [(p,) for p in sorted(kept)])
        run = _run_meta(conn)
        run["missing_crops"] = missing
        _meta_set(conn, "cluster_run", json.dumps(run))
    return {"enabled": True, "added": added, "removed": removed, "missing": missing}


# ---------------------------------------------------------------- JSON journal

def _export(project: Project) -> dict:
    with db.connect(project.db_path) as conn:
        run = _run_meta(conn)
        clusters = conn.execute(
            "SELECT cluster_id, name, origin, edited FROM clusters ORDER BY cluster_id").fetchall()
        members: dict[str, list[dict]] = defaultdict(list)
        for r in conn.execute(
                "SELECT m.cluster_id, m.video_stem, m.scene_idx, m.tracklet_id, d.crop_path "
                "FROM cluster_members m LEFT JOIN detections d ON d.video_stem=m.video_stem "
                "AND d.scene_idx=m.scene_idx AND d.tracklet_id=m.tracklet_id "
                "AND d.status='unmatched' "
                "ORDER BY m.cluster_id, m.video_stem, m.scene_idx, m.tracklet_id"):
            members[r["cluster_id"]].append(
                {"stem": r["video_stem"], "scene": r["scene_idx"], "id": r["tracklet_id"],
                 "crop": r["crop_path"]})
        unclustered = [
            {"stem": r[0], "scene": r[1], "id": r[2]} for r in conn.execute(
                "SELECT d.video_stem, d.scene_idx, d.tracklet_id FROM detections d "
                "WHERE d.status='unmatched' AND NOT EXISTS (SELECT 1 FROM cluster_members m "
                "WHERE m.video_stem=d.video_stem AND m.scene_idx=d.scene_idx "
                "AND m.tracklet_id=d.tracklet_id) "
                "ORDER BY d.video_stem, d.scene_idx, d.tracklet_id")]
        materialize = _meta_get(conn, "cluster_materialize", "1") == "1"
        files = [r[0] for r in conn.execute("SELECT path FROM cluster_files ORDER BY path")]
    data = {
        "version": JSON_VERSION, "created_at": run.get("created_at"), "updated_at": _now(),
        "threshold": run.get("threshold"), "threshold_source": run.get("threshold_source"),
        "linkage": run.get("linkage"), "ccip_model": run.get("ccip_model"),
        "decoders": run.get("decoders", {}), "episode_dirs": run.get("episode_dirs", {}),
        "eligible_tracklets": run.get("eligible_tracklets", {}),
        "skipped_episodes": run.get("skipped_episodes", {}),
        "clusters": [{"id": c["cluster_id"], "name": c["name"], "origin": c["origin"],
                      "edited": bool(c["edited"]), "tracklets": members.get(c["cluster_id"], [])}
                     for c in clusters],
        "unclustered": unclustered, "missing_crops": run.get("missing_crops", 0),
        "materialize": materialize, "materialized": files,
    }
    return data


def export_json(project: Project) -> dict:
    """Write ``database/clusters.json`` from the tables (the journal ``restore`` reads)."""
    with db.exclusive(project.db_path):
        data = _export(project)
        path = clusters_path(project)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_text_atomic(path, json.dumps(data, indent=1))
    return data


def _load_json(project: Project) -> dict | None:
    path = clusters_path(project)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ClusterStoreError(f"{path} is unreadable: {exc}") from exc
    if not isinstance(data, dict) or "clusters" not in data:
        raise ClusterStoreError(f"{path} is not a clusters file")
    return data


def _import(conn: sqlite3.Connection, data: dict) -> int:
    """Load a clusters JSON (Fase 4/5 format, or our journal) into empty cluster tables."""
    top = 0
    taken: set[str] = set()
    for entry in data.get("clusters", []):
        cid = str(entry["id"])
        tail = cid.rsplit("_", 1)[-1]
        if tail.isdigit():
            top = max(top, int(tail))
        name = str(entry.get("name") or cid)
        if name.casefold() in taken:  # a hand-edited file must not break the unique-name rule
            name = cid
        taken.add(name.casefold())
        _insert_cluster(conn, cid, name, origin=str(entry.get("origin") or "auto"),
                        edited=bool(entry.get("edited", False)))
        conn.executemany(
            "INSERT OR REPLACE INTO cluster_members VALUES (?,?,?,?)",
            [(t["stem"], int(t["scene"]), int(t["id"]), cid) for t in entry.get("tracklets", [])])
    _meta_set(conn, "cluster_seq", str(max(top, len(data.get("clusters", [])))))
    run = {k: data.get(k) for k in (
        "created_at", "threshold", "threshold_source", "linkage", "ccip_model", "decoders",
        "episode_dirs", "eligible_tracklets", "skipped_episodes", "missing_crops")
        if data.get(k) is not None}
    _meta_set(conn, "cluster_run", json.dumps(run))
    materialized = [str(p) for p in data.get("materialized") or []]
    materialize = bool(data["materialize"]) if "materialize" in data else bool(materialized)
    _meta_set(conn, "cluster_materialize", "1" if materialize else "0")
    conn.execute("DELETE FROM cluster_files")
    conn.executemany("INSERT OR IGNORE INTO cluster_files VALUES (?)", [(p,) for p in materialized])
    return len(data.get("clusters", []))


def ensure_imported(project: Project) -> int:
    """First use of a project clustered by Fase 4/5 (JSON only) or whose database was lost:
    load ``clusters.json`` into the tables. 0 = nothing to do. Idempotent."""
    db.ensure_index(project)
    with db.connect(project.db_path) as conn:
        if conn.execute("SELECT 1 FROM clusters LIMIT 1").fetchone() is not None:
            return 0
    data = _load_json(project)
    if not data or not data.get("clusters"):
        return 0
    with db.write_tx(project.db_path) as conn:
        if conn.execute("SELECT 1 FROM clusters LIMIT 1").fetchone() is not None:
            return 0  # another thread got there first
        n = _import(conn, data)
        db.prune_cluster_members(conn)
    log.info("imported %d cluster(s) from %s", n, clusters_path(project))
    return n


def restore_from_json(project: Project, *, replace: bool = False) -> int:
    """``project cluster-restore``: reload the tables from ``clusters.json``."""
    data = _load_json(project)
    if data is None:
        raise ClusterStoreError(f"no {clusters_path(project)} to restore from")
    db.ensure_index(project)
    if has_clusters(project) and not replace:
        raise ClusterStoreError("the database already has clusters; pass --replace to overwrite")
    with db.write_tx(project.db_path) as conn:
        conn.execute("DELETE FROM clusters")
        n = _import(conn, data)
        db.prune_cluster_members(conn)
    return n


def verify(project: Project) -> list[str]:
    """Problems between the tables and ``clusters.json`` / the disk; empty = consistent."""
    problems: list[str] = []
    if not project.db_path.is_file():
        return problems
    with db.connect(project.db_path) as conn:
        orphans = conn.execute(
            "SELECT COUNT(*) FROM cluster_members m WHERE NOT EXISTS (SELECT 1 FROM detections d "
            "WHERE d.video_stem=m.video_stem AND d.scene_idx=m.scene_idx "
            "AND d.tracklet_id=m.tracklet_id AND d.status='unmatched')").fetchone()[0]
        n_clusters = conn.execute("SELECT COUNT(*) FROM clusters").fetchone()[0]
        names = [r[0].casefold() for r in conn.execute("SELECT name FROM clusters")]
        tracked = [r[0] for r in conn.execute("SELECT path FROM cluster_files")]
    if orphans:
        problems.append(f"{orphans} cluster member(s) point at a crop that is no longer "
                        "unmatched; they are pruned on the next edit or `project db-rebuild`")
    if len(names) != len(set(names)):
        problems.append("two clusters share a name")
    gone = sum(1 for p in tracked if not (project.root / p).is_file())
    if gone:
        problems.append(f"{gone} discovered file(s) are missing; run `project cluster-sync`")
    data = None
    try:
        data = _load_json(project)
    except ClusterStoreError as exc:
        problems.append(str(exc))
    if n_clusters and data is None:
        problems.append("database/clusters.json is missing; it is rewritten on the next edit")
    elif data is not None and len(data.get("clusters", [])) != n_clusters:
        problems.append("database/clusters.json differs from the tables; it is rewritten on the "
                        "next edit")
    return problems

"""SQLite (WAL) project database: episodes, source frames, detections (derived index)
and clusters (authoritative).

Authority is split so that no fact has two writers (Master Plan Daftar Periksa butir 17):

* ``episodes`` / ``frames`` / ``detections`` are a **derived index** of
  ``output/metadata.jsonl`` + the files on disk. The UI still edits the jsonl and moves
  files; every such edit calls :func:`sync_filenames` so the index follows it, and
  :func:`rebuild_episode` / :func:`rebuild_all` / :func:`verify` repair or check it. A
  deleted database loses nothing here.
* ``clusters`` / ``cluster_members`` (Fase 6) are **authoritative**: rename, merge and
  member moves done in the UI are written here first (see ``cluster_store``). Because a
  lost database must not lose curation, every change is also exported to
  ``database/clusters.json`` (``cluster_store.export_json``) which ``cluster-restore``
  can read back. ``db-rebuild`` never touches the cluster tables.

Concurrency: one writer at a time by construction. Every write goes through
:func:`write_tx`: a per-database in-process lock (the UI server and the pipeline share a
process) plus ``BEGIN IMMEDIATE`` (a CLI run in another process waits on SQLite's own
lock, ``busy_timeout`` 30 s). Readers use their own connections; WAL lets them read while
the writer works. This is a serialised writer, not a dedicated writer thread.
"""

from __future__ import annotations

import logging
import re
import sqlite3
import threading
from collections.abc import Iterable
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from neme_anima.storage.metadata import MetadataLog
from neme_anima.storage.project import Project

log = logging.getLogger("neme_anima.db")

SCHEMA_VERSION = 2  # v2 (Fase 6): + clusters, cluster_members, cluster_files (additive)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY, value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS episodes (
    video_stem TEXT PRIMARY KEY,
    episode_no INTEGER,              -- parsed from the file name, NULL when ambiguous
    indexed_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS frames (
    frame_uid TEXT PRIMARY KEY,      -- '<video_stem>:<frame_idx>'
    video_stem TEXT NOT NULL REFERENCES episodes(video_stem) ON DELETE CASCADE,
    frame_idx INTEGER NOT NULL,      -- 0-based (internal)
    frame_no INTEGER NOT NULL,       -- 1-based (matches video players / editors)
    timestamp_s REAL NOT NULL,
    full_frame_path TEXT             -- relative to the project root; NULL = not exported
);
CREATE TABLE IF NOT EXISTS detections (
    filename TEXT PRIMARY KEY,       -- crop file stem, same key as metadata.jsonl
    frame_uid TEXT NOT NULL REFERENCES frames(frame_uid) ON DELETE CASCADE,
    video_stem TEXT NOT NULL,
    scene_idx INTEGER NOT NULL,
    tracklet_id INTEGER NOT NULL,
    x1 INTEGER NOT NULL, y1 INTEGER NOT NULL, x2 INTEGER NOT NULL, y2 INTEGER NOT NULL,
    status TEXT NOT NULL,            -- matched | unmatched | low_quality | duplicate
    character_slug TEXT NOT NULL,
    kept INTEGER NOT NULL,
    ccip_distance REAL, sharpness REAL, edge_sharpness REAL,
    visibility REAL, aspect REAL, score REAL,
    quality TEXT NOT NULL DEFAULT '',
    crop_path TEXT NOT NULL          -- relative to the project root
);
CREATE INDEX IF NOT EXISTS idx_det_status ON detections(status, character_slug);
CREATE INDEX IF NOT EXISTS idx_det_frame ON detections(frame_uid);
CREATE INDEX IF NOT EXISTS idx_det_video ON detections(video_stem, scene_idx, tracklet_id);
CREATE TABLE IF NOT EXISTS clusters (
    cluster_id TEXT PRIMARY KEY,     -- stable ('cluster_001'); never reused after a merge
    name TEXT NOT NULL,              -- display name, unique ignoring case
    origin TEXT NOT NULL DEFAULT 'auto',   -- auto | user
    edited INTEGER NOT NULL DEFAULT 0,     -- 1 once a person renamed/merged/moved into it
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS cluster_members (
    video_stem TEXT NOT NULL,
    scene_idx INTEGER NOT NULL,
    tracklet_id INTEGER NOT NULL,
    cluster_id TEXT NOT NULL REFERENCES clusters(cluster_id) ON DELETE CASCADE,
    PRIMARY KEY (video_stem, scene_idx, tracklet_id)
);
CREATE INDEX IF NOT EXISTS idx_cm_cluster ON cluster_members(cluster_id);
CREATE TABLE IF NOT EXISTS cluster_files (
    path TEXT PRIMARY KEY            -- files cluster_store created under output/discovered
);
"""

_EP_PATTERNS = (
    re.compile(r"[Ss]\d{1,2}[ ._-]?[Ee](\d{1,4})"),
    re.compile(r"(?<![A-Za-z])[Ee][Pp]?(?:isode)?[ ._-]?(\d{1,4})(?!\d)"),
)


def parse_episode_number(video_stem: str) -> int | None:
    """Episode number from a file stem (``S01E05``, ``ep01``, ``Episode 3``,
    or a lone number); ``None`` when absent or ambiguous. Never guesses: the
    number is informational (a DB column), file names keep the full stem."""
    for pat in _EP_PATTERNS:
        m = pat.search(video_stem)
        if m:
            return int(m.group(1))
    groups = re.findall(r"\d+", video_stem)
    if len(groups) == 1 and len(groups[0]) <= 4:
        return int(groups[0])
    return None


def full_frame_relpath(video_stem: str, frame_idx: int) -> str:
    """Canonical relative path of a full frame (forward slashes)."""
    return f"output/full_frames/{video_stem}/{video_stem}__F{frame_idx + 1:08d}.png"


def frame_uid(video_stem: str, frame_idx: int) -> str:
    return f"{video_stem}:{frame_idx}"


class DatabaseTooNewError(RuntimeError):
    pass


_WRITE_LOCKS: dict[str, threading.RLock] = {}
_WRITE_LOCKS_GUARD = threading.Lock()


def _write_lock(path: Path) -> threading.RLock:
    key = str(Path(path).resolve())
    with _WRITE_LOCKS_GUARD:
        lock = _WRITE_LOCKS.get(key)
        if lock is None:
            lock = _WRITE_LOCKS[key] = threading.RLock()
        return lock


@contextmanager
def connect(path: Path):
    """Open the project database (creating schema/WAL on first use, upgrading v1 -> v2)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30.0)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=30000")
        conn.executescript(_SCHEMA)
        row = conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
        if row is None:
            conn.execute("INSERT INTO meta(key, value) VALUES('schema_version', ?)",
                         (str(SCHEMA_VERSION),))
        else:
            have = int(row[0])
            if have > SCHEMA_VERSION:
                raise DatabaseTooNewError(
                    f"{path} was written by a newer neme-anima (schema {have}, this is "
                    f"{SCHEMA_VERSION}); update the program instead of using it")
            if have < SCHEMA_VERSION:  # v1 -> v2 only adds tables, created above
                conn.execute("UPDATE meta SET value=? WHERE key='schema_version'",
                             (str(SCHEMA_VERSION),))
        conn.commit()
        yield conn
    finally:
        conn.close()


@contextmanager
def exclusive(path: Path):
    """Hold the project's in-process writer lock without opening a transaction.

    For work that must not interleave with another edit even though part of it is on disk
    rather than in SQLite (cluster folders, ``clusters.json``): two UI edits finishing at the
    same moment otherwise raced on the same temp file (found by a concurrency test).
    Re-entrant, so ``write_tx`` can be used inside.
    """
    with _write_lock(path):
        yield


@contextmanager
def write_tx(path: Path):
    """The ONE way to write: in-process lock + ``BEGIN IMMEDIATE`` + commit/rollback."""
    with _write_lock(path), connect(path) as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            yield conn
        except BaseException:
            conn.rollback()
            raise
        else:
            conn.commit()


def _classify(project: Project, rec) -> tuple[str, Path] | None:
    """(status, path of the crop on disk) or None when no file backs the record.

    The disk location decides, the record only describes: the dedup pass and
    the UI move files between folders without always rewriting the record.
    """
    name = f"{rec.filename}.png"
    if (project.kept_dir / name).is_file():
        return "matched", project.kept_dir / name
    if (project.low_quality_dir / name).is_file():
        return "low_quality", project.low_quality_dir / name
    if (project.rejected_dir / name).is_file():
        # a kept record whose file now sits in rejected/ = demoted by dedup
        status = "duplicate" if rec.kept else (rec.status or "unmatched")
        return status, project.rejected_dir / name
    return None


def _rel(project: Project, p: Path) -> str:
    return p.relative_to(project.root).as_posix()


def _detection_row(project: Project, rec, status: str, path: Path, uid: str) -> tuple:
    x1, y1, x2, y2 = rec.bbox
    return (
        rec.filename, uid, rec.video_stem, rec.scene_idx, rec.tracklet_id,
        x1, y1, x2, y2, status, rec.character_slug, int(status == "matched"),
        rec.ccip_distance, rec.sharpness, rec.edge_sharpness,
        rec.visibility, rec.aspect, rec.score, rec.quality, _rel(project, path),
    )


def _frame_row(project: Project, rec, uid: str) -> tuple:
    ff = project.root / full_frame_relpath(rec.video_stem, rec.frame_idx)
    return (uid, rec.video_stem, rec.frame_idx, rec.frame_idx + 1, float(rec.timestamp_seconds),
            _rel(project, ff) if ff.is_file() else None)


def prune_cluster_members(conn: sqlite3.Connection) -> int:
    """Drop cluster members whose tracklet is no longer an unmatched detection (the crop was
    deleted, matched, or its episode re-extracted with other tracklet ids), then clusters
    left empty. Runs inside the caller's transaction."""
    cur = conn.execute(
        "DELETE FROM cluster_members WHERE NOT EXISTS (SELECT 1 FROM detections d "
        "WHERE d.video_stem=cluster_members.video_stem AND d.scene_idx=cluster_members.scene_idx "
        "AND d.tracklet_id=cluster_members.tracklet_id AND d.status='unmatched')")
    conn.execute("DELETE FROM clusters WHERE NOT EXISTS "
                 "(SELECT 1 FROM cluster_members m WHERE m.cluster_id=clusters.cluster_id)")
    return cur.rowcount


_DET_SQL = "INSERT OR REPLACE INTO detections VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)"


def rebuild_episode(project: Project, video_stem: str) -> dict[str, int]:
    """Re-index one episode from metadata.jsonl + disk in ONE transaction.

    Cluster tables are not touched; members whose tracklet is no longer an unmatched
    detection are pruned afterwards by ``cluster_store.prune_members``.
    """
    latest: dict[str, object] = {}
    for rec in MetadataLog(project.metadata_path).iter_records(video_stem=video_stem):
        latest[rec.filename] = rec  # last write wins, like the UI
    rows = []
    frames: dict[int, tuple] = {}
    for rec in latest.values():
        found = _classify(project, rec)
        if found is None:
            continue
        status, path = found
        uid = frame_uid(video_stem, rec.frame_idx)
        if rec.frame_idx not in frames:
            frames[rec.frame_idx] = _frame_row(project, rec, uid)
        rows.append(_detection_row(project, rec, status, path, uid))
    now = datetime.now(UTC).isoformat()
    with write_tx(project.db_path) as conn:
        conn.execute("DELETE FROM frames WHERE video_stem = ?", (video_stem,))  # cascades
        conn.execute("INSERT OR REPLACE INTO episodes VALUES (?, ?, ?)",
                     (video_stem, parse_episode_number(video_stem), now))
        conn.executemany("INSERT INTO frames VALUES (?,?,?,?,?,?)", frames.values())
        conn.executemany(_DET_SQL.replace("OR REPLACE ", ""), rows)
        prune_cluster_members(conn)
    counts: dict[str, int] = {}
    for r in rows:
        counts[r[9]] = counts.get(r[9], 0) + 1
    counts["frames"] = len(frames)
    counts["full_frames"] = sum(1 for f in frames.values() if f[5])
    return counts


def sync_filenames(project: Project, filenames: Iterable[str]) -> dict[str, int]:
    """Bring the index in line with the current records + disk for just these crops.

    Called after every UI edit that adds, moves or removes files (delete, move to a
    character, duplicate, upload, crop, deleting review/rejected crops), so the index
    does not wait for the next ``db-rebuild``. One transaction; a name without a record
    or without a file is removed from the index.
    """
    names = {n for n in filenames if n}
    if not names:
        return {"upserted": 0, "removed": 0}
    latest: dict[str, object] = {}
    for rec in MetadataLog(project.metadata_path).iter_records():
        if rec.filename in names:
            latest[rec.filename] = rec
    upserted = removed = 0
    now = datetime.now(UTC).isoformat()
    touched_frames: set[str] = set()
    with write_tx(project.db_path) as conn:
        for name in sorted(names):
            old = conn.execute("SELECT frame_uid FROM detections WHERE filename=?",
                               (name,)).fetchone()
            if old is not None:
                touched_frames.add(old[0])
            rec = latest.get(name)
            found = _classify(project, rec) if rec is not None else None
            if found is None:
                if old is not None:
                    conn.execute("DELETE FROM detections WHERE filename=?", (name,))
                    removed += 1
                continue
            status, path = found
            uid = frame_uid(rec.video_stem, rec.frame_idx)
            conn.execute("INSERT OR IGNORE INTO episodes VALUES (?, ?, ?)",
                         (rec.video_stem, parse_episode_number(rec.video_stem), now))
            if conn.execute("SELECT 1 FROM frames WHERE frame_uid=?", (uid,)).fetchone() is None:
                conn.execute("INSERT INTO frames VALUES (?,?,?,?,?,?)",
                             _frame_row(project, rec, uid))
            conn.execute(_DET_SQL, _detection_row(project, rec, status, path, uid))
            touched_frames.add(uid)
            upserted += 1
        for uid in touched_frames:  # a source frame with no crop left has no reason to stay
            conn.execute(
                "DELETE FROM frames WHERE frame_uid=? AND NOT EXISTS "
                "(SELECT 1 FROM detections WHERE frame_uid=?)", (uid, uid))
        prune_cluster_members(conn)
    return {"upserted": upserted, "removed": removed}


def safe_sync(project: Project, filenames: Iterable[str]) -> bool:
    """:func:`sync_filenames` for request handlers: the user's edit already happened on
    disk, so an index problem is logged (``db-rebuild`` repairs it), never raised."""
    try:
        sync_filenames(project, filenames)
        return True
    except Exception as exc:  # noqa: BLE001 - sqlite/OS errors must not undo a finished edit
        log.warning("index not updated after an edit (%s: %s); run `project db-rebuild`",
                    type(exc).__name__, exc)
        return False


def index_state(project: Project) -> dict:
    """``{"state": missing|ok|stale, "problems": [...]}``; ``missing`` = no usable index."""
    if _index_missing(project):
        return {"state": "missing", "problems": []}
    if not project.db_path.is_file():
        return {"state": "ok", "problems": []}
    problems = verify(project)
    return {"state": "stale" if problems else "ok", "problems": problems}


def _index_missing(project: Project) -> bool:
    has_records = any(True for _ in MetadataLog(project.metadata_path).iter_records())
    if not has_records:
        return False
    if not project.db_path.is_file():
        return True
    with connect(project.db_path) as conn:
        return conn.execute("SELECT 1 FROM detections LIMIT 1").fetchone() is None


def ensure_index(project: Project) -> bool:
    """Build the index when there is none (first open of an older project); True = built.
    Cheap: it does not compare the index with the disk (that is :func:`index_state`)."""
    if _index_missing(project):
        rebuild_all(project)
        return True
    return False


def rebuild_all(project: Project) -> dict[str, dict[str, int]]:
    """Re-index every video that has records (``project db-rebuild``)."""
    stems = sorted({r.video_stem for r in MetadataLog(project.metadata_path).iter_records()})
    return {stem: rebuild_episode(project, stem) for stem in stems}


def verify(project: Project) -> list[str]:
    """Differences between the index and metadata.jsonl+disk (empty = consistent)."""
    problems: list[str] = []
    stems = sorted({r.video_stem for r in MetadataLog(project.metadata_path).iter_records()})
    with connect(project.db_path) as conn:
        for stem in stems:
            latest: dict[str, object] = {}
            for rec in MetadataLog(project.metadata_path).iter_records(video_stem=stem):
                latest[rec.filename] = rec
            expected: dict[str, str] = {}
            for rec in latest.values():
                found = _classify(project, rec)
                if found:
                    expected[rec.filename] = found[0]
            got = {r["filename"]: r["status"] for r in conn.execute(
                "SELECT filename, status FROM detections WHERE video_stem = ?", (stem,))}
            if got != expected:
                missing = len(expected.keys() - got.keys())
                extra = len(got.keys() - expected.keys())
                changed = sum(1 for k in expected.keys() & got.keys() if expected[k] != got[k])
                problems.append(f"{stem}: index stale (missing {missing}, extra {extra}, "
                                f"status changed {changed}); run `project db-rebuild`")
    return problems


def summary(project: Project) -> list[sqlite3.Row]:
    with connect(project.db_path) as conn:
        return conn.execute(
            "SELECT video_stem, status, character_slug, COUNT(*) AS n "
            "FROM detections GROUP BY video_stem, status, character_slug "
            "ORDER BY video_stem, status, character_slug").fetchall()

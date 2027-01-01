"""SQLite project registry — the global list of known projects."""

from __future__ import annotations

import json
import os
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from neme_anima.storage.project import Project

_SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (
    slug            TEXT PRIMARY KEY,
    name            TEXT NOT NULL,
    folder          TEXT NOT NULL,
    created_at      TEXT NOT NULL,
    last_opened_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS projects_last_opened ON projects(last_opened_at DESC);
CREATE TABLE IF NOT EXISTS settings (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def default_state_dir() -> Path:
    """Where the registry (and logs, tag vocabulary) live: ``$NEME_STATE_DIR`` if
    set, else ``~/.neme-anima``. The UI server and the CLI must agree on this,
    otherwise a project made by one is invisible to the other."""
    override = os.environ.get("NEME_STATE_DIR")
    return Path(override) if override else Path.home() / ".neme-anima"


def default_registry() -> ProjectRegistry:
    """The registry the UI server reads (``<state dir>/db.sqlite``)."""
    return ProjectRegistry(default_state_dir() / "db.sqlite")


def _same_folder(a: str | Path, b: str | Path) -> bool:
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


@dataclass(frozen=True)
class RegistryEntry:
    slug: str
    name: str
    folder: str
    created_at: str
    last_opened_at: str


class ProjectRegistry:
    """SQLite-backed list of known projects and local defaults.

    Project entries hold only pointers — slug, display name, folder path,
    timestamps. The authoritative project state lives in `<folder>/project.json`,
    so deleting a project from the registry does not delete its files.
    """

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def threshold_defaults(self) -> dict:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value FROM settings WHERE key = 'threshold_defaults'",
            ).fetchone()
            return json.loads(row["value"]) if row else {}

    def set_threshold_defaults(self, overrides: dict) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO settings (key, value) VALUES ('threshold_defaults', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (json.dumps(overrides),),
            )

    def register(self, project: Project) -> RegistryEntry:
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO projects (slug, name, folder, created_at, last_opened_at) "
                "VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(slug) DO UPDATE SET "
                "name = excluded.name, folder = excluded.folder, "
                "last_opened_at = excluded.last_opened_at",
                (project.slug, project.name, str(project.root.resolve()),
                 project.created_at.isoformat(), now),
            )
        got = self.get(project.slug)
        assert got is not None
        return got

    def conflicting_entry(self, slug: str, folder: str | Path) -> RegistryEntry | None:
        """An entry that already owns ``slug`` from a DIFFERENT folder that still
        holds a project. ``register`` upserts by slug, so registering over such an
        entry would silently repoint the UI's project to the new folder.

        The slug is the folder's name, so two projects both called ``megumin`` in
        different parents collide. An entry whose folder is gone is not a
        conflict (it may be re-registered at its new location)."""
        entry = self.get(slug)
        if entry is None or _same_folder(entry.folder, folder):
            return None
        if not (Path(entry.folder) / "project.json").exists():
            return None
        return entry

    def unregister(self, slug: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM projects WHERE slug = ?", (slug,))

    def get(self, slug: str) -> RegistryEntry | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT slug, name, folder, created_at, last_opened_at "
                "FROM projects WHERE slug = ?", (slug,),
            ).fetchone()
        if row is None:
            return None
        return RegistryEntry(**dict(row))

    def list(self) -> list[RegistryEntry]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT slug, name, folder, created_at, last_opened_at "
                "FROM projects ORDER BY last_opened_at DESC"
            ).fetchall()
        return [RegistryEntry(**dict(r)) for r in rows]

    def touch(self, slug: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE projects SET last_opened_at = ? WHERE slug = ?",
                (datetime.now(UTC).isoformat(), slug),
            )

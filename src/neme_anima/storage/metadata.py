"""Append-only jsonl metadata log for kept/rejected frames.

One record per saved frame. The file lives at <project>/output/metadata.jsonl
and is the single source of truth for per-image traceability across all
extraction runs in a project.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_CHARACTER_SLUG = "default"


@dataclass
class FrameRecord:
    """One row in metadata.jsonl, for traceability of every kept / rejected image.

    ``character_slug`` identifies which character this frame was routed to
    during identification (single-character extractions all use
    ``"default"``). Frames produced before the multi-character migration
    have no slug in their JSON row — :meth:`MetadataLog.iter_records`
    backfills :data:`DEFAULT_CHARACTER_SLUG` so callers always see a slug.
    """
    filename: str
    kept: bool
    scene_idx: int
    tracklet_id: int
    frame_idx: int
    timestamp_seconds: float
    bbox: tuple[int, int, int, int]
    ccip_distance: float
    sharpness: float
    visibility: float
    aspect: float
    score: float
    video_stem: str
    character_slug: str = DEFAULT_CHARACTER_SLUG
    # Fase 3 (all optional, absent in older rows): "matched" | "unmatched" |
    # "low_quality"; edge-masked sharpness; comma-joined gate failure reasons.
    status: str = ""
    edge_sharpness: float = 0.0
    quality: str = ""


class MetadataLog:
    """Wrapper around <project>/output/metadata.jsonl.

    Two robustness properties matter on a desktop that can lose power or blue
    screen in the middle of a run:

    * A torn / zero-filled last line (NTFS commonly leaves trailing NUL bytes
      after an unclean shutdown) must not make *every* later listing fail.
      Unparseable lines are skipped **and reported** via the logger.
    * ``append`` re-synchronises after such a tear: if the file does not end
      in a newline, a newline is written first so the next record starts on
      its own line instead of being glued to the corrupt fragment.

    Parsed rows are cached per file keyed by (mtime, size): the grid calls
    ``iter_records`` on every refresh and re-parsing tens of thousands of JSON
    lines each time was a measurable cost.
    """

    _cache_lock = threading.Lock()
    _cache: dict[str, tuple[tuple[int, int], list[FrameRecord]]] = {}

    def __init__(self, path: Path):
        self.path = Path(path)

    def append(self, record: FrameRecord) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(asdict(record)) + "\n"
        # "a+b": writes always append, but we may also read the last byte.
        with open(self.path, "a+b") as f:
            f.seek(0, os.SEEK_END)
            if f.tell() > 0:
                f.seek(-1, os.SEEK_END)
                last = f.read(1)
                f.seek(0, os.SEEK_END)
                if last != b"\n":
                    f.write(b"\n")  # heal a torn final line
            f.write(line.encode("utf-8"))

    def _load(self) -> list[FrameRecord]:
        try:
            st = self.path.stat()
        except FileNotFoundError:
            return []
        key = (st.st_mtime_ns, st.st_size)
        ck = str(self.path)
        with self._cache_lock:
            hit = self._cache.get(ck)
            if hit is not None and hit[0] == key:
                return hit[1]
        rows: list[FrameRecord] = []
        bad = 0
        with open(self.path, encoding="utf-8", errors="replace") as f:
            for lineno, line in enumerate(f, 1):
                line = line.strip().strip("\x00")
                if not line:
                    continue
                try:
                    d = json.loads(line)
                    d["bbox"] = tuple(d["bbox"])
                    # Back-compat: pre-migration rows omit character_slug.
                    d.setdefault("character_slug", DEFAULT_CHARACTER_SLUG)
                    rows.append(FrameRecord(**d))
                except (ValueError, KeyError, TypeError) as e:
                    bad += 1
                    logger.warning(
                        "metadata.jsonl: skipping unreadable line %d in %s (%s: %s)",
                        lineno, self.path, type(e).__name__, e,
                    )
        if bad:
            logger.warning(
                "metadata.jsonl: %d unreadable line(s) ignored in %s "
                "(likely a crash mid-write; the frames themselves are unaffected)",
                bad, self.path,
            )
        with self._cache_lock:
            if len(self._cache) > 16:
                self._cache.clear()
            self._cache[ck] = (key, rows)
        return rows

    def iter_records(
        self, *, video_stem: str | None = None, character_slug: str | None = None,
    ) -> Iterator[FrameRecord]:
        """Stream records, optionally filtered by ``video_stem`` and/or
        ``character_slug``. Older rows that pre-date the multi-character
        migration are backfilled with ``character_slug='default'`` so a
        character-aware caller never has to special-case missing keys.
        """
        for rec in self._load():
            if video_stem is not None and rec.video_stem != video_stem:
                continue
            if character_slug is not None and rec.character_slug != character_slug:
                continue
            yield rec

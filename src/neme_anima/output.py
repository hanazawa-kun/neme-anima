"""Project-rooted output writer.

Saves kept/rejected images into the project's unified kept/ or rejected/ folder
with a <video_stem>__ filename prefix, and appends one MetadataLog record per
saved frame so the UI / CLI can stream traceability data without scanning the
whole filesystem.

Per-video parquet caches (scenes, tracklets) live under
<project>/output/cache/<video_stem>/ and are read/written by the helpers below.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from neme_anima.fsutil import atomic_replace, safe_unlink
from neme_anima.detect import Detection, DetectionKind
from neme_anima.storage.db import full_frame_relpath
from neme_anima.storage.metadata import FrameRecord, MetadataLog
from neme_anima.storage.project import Project
from neme_anima.track import TrackedDetection, Tracklet
from neme_anima.video import Scene


# PNG level 1 is ~4-6x faster to encode than the default 6 for a few percent
# more disk; on NVMe the encode time (CPU, per image) is what mattered.
PNG_COMPRESS_LEVEL = 1


_PARQUET_MAGIC = b"PAR1"
_cache_log = logging.getLogger("neme_anima.cache")


def write_cache_frame(df: pd.DataFrame, path: Path) -> None:
    """Write a cache DataFrame as parquet; never let a missing/broken parquet
    engine abort a long extraction.

    pandas raises ``ImportError: Unable to find a usable engine; tried using:
    'pyarrow', 'fastparquet'`` when pyarrow's native library cannot be loaded
    (DLL clash on Windows, broken install). In that case the frame is stored as
    a pickle under the same file name; :func:`read_cache_frame` detects the
    format from the file header, so both kinds of file stay readable.
    """
    path = Path(path)
    tmp = path.with_name(path.name + ".part")
    try:
        try:
            df.to_parquet(tmp, index=False)
        except ImportError as exc:
            _cache_log.warning(
                "parquet engine unavailable (%s); storing %s as pickle. "
                "Run `neme-anima doctor` to see why pyarrow cannot load.",
                exc, path.name,
            )
            df.to_pickle(tmp)
        atomic_replace(tmp, path)
    finally:
        safe_unlink(tmp)


def read_cache_frame(path: Path) -> pd.DataFrame:
    """Read a frame written by :func:`write_cache_frame` (parquet or pickle)."""
    path = Path(path)
    with open(path, "rb") as fh:
        head = fh.read(4)
    if head == _PARQUET_MAGIC:
        return pd.read_parquet(path)
    return pd.read_pickle(path)


def save_png(image_rgb: np.ndarray, path: Path) -> None:
    """Write a PNG atomically (temp file + rename).

    The web UI lists/thumbnails files while the pipeline is still writing; a
    half-written PNG used to show up as a broken thumbnail.
    """
    tmp = path.with_name(path.name + ".part")
    try:
        Image.fromarray(image_rgb).save(
            tmp, format="PNG", compress_level=PNG_COMPRESS_LEVEL)
        atomic_replace(tmp, path)
    except BaseException:
        safe_unlink(tmp)
        raise


def _safe_name(video_stem: str, scene_idx: int, tracklet_id: int, frame_idx: int) -> str:
    return f"{video_stem}__s{scene_idx:03d}_t{tracklet_id:03d}_f{frame_idx:06d}"


class OutputWriter:
    def __init__(self, *, project: Project, video_stem: str):
        self.project = project
        self.video_stem = video_stem
        self._metadata = MetadataLog(project.metadata_path)
        self._cache_dir = project.cache_dir_for(video_stem)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        # Full frames are shared by every crop of the same source frame; threads
        # claim a frame here so it is encoded once (and never to the same .part).
        self._ff_lock = threading.Lock()
        self._ff_claimed: set[int] = set()

    @staticmethod
    def filename_for(*, video_stem: str, scene_idx: int, tracklet_id: int, frame_idx: int) -> str:
        return _safe_name(video_stem, scene_idx, tracklet_id, frame_idx)

    # ---------------- images ----------------

    def write_kept(self, record: FrameRecord, image_rgb: np.ndarray, tag_text: str) -> Path:
        path = self.project.kept_dir / f"{record.filename}.png"
        save_png(image_rgb, path)
        path.with_suffix(".txt").write_text(tag_text + "\n", encoding="utf-8", newline="\n")
        self._metadata.append(record)
        return path

    def write_kept_image(self, record: FrameRecord, image_rgb: np.ndarray) -> Path:
        """Like ``write_kept`` but writes an empty ``.txt`` next to the image —
        used when tagging is deferred to a later pipeline stage so the user
        can review and delete frames before paying the tagger cost.
        """
        path = self.project.kept_dir / f"{record.filename}.png"
        save_png(image_rgb, path)
        path.with_suffix(".txt").write_text("\n", encoding="utf-8", newline="\n")
        self._metadata.append(record)
        return path

    def save_kept_image(self, record: FrameRecord, image_rgb: np.ndarray) -> Path:
        """Thread-safe half of ``write_kept_image``: files only, no metadata."""
        path = self.project.kept_dir / f"{record.filename}.png"
        save_png(image_rgb, path)
        path.with_suffix(".txt").write_text("\n", encoding="utf-8", newline="\n")
        return path

    def save_full_frame(self, frame_idx: int, frame_rgb: np.ndarray) -> Path | None:
        """Write the un-cropped source frame once per ``frame_idx``.

        Returns the path when this call wrote it, ``None`` when the frame was
        already written (this run) or already on disk (earlier run / preserved).
        Thread-safe; the dedup key is the frame, not the detection.
        """
        path = self.project.root / full_frame_relpath(self.video_stem, frame_idx)
        with self._ff_lock:
            if frame_idx in self._ff_claimed or path.is_file():
                self._ff_claimed.add(frame_idx)
                return None
            self._ff_claimed.add(frame_idx)
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            save_png(frame_rgb, path)
        except BaseException:
            with self._ff_lock:
                self._ff_claimed.discard(frame_idx)
            raise
        return path

    def save_low_quality_image(self, record: FrameRecord, image_rgb: np.ndarray) -> Path:
        """Quarantine a crop that failed the quality gate (never deleted)."""
        d = self.project.low_quality_dir
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{record.filename}.png"
        save_png(image_rgb, path)
        return path

    def save_rejected_image(self, record: FrameRecord, image_rgb: np.ndarray) -> Path:
        path = self.project.rejected_dir / f"{record.filename}.png"
        save_png(image_rgb, path)
        return path

    def append_record(self, record: FrameRecord) -> None:
        self._metadata.append(record)

    def write_rejected(self, record: FrameRecord, image_rgb: np.ndarray) -> Path:
        path = self.project.rejected_dir / f"{record.filename}.png"
        save_png(image_rgb, path)
        self._metadata.append(record)
        return path

    # ---------------- caches ----------------

    def write_scenes(self, scenes: list[Scene]) -> Path:
        df = pd.DataFrame([{
            "scene_idx": s.index,
            "start_frame": s.start_frame,
            "end_frame": s.end_frame,
        } for s in scenes])
        path = self._cache_dir / "scenes.parquet"
        write_cache_frame(df, path)
        return path

    def read_scenes(self) -> list[Scene]:
        df = read_cache_frame(self._cache_dir / "scenes.parquet")
        return [
            Scene(index=int(r.scene_idx),
                  start_frame=int(r.start_frame),
                  end_frame=int(r.end_frame))
            for r in df.itertuples()
        ]

    def write_tracklets(self, tracklets: list[Tracklet]) -> Path:
        rows = []
        for t in tracklets:
            for it in t.items:
                d = it.detection
                rows.append({
                    "scene_idx": t.scene_idx, "tracklet_id": t.tracklet_id,
                    "frame_idx": it.frame_idx,
                    "x1": d.x1, "y1": d.y1, "x2": d.x2, "y2": d.y2,
                    "score": d.score, "label": d.label,
                })
        df = pd.DataFrame(rows)
        path = self._cache_dir / "tracklets.parquet"
        write_cache_frame(df, path)
        return path

    def read_tracklets(self) -> list[Tracklet]:
        df = read_cache_frame(self._cache_dir / "tracklets.parquet")
        if df.empty:
            return []
        out: list[Tracklet] = []
        for (scene_idx, tracklet_id), grp in df.groupby(["scene_idx", "tracklet_id"]):
            grp = grp.sort_values("frame_idx")
            items = tuple(
                TrackedDetection(
                    scene_idx=int(scene_idx), tracklet_id=int(tracklet_id),
                    frame_idx=int(r.frame_idx),
                    detection=Detection(
                        kind=DetectionKind.PERSON,
                        x1=int(r.x1), y1=int(r.y1), x2=int(r.x2), y2=int(r.y2),
                        label=str(r.label), score=float(r.score),
                    ),
                ) for r in grp.itertuples()
            )
            out.append(Tracklet(scene_idx=int(scene_idx),
                                tracklet_id=int(tracklet_id), items=items))
        out.sort(key=lambda t: (t.scene_idx, t.tracklet_id))
        return out

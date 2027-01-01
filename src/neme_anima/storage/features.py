"""Penyimpanan fitur CCIP per episode: database/features/<stem>_ccip.npy + <stem>_ccip.json."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from neme_anima.fsutil import atomic_replace, safe_unlink, write_text_atomic
from neme_anima.storage.project import Project

log = logging.getLogger("neme_anima.features")

FORMAT_VERSION = 1


class FeatureStoreError(RuntimeError):
    pass


@dataclass(frozen=True)
class TrackletFeatureEntry:
    scene_idx: int
    tracklet_id: int
    frames: tuple[int, ...]
    sample_frames: tuple[int, ...]
    vectors: np.ndarray


@dataclass(frozen=True)
class EpisodeFeatures:
    video_stem: str
    decoder: str
    ccip_model: str
    sample_frames_per_tracklet: int
    stamped_at: str
    tracklets: tuple[tuple[int, int, tuple[int, ...], tuple[int, ...], int, int], ...]
    vectors: np.ndarray

    @property
    def dim(self) -> int:
        return int(self.vectors.shape[1]) if self.vectors.ndim == 2 else 0

    def rows(self, scene_idx: int, tracklet_id: int) -> np.ndarray:
        for sc, tid, _frames, _samples, start, count in self.tracklets:
            if sc == scene_idx and tid == tracklet_id:
                return self.vectors[start:start + count]
        raise KeyError((scene_idx, tracklet_id))


def feature_paths(project: Project, video_stem: str) -> tuple[Path, Path]:
    return _paths(project, video_stem)


def features_dir(project: Project) -> Path:
    return project.root / "database" / "features"


def _paths(project: Project, video_stem: str) -> tuple[Path, Path]:
    d = features_dir(project)
    return d / f"{video_stem}_ccip.npy", d / f"{video_stem}_ccip.json"


def write_episode_features(
    project: Project, video_stem: str, entries: list[TrackletFeatureEntry], *,
    decoder: str, ccip_model: str, sample_frames_per_tracklet: int,
) -> Path | None:
    npy, js = _paths(project, video_stem)
    usable = [e for e in entries if len(e.vectors)]
    if not usable:
        safe_unlink(js)
        safe_unlink(npy)
        return None
    usable.sort(key=lambda e: (e.scene_idx, e.tracklet_id))
    dim = int(usable[0].vectors.shape[1])
    if any(e.vectors.shape[1] != dim for e in usable):
        raise FeatureStoreError(f"{video_stem}: CCIP feature dimensions differ between tracklets")
    matrix = np.concatenate([np.asarray(e.vectors, dtype=np.float32) for e in usable], axis=0)
    index = []
    start = 0
    for e in usable:
        count = len(e.vectors)
        index.append({
            "scene": e.scene_idx, "id": e.tracklet_id, "start": start, "count": count,
            "frames": list(e.frames), "samples": list(e.sample_frames),
        })
        start += count
    npy.parent.mkdir(parents=True, exist_ok=True)
    tmp = npy.with_name(npy.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.save(fh, matrix, allow_pickle=False)
        fh.flush()
    try:
        atomic_replace(tmp, npy)
    except BaseException:
        safe_unlink(tmp)
        raise
    meta = {
        "version": FORMAT_VERSION, "video_stem": video_stem, "decoder": decoder,
        "ccip_model": ccip_model, "sample_frames": sample_frames_per_tracklet,
        "dim": dim, "rows": int(matrix.shape[0]), "tracklets": index,
        "stamped_at": datetime.now(UTC).isoformat(),
    }
    write_text_atomic(js, json.dumps(meta))
    return npy


def read_episode_features(project: Project, video_stem: str) -> EpisodeFeatures | None:
    npy, js = _paths(project, video_stem)
    if not js.is_file() or not npy.is_file():
        return None
    try:
        meta = json.loads(js.read_text(encoding="utf-8"))
        vectors = np.load(npy, allow_pickle=False)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise FeatureStoreError(
            f"{video_stem}: unreadable feature files ({type(exc).__name__}: {exc})") from exc
    if int(meta.get("version", 0)) != FORMAT_VERSION:
        raise FeatureStoreError(
            f"{video_stem}: feature format {meta.get('version')} != {FORMAT_VERSION}")
    shape_ok = (vectors.ndim == 2 and vectors.shape[0] == int(meta["rows"])
                and vectors.shape[1] == int(meta["dim"]))
    if not shape_ok:
        raise FeatureStoreError(
            f"{video_stem}: index says {meta['rows']}x{meta['dim']} but the array is "
            f"{vectors.shape}; the pair is torn, rerun this episode")
    tracklets = []
    for t in meta["tracklets"]:
        start, count = int(t["start"]), int(t["count"])
        if start < 0 or count <= 0 or start + count > vectors.shape[0]:
            raise FeatureStoreError(
                f"{video_stem}: tracklet row range {start}+{count} is outside the array")
        tracklets.append((
            int(t["scene"]), int(t["id"]), tuple(int(f) for f in t["frames"]),
            tuple(int(f) for f in t["samples"]), start, count,
        ))
    return EpisodeFeatures(
        video_stem=video_stem, decoder=str(meta.get("decoder", "unknown")),
        ccip_model=str(meta.get("ccip_model", "unknown")),
        sample_frames_per_tracklet=int(meta.get("sample_frames", 0)),
        stamped_at=str(meta.get("stamped_at", "")), tracklets=tuple(tracklets), vectors=vectors,
    )


def verify_features(project: Project, video_stems: list[str]) -> list[str]:
    problems: list[str] = []
    for stem in video_stems:
        try:
            if read_episode_features(project, stem) is None:
                problems.append(
                    f"{stem}: no persisted CCIP features (run extract or rerun for this episode)")
        except FeatureStoreError as exc:
            problems.append(str(exc))
    return problems

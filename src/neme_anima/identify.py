"""Character identification via CCIP (Contrastive Character Image Pretraining).

CCIP is purpose-built for outfit- and pose-invariant anime character identity.
Reference images are embedded once at boot; each tracklet is scored by sampling
N evenly-spaced frames, embedding the body crop, and computing the minimum CCIP
distance to any reference. Per-tracklet score is the median of per-frame minima.

Note on the original two-stream design: a separate face-recognition stream was
specified, but no anime-specific face *embedder* is available in standard
libraries (imgutils provides face *detection* only). CCIP on a body crop already
encodes face / hair / eye signature heavily, so a single CCIP stream over the
person bbox covers the same ground robustly. A face-targeted secondary stream
can be added later if E2E verification shows precision gaps.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np
from PIL import Image

from neme_anima.config import IdentifyConfig
from neme_anima.detect import Detection
from neme_anima.track import Tracklet
from neme_anima.video import Video


logger = logging.getLogger(__name__)


class RefLoadError(RuntimeError):
    """A reference image is missing/corrupt; the message names the file."""


def load_ref_rgb(path: Path) -> Image.Image:
    """Open a reference as RGB, flattening transparency onto WHITE.

    ``Image.convert("RGB")`` on an RGBA image discards alpha and keeps the
    colour of fully transparent pixels, which is usually black, so a cut-out
    character was matched on a black background. The file handle is closed
    immediately (an open handle blocks deleting the ref on Windows).
    """
    try:
        with Image.open(path) as im:
            im.load()
            if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                rgba = im.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.getchannel("A"))
                return bg
            return im.convert("RGB")
    except FileNotFoundError as e:
        raise RefLoadError(f"{path}: file not found") from e
    except (OSError, ValueError) as e:
        raise RefLoadError(f"{path}: cannot read image ({type(e).__name__}: {e})") from e


class Verdict(str, Enum):
    KEEP_HIGH = "keep_high"
    KEEP_MEDIUM = "keep_medium"
    REJECT = "reject"


@dataclass(frozen=True)
class TrackletScore:
    scene_idx: int
    tracklet_id: int
    median_distance: float
    per_sample_distances: tuple[float, ...]  # one per sampled frame
    sampled_frame_idxs: tuple[int, ...]
    verdict: Verdict


def _crop_rgb(frame_rgb: np.ndarray, det: Detection) -> np.ndarray:
    h, w = frame_rgb.shape[:2]
    x1 = max(0, det.x1)
    y1 = max(0, det.y1)
    x2 = min(w, det.x2)
    y2 = min(h, det.y2)
    if x2 <= x1 or y2 <= y1:
        return np.zeros((1, 1, 3), dtype=np.uint8)
    return frame_rgb[y1:y2, x1:x2]


def sample_positions(tracklet: Tracklet, n_samples_cfg: int) -> list[int]:
    """Indices into ``tracklet.items`` of the frames CCIP looks at (evenly spaced)."""
    n_samples = min(n_samples_cfg, tracklet.num_frames)
    if n_samples <= 0:
        return []
    return [int(i) for i in np.linspace(0, tracklet.num_frames - 1, n_samples).astype(int)]


@dataclass(frozen=True)
class TrackletFeatures:
    """CCIP features of one tracklet's sampled frames, shared by every character.

    ``features`` holds one row per sample whose crop was usable (``valid[i]``);
    unusable crops (smaller than 8 px) have no row and score ``inf``.
    """
    scene_idx: int
    tracklet_id: int
    sampled_frame_idxs: tuple[int, ...]
    valid: tuple[bool, ...]
    features: np.ndarray | None


def extract_tracklet_features(
    tracklet: Tracklet, video: Video, cfg: IdentifyConfig,
) -> TrackletFeatures:
    """Decode the sampled frames and run the CCIP backbone ONCE for them.

    v4 repeated this (same crops, same features) for every reference character.
    """
    from imgutils.metrics import ccip_batch_extract_features

    positions = sample_positions(tracklet, cfg.sample_frames_per_tracklet)
    if not positions:
        return TrackletFeatures(tracklet.scene_idx, tracklet.tracklet_id, (), (), None)
    sampled_items = [tracklet.items[i] for i in positions]
    sampled_frame_idxs = tuple(it.frame_idx for it in sampled_items)

    frames = video.get_batch(list(sampled_frame_idxs))
    crops_pil = []
    for it, frame in zip(sampled_items, frames):
        crop = _crop_rgb(frame, it.detection)
        if crop.size == 0 or min(crop.shape[:2]) < 8:
            crops_pil.append(None)
        else:
            crops_pil.append(Image.fromarray(crop))
    valid = tuple(c is not None for c in crops_pil)
    feats = ccip_batch_extract_features([c for c in crops_pil if c is not None]) if any(valid) \
        else None
    return TrackletFeatures(
        tracklet.scene_idx, tracklet.tracklet_id, sampled_frame_idxs, valid, feats,
    )


def min_distances_to_refs(feats: np.ndarray, ref_features: list[np.ndarray]) -> np.ndarray:
    """Per-sample minimum CCIP distance to any reference, in ONE metric-network call.

    ``ccip_difference(a, b)`` is ``ccip_batch_differences([a, b])[0, 1]``: running
    the metric network once on ``[samples..., refs...]`` and reading the
    ``samples x refs`` block gives the same pairs (sample first, reference second)
    with 1 call instead of ``samples * refs``.
    """
    import os

    from imgutils.metrics import ccip_batch_differences, ccip_difference

    if os.environ.get("NEME_CCIP_PAIRWISE", "").strip().lower() in {"1", "true", "yes", "on"}:
        return np.array([min(float(ccip_difference(f, r)) for r in ref_features) for f in feats])
    n = len(feats)
    stacked = [*list(feats), *ref_features]
    block = np.asarray(ccip_batch_differences(stacked))[:n, n:]
    return block.min(axis=1)


class Identifier:
    """Holds reference embeddings and scores tracklets against them."""

    def __init__(self, *, ref_paths: list[Path], cfg: IdentifyConfig):
        self.cfg = cfg
        self._ref_features: list[np.ndarray] = []
        self._ref_paths: list[Path] = []
        self._load_refs(ref_paths)

    def _load_refs(self, paths: list[Path]) -> None:
        from imgutils.metrics import ccip_extract_feature

        if not paths:
            raise ValueError("No reference images provided")
        bad: list[str] = []
        for p in paths:
            p = Path(p)
            try:
                img = load_ref_rgb(p)
                feat = ccip_extract_feature(img)
            except RefLoadError as exc:
                # Skip it, but never silently: collected and reported below.
                logger.error("reference image skipped: %s", exc)
                bad.append(str(exc))
                continue
            self._ref_features.append(feat)
            self._ref_paths.append(p)
        if bad and not self._ref_features:
            raise RefLoadError(
                "none of the reference images could be read:\n  " + "\n  ".join(bad)
            )
        self.skipped_refs = tuple(bad)
        if bad:
            logger.warning(
                "%d of %d reference image(s) unusable and ignored: %s",
                len(bad), len(paths), "; ".join(bad),
            )

    @property
    def num_references(self) -> int:
        return len(self._ref_features)

    def reference_paths(self) -> tuple[Path, ...]:
        return tuple(self._ref_paths)

    def reference_features(self) -> list[np.ndarray]:
        """Return reference CCIP feature vectors. Used by frame_select.py for ranking."""
        return list(self._ref_features)

    def distance(self, crop_rgb: np.ndarray) -> float:
        """Minimum CCIP distance from a single body-crop to any reference."""
        from imgutils.metrics import ccip_difference, ccip_extract_feature

        if crop_rgb.size == 0 or min(crop_rgb.shape[:2]) < 8:
            return float("inf")
        feat = ccip_extract_feature(Image.fromarray(crop_rgb))
        dists = [ccip_difference(feat, r) for r in self._ref_features]
        return float(min(dists))

    def score_tracklet(self, tracklet: Tracklet, video: Video) -> TrackletScore:
        """Sample evenly across the tracklet, embed each, return median distance."""
        return self.score_features(extract_tracklet_features(tracklet, video, self.cfg))

    def score_features(self, tf: TrackletFeatures) -> TrackletScore:
        """Score already-extracted tracklet features against this character's references."""
        n = len(tf.sampled_frame_idxs)
        if n == 0:
            return TrackletScore(
                scene_idx=tf.scene_idx, tracklet_id=tf.tracklet_id,
                median_distance=float("inf"), per_sample_distances=(),
                sampled_frame_idxs=(), verdict=Verdict.REJECT,
            )
        per_sample = [float("inf")] * n
        if tf.features is not None and len(tf.features):
            dists = iter(min_distances_to_refs(tf.features, self._ref_features))
            for i, ok in enumerate(tf.valid):
                if ok:
                    per_sample[i] = float(next(dists))
        median = float(np.median(per_sample))
        return TrackletScore(
            scene_idx=tf.scene_idx, tracklet_id=tf.tracklet_id,
            median_distance=median, per_sample_distances=tuple(per_sample),
            sampled_frame_idxs=tf.sampled_frame_idxs, verdict=self._classify(median),
        )

    def _classify(self, distance: float) -> Verdict:
        if distance <= self.cfg.body_max_distance_strict:
            return Verdict.KEEP_HIGH
        if distance <= self.cfg.body_max_distance_loose:
            return Verdict.KEEP_MEDIUM
        return Verdict.REJECT


@dataclass(frozen=True)
class RoutedTrackletScore:
    """Per-tracklet routing decision in a multi-character extraction.

    ``character_slug`` is the winning character's slug (lowest median CCIP
    distance) or ``None`` when no character met the loose threshold. ``score``
    is the winning character's :class:`TrackletScore`. ``per_character`` keeps
    the full table around for diagnostics — the WS broadcaster surfaces it so
    the user can see why a tracklet went to A instead of B.
    """
    character_slug: str | None
    score: TrackletScore
    per_character: dict[str, TrackletScore]
    features: TrackletFeatures | None = None


class MultiCharacterRouter:
    """Identifies a tracklet against every character's references and routes
    it to the best-matching one (or rejects it).

    Composition of N :class:`Identifier` instances rather than a redesign of
    the single-character one — the per-character contract is unchanged, and
    a project with one character produces output identical (modulo the
    routing wrapper) to the pre-multi-character pipeline.

    Empty character lists in the input map are silently skipped — a project
    can carry a character with zero refs (e.g. a placeholder added before
    the user uploads ref images), and that character simply doesn't compete
    in the routing.
    """

    def __init__(
        self,
        *,
        refs_by_slug: dict[str, list[Path]],
        cfg: IdentifyConfig,
    ) -> None:
        self.cfg = cfg
        self._identifiers: dict[str, Identifier] = {}
        for slug, paths in refs_by_slug.items():
            if not paths:
                continue
            self._identifiers[slug] = Identifier(ref_paths=paths, cfg=cfg)

    @property
    def slugs(self) -> tuple[str, ...]:
        return tuple(self._identifiers.keys())

    def reference_features(self, slug: str) -> list[np.ndarray]:
        return self._identifiers[slug].reference_features()

    def route_tracklet(self, tracklet: Tracklet, video: Video) -> RoutedTrackletScore:
        """Score the tracklet against every character; return the winner.

        Lowest median distance wins. If the winner's verdict is REJECT (no
        character met the loose threshold), ``character_slug`` is ``None``
        and the caller should treat the tracklet as rejected.
        """
        tf = extract_tracklet_features(tracklet, video, self.cfg)
        if not self._identifiers:
            empty_score = TrackletScore(
                scene_idx=tracklet.scene_idx, tracklet_id=tracklet.tracklet_id,
                median_distance=float("inf"), per_sample_distances=(),
                sampled_frame_idxs=(), verdict=Verdict.REJECT,
            )
            return RoutedTrackletScore(
                character_slug=None, score=empty_score, per_character={}, features=tf,
            )

        scores: dict[str, TrackletScore] = {
            slug: ident.score_features(tf)
            for slug, ident in self._identifiers.items()
        }
        winner_slug = min(scores, key=lambda s: scores[s].median_distance)
        winner_score = scores[winner_slug]
        if winner_score.verdict == Verdict.REJECT:
            return RoutedTrackletScore(
                character_slug=None, score=winner_score, per_character=scores, features=tf,
            )
        return RoutedTrackletScore(
            character_slug=winner_slug, score=winner_score, per_character=scores, features=tf,
        )

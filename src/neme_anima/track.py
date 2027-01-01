"""Per-scene tracking with ByteTrack (``bytetrack.ByteTrackCore``, no supervision).

Tracklet IDs are scoped to a single scene: a fresh tracker is constructed for each
scene so identities never persist across hard cuts.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from neme_anima.bytetrack import ByteTrackCore
from neme_anima.config import TrackConfig
from neme_anima.detect import Detection, FrameDetections


@dataclass(frozen=True)
class TrackedDetection:
    """A person detection labelled with its tracklet identity."""
    scene_idx: int
    tracklet_id: int
    frame_idx: int
    detection: Detection


@dataclass(frozen=True)
class Tracklet:
    """One continuous appearance of a (presumably single) character within a scene."""
    scene_idx: int
    tracklet_id: int
    items: tuple[TrackedDetection, ...]  # ordered by frame_idx ascending

    @property
    def start_frame(self) -> int:
        return self.items[0].frame_idx

    @property
    def end_frame(self) -> int:
        return self.items[-1].frame_idx

    @property
    def num_frames(self) -> int:
        return len(self.items)

    def duration_seconds(self, fps: float) -> float:
        return (self.end_frame - self.start_frame + 1) / fps if fps > 0 else 0.0


def effective_track_fps(video_fps: float, stride: int) -> float:
    """Laju langkah tracker: fps video dibagi ``frame_stride``.

    Tracker hanya melihat setiap ``stride``-frame, jadi ``track_buffer`` (langkah
    pada 30 fps) harus dihitung terhadap laju itu. v4 memakai ``round(fps)`` dan
    membuat buffer ~4 dtk, bukan ~1 dtk. ``NEME_TRACK_LEGACY_FPS=1`` mengembalikan v4.
    """
    if os.environ.get("NEME_TRACK_LEGACY_FPS", "").strip() not in ("", "0"):
        return float(int(round(video_fps)) or 30)
    if video_fps <= 0:
        return 30.0
    return video_fps / max(1, int(stride))


def make_tracker(config: TrackConfig) -> ByteTrackCore:
    return ByteTrackCore(
        track_activation_threshold=config.track_thresh,
        minimum_matching_threshold=config.match_thresh,
        frame_rate=config.frame_rate,
        lost_track_buffer=config.track_buffer,
        minimum_consecutive_frames=1,
    )


def track_scene(
    scene_idx: int,
    scene_frames: list[FrameDetections],
    config: TrackConfig,
) -> list[Tracklet]:
    """Run ByteTrack on the person detections of all frames in one scene.

    ``config.frame_rate`` is the tracker step rate (see ``effective_track_fps``).
    Returns a list of tracklets. Tracklet ids are unique within the scene only.
    """
    tracker = make_tracker(config)
    items_by_id: dict[int, list[TrackedDetection]] = {}

    for fd in scene_frames:
        persons = fd.persons
        if persons:
            xyxy = np.array([[p.x1, p.y1, p.x2, p.y2] for p in persons], dtype=np.float64)
            scores = np.array([p.score for p in persons], dtype=np.float64)
        else:
            # Advance the tracker even with no detections so lost-time is counted.
            xyxy, scores = np.empty((0, 4)), np.empty(0)
        ids = tracker.update(xyxy, scores)
        for k, tid in enumerate(ids):
            if tid < 0:
                continue
            items_by_id.setdefault(int(tid), []).append(
                TrackedDetection(
                    scene_idx=scene_idx, tracklet_id=int(tid),
                    frame_idx=fd.frame_idx, detection=persons[k],
                )
            )

    tracklets: list[Tracklet] = []
    for tid, items in items_by_id.items():
        items.sort(key=lambda x: x.frame_idx)
        if len(items) < config.min_tracklet_len:
            continue
        tracklets.append(Tracklet(scene_idx=scene_idx, tracklet_id=tid, items=tuple(items)))
    tracklets.sort(key=lambda t: (t.start_frame, t.tracklet_id))
    return tracklets

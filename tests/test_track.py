"""Smoke tests for track.py — synthesize fake detections moving across frames,
verify ByteTrack assigns consistent tracklet IDs and they reset across scenes.
"""

from __future__ import annotations

from neme_anima.config import TrackConfig
from neme_anima.detect import Detection, DetectionKind, FrameDetections
from neme_anima.track import track_scene


def _person(x: int, y: int, w: int = 80, h: int = 200, score: float = 0.9) -> Detection:
    return Detection(
        kind=DetectionKind.PERSON,
        x1=x, y1=y, x2=x + w, y2=y + h,
        label="person", score=score,
    )


def _frame(idx: int, persons: list[Detection]) -> FrameDetections:
    return FrameDetections(frame_idx=idx, persons=tuple(persons), faces=())


def test_track_one_person_steady_across_frames():
    """A single person walks 4 px/frame across 20 frames → one tracklet."""
    cfg = TrackConfig(min_tracklet_len=3)
    frames = [_frame(i, [_person(100 + 4 * i, 200)]) for i in range(20)]
    tracklets = track_scene(scene_idx=0, scene_frames=frames, config=cfg)
    assert len(tracklets) == 1
    t = tracklets[0]
    assert t.scene_idx == 0
    assert t.num_frames >= 18  # ByteTrack typically takes 1-2 frames to confirm
    assert t.start_frame >= 0


def test_track_two_separated_people():
    """Two people on opposite sides of the frame → two tracklets, distinct IDs."""
    cfg = TrackConfig(min_tracklet_len=3)
    frames = [
        _frame(i, [_person(100 + 2 * i, 200), _person(800 - 2 * i, 200)])
        for i in range(20)
    ]
    tracklets = track_scene(scene_idx=0, scene_frames=frames, config=cfg)
    assert len(tracklets) == 2
    ids = {t.tracklet_id for t in tracklets}
    assert len(ids) == 2


def test_track_scene_index_propagates():
    cfg = TrackConfig(min_tracklet_len=2)
    frames = [_frame(i, [_person(100, 200)]) for i in range(10)]
    tracklets = track_scene(scene_idx=7, scene_frames=frames, config=cfg)
    assert tracklets
    assert all(t.scene_idx == 7 for t in tracklets)
    assert all(item.scene_idx == 7 for t in tracklets for item in t.items)


def test_track_handles_frames_with_no_detections():
    """Mid-scene drop in detections shouldn't crash the tracker."""
    cfg = TrackConfig(min_tracklet_len=2)
    frames = []
    for i in range(20):
        if 8 <= i <= 10:
            frames.append(_frame(i, []))
        else:
            frames.append(_frame(i, [_person(100 + 2 * i, 200)]))
    tracklets = track_scene(scene_idx=0, scene_frames=frames, config=cfg)
    # Track may be a single tracklet (recovered) or two short ones — either is fine,
    # we just want no crash and at least one tracklet.
    assert len(tracklets) >= 1


def test_track_tracklet_ids_independent_across_scenes():
    """Running track_scene twice with different scene_idx keeps both IDs valid;
    the values may collide (each scene gets its own ByteTrack), but downstream code
    differentiates by (scene_idx, tracklet_id)."""
    cfg = TrackConfig(min_tracklet_len=2)
    frames_a = [_frame(i, [_person(100 + 2 * i, 200)]) for i in range(10)]
    frames_b = [_frame(100 + i, [_person(100 + 2 * i, 200)]) for i in range(10)]
    a = track_scene(scene_idx=0, scene_frames=frames_a, config=cfg)
    b = track_scene(scene_idx=1, scene_frames=frames_b, config=cfg)
    assert a and b
    keys_a = {(t.scene_idx, t.tracklet_id) for t in a}
    keys_b = {(t.scene_idx, t.tracklet_id) for t in b}
    assert keys_a.isdisjoint(keys_b)  # composite key always differs


def test_track_scene_does_not_import_supervision():
    import subprocess
    import sys

    code = (
        "import sys; from neme_anima import track, bytetrack; "
        "sys.exit(1 if 'supervision' in sys.modules else 0)"
    )
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_track_scene_emits_no_warnings():
    import warnings

    cfg = TrackConfig(min_tracklet_len=3, frame_rate=6.0)
    frames = [_frame(i, [_person(100 + 4 * i, 200)]) for i in range(12)]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert track_scene(0, frames, cfg)


def test_each_detection_keeps_its_own_box():
    """Ids come from the association itself: the item holds the exact input Detection."""
    cfg = TrackConfig(min_tracklet_len=2, frame_rate=6.0)
    frames = [_frame(i, [_person(100 + 3 * i, 200), _person(900 - 3 * i, 200)]) for i in range(10)]
    for t in track_scene(0, frames, cfg):
        src = {f.frame_idx: f.persons for f in frames}
        assert all(it.detection in src[it.frame_idx] for it in t.items)


# ----------------------------------------------------------- Fase 2: fps efektif


def test_effective_fps_divides_by_stride(monkeypatch):
    from neme_anima.track import effective_track_fps

    monkeypatch.delenv("NEME_TRACK_LEGACY_FPS", raising=False)
    assert effective_track_fps(24.0, 4) == 6.0
    assert abs(effective_track_fps(23.976, 4) - 5.994) < 1e-9
    assert effective_track_fps(30.0, 1) == 30.0
    assert effective_track_fps(24.0, 0) == 24.0  # stride is clamped to >= 1
    assert effective_track_fps(0.0, 4) == 30.0  # unknown fps


def test_legacy_fps_switch_restores_v4(monkeypatch):
    from neme_anima.track import effective_track_fps

    monkeypatch.setenv("NEME_TRACK_LEGACY_FPS", "1")
    assert effective_track_fps(23.976, 4) == 24.0
    monkeypatch.setenv("NEME_TRACK_LEGACY_FPS", "0")
    assert abs(effective_track_fps(23.976, 4) - 5.994) < 1e-9


def _gap_frames(gap_steps: int):
    frames = [_frame(i, [_person(100 + 2 * i, 200)]) for i in range(6)]
    frames += [_frame(6 + k, []) for k in range(gap_steps)]
    frames += [_frame(6 + gap_steps + i, [_person(100 + 2 * (6 + gap_steps + i), 200)])
               for i in range(6)]
    return frames


def test_lost_buffer_depends_on_effective_fps():
    """A 12-step gap rejoins when the buffer is v4-sized (24 steps) but splits
    at the corrected rate (5 steps) -- the Fase 2 behaviour change."""
    legacy = TrackConfig(min_tracklet_len=3, frame_rate=24.0)
    fixed = TrackConfig(min_tracklet_len=3, frame_rate=5.994)
    assert len(track_scene(0, _gap_frames(12), legacy)) == 1
    assert len(track_scene(0, _gap_frames(12), fixed)) == 2
    # a short gap (3 steps) still rejoins at the corrected rate
    assert len(track_scene(0, _gap_frames(3), fixed)) == 1

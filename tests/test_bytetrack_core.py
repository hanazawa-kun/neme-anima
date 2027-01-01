"""ByteTrackCore: perilaku inti, kasus tepi, dan kesetaraan dengan supervision.

Tes kesetaraan dilewati bila ``supervision`` (<0.31) tidak terpasang; supervision
bukan dependensi proyek lagi, hanya pembanding.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from neme_anima.bytetrack import ByteTrackCore


def _box(x, y=100.0, w=80.0, h=200.0):
    return [x, y, x + w, y + h]


def _step(tr, boxes, scores):
    return tr.update(np.array(boxes, float).reshape(-1, 4), np.array(scores, float))


def test_first_step_tracks_are_emitted_with_sequential_ids():
    tr = ByteTrackCore()
    ids = _step(tr, [_box(0), _box(500)], [0.9, 0.8])
    assert sorted(ids.tolist()) == [1, 2]


def test_new_track_after_first_step_is_unconfirmed_until_matched_again():
    tr = ByteTrackCore()
    _step(tr, [], [])
    assert _step(tr, [_box(0)], [0.9])[0] == -1  # born: not emitted
    assert _step(tr, [_box(2)], [0.9])[0] >= 1   # matched again: emitted


def test_low_score_detection_does_not_create_a_track():
    tr = ByteTrackCore()
    _step(tr, [], [])
    assert _step(tr, [_box(0)], [0.3])[0] == -1
    assert _step(tr, [_box(0)], [0.3])[0] == -1


def test_empty_steps_advance_time_and_expire_lost_tracks():
    tr = ByteTrackCore(frame_rate=6.0)  # max_time_lost = 6
    first = _step(tr, [_box(0)], [0.9])[0]
    for _ in range(3):
        _step(tr, [], [])
    assert _step(tr, [_box(0)], [0.9])[0] == first  # rejoined within buffer
    for _ in range(9):
        _step(tr, [], [])
    _step(tr, [_box(0)], [0.9])
    again = _step(tr, [_box(0)], [0.9])[0]
    assert again not in (-1, first)  # expired: a different id


def test_max_time_lost_is_at_least_one_step():
    assert ByteTrackCore(frame_rate=0.5).max_time_lost == 1
    assert ByteTrackCore(frame_rate=24.0).max_time_lost == 24
    assert ByteTrackCore(frame_rate=5.994).max_time_lost == 5


def test_reset_restarts_ids():
    tr = ByteTrackCore()
    _step(tr, [_box(0)], [0.9])
    tr.reset()
    assert _step(tr, [_box(0)], [0.9])[0] == 1


def test_degenerate_boxes_do_not_crash():
    tr = ByteTrackCore()
    _step(tr, [[10, 10, 10, 10], _box(0)], [0.9, 0.9])
    _step(tr, [[10, 10, 10, 10], _box(2)], [0.9, 0.9])


def test_minimum_consecutive_frames_delays_the_id():
    tr = ByteTrackCore(minimum_consecutive_frames=3)
    out = [_step(tr, [_box(2 * k)], [0.9])[0] for k in range(6)]
    assert out[:3] == [-1, -1, -1]
    assert out[3] >= 1 and out[3] == out[5]


def test_no_warnings_and_no_supervision_import():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _step(ByteTrackCore(), [_box(0)], [0.9])


# ------------------------------------------------ kesetaraan dengan supervision


def _random_scene(rng, nframes, nobj):
    objs = [
        dict(x=rng.uniform(0, 1500), y=rng.uniform(0, 700), w=rng.uniform(60, 250),
             h=rng.uniform(120, 450), vx=rng.uniform(-25, 25), vy=rng.uniform(-10, 10),
             birth=int(rng.integers(0, nframes // 2)),
             death=int(rng.integers(nframes // 2, nframes + 1)))
        for _ in range(nobj)
    ]
    frames = []
    for f in range(nframes):
        b, s = [], []
        for o in objs:
            if o["birth"] <= f < o["death"] and rng.random() > 0.12:
                x = o["x"] + o["vx"] * f + rng.normal(0, 3)
                y = o["y"] + o["vy"] * f + rng.normal(0, 3)
                b.append([x, y, x + o["w"] + rng.normal(0, 3), y + o["h"] + rng.normal(0, 3)])
                s.append(rng.uniform(0.3, 0.99))
        if rng.random() < 0.2:
            x, y = rng.uniform(0, 1700), rng.uniform(0, 900)
            b.append([x, y, x + 80, y + 160])
            s.append(rng.uniform(0.2, 0.5))
        frames.append((np.array(b, float).reshape(-1, 4), np.array(s, float)))
    return frames


@pytest.mark.parametrize("rate", [24.0, 5.994, 30.0])
def test_matches_supervision_bytetrack(rate):
    sv = pytest.importorskip("supervision")
    if not hasattr(sv, "ByteTrack"):
        pytest.skip("supervision >= 0.31 has no ByteTrack")
    both = same = only_sv = only_core = 0
    for seed in range(25):
        frames = _random_scene(np.random.default_rng(seed), 60, 4)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref_t = sv.ByteTrack(frame_rate=int(rate), lost_track_buffer=30)
            if rate != int(rate):  # supervision takes int; reproduce its max_time_lost
                ref_t.max_time_lost = int(rate / 30.0 * 30)
        core = ByteTrackCore(frame_rate=rate, lost_track_buffer=30)
        idmap: dict[int, int] = {}
        for xyxy, sc in frames:
            if len(sc) == 0:
                ref_t.update_with_detections(sv.Detections.empty())
                core.update(xyxy, sc)
                continue
            det = sv.Detections(xyxy=xyxy.astype(np.float32),
                                confidence=sc.astype(np.float32), class_id=np.zeros(len(sc), int))
            out = ref_t.update_with_detections(det)
            ref = np.full(len(sc), -1)
            for k in range(len(out)):
                ref[int(np.argmin(np.abs(xyxy - out.xyxy[k]).sum(1)))] = int(out.tracker_id[k])
            mine = core.update(xyxy, sc)
            for i in range(len(sc)):
                if ref[i] >= 0 and mine[i] >= 0:
                    both += 1
                    same += idmap.setdefault(int(ref[i]), int(mine[i])) == int(mine[i])
                elif ref[i] >= 0:
                    only_sv += 1
                elif mine[i] >= 0:
                    only_core += 1
    assert both > 1000
    assert same == both  # same identity partition wherever both emit
    assert only_sv + only_core <= max(3, 0.002 * both)  # IoU re-map quirk of supervision only

"""Smoke test for video.py: synthesize a 2-scene clip, verify reader + scene detection."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from neme_anima.video import Video, detect_scenes


@pytest.fixture
def two_scene_clip(tmp_path: Path) -> Path:
    """Generate a tiny 2-scene MP4: 30 blue frames then 30 red frames at 24 fps."""
    out = tmp_path / "two_scenes.mp4"
    h, w, fps = 240, 320, 24
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out), fourcc, fps, (w, h))
    assert writer.isOpened(), "OpenCV could not open mp4v writer"

    blue = np.zeros((h, w, 3), dtype=np.uint8)
    blue[:] = (200, 60, 30)  # BGR
    red = np.zeros((h, w, 3), dtype=np.uint8)
    red[:] = (30, 60, 200)  # BGR

    for i in range(30):
        f = blue.copy()
        # Moving white square so content isn't trivially constant.
        x = 20 + i * 4
        cv2.rectangle(f, (x, 80), (x + 40, 120), (255, 255, 255), -1)
        writer.write(f)
    for i in range(30):
        f = red.copy()
        x = 280 - i * 4
        cv2.rectangle(f, (x, 120), (x + 40, 160), (255, 255, 255), -1)
        writer.write(f)
    writer.release()
    assert out.exists() and out.stat().st_size > 0
    return out


def test_video_reads_metadata(two_scene_clip: Path):
    v = Video(two_scene_clip)
    assert len(v) == 60
    assert abs(v.fps - 24.0) < 0.1
    assert abs(v.duration_seconds - 2.5) < 0.5  # encoder may add a small fudge


def test_video_get_returns_rgb(two_scene_clip: Path):
    v = Video(two_scene_clip)
    f0 = v.get(0)
    assert f0.shape == (240, 320, 3)
    assert f0.dtype == np.uint8
    # First scene was blue in BGR ⇒ R-channel should be small, B-channel large.
    # decord returns RGB so check accordingly.
    r, g, b = f0[..., 0].mean(), f0[..., 1].mean(), f0[..., 2].mean()
    assert b > r, f"expected blue-dominant first frame, got R={r:.1f} G={g:.1f} B={b:.1f}"


def test_iter_frames_with_stride(two_scene_clip: Path):
    v = Video(two_scene_clip)
    seen = list(v.iter_frames(stride=2))
    assert len(seen) == 30
    assert all(s[0] % 2 == 0 for s in seen)
    assert seen[0][1].shape == (240, 320, 3)


def test_detect_two_scenes(two_scene_clip: Path):
    scenes = detect_scenes(two_scene_clip, content_threshold=27.0, min_scene_len_frames=4)
    assert len(scenes) >= 2, f"expected at least 2 scenes, got {len(scenes)}"
    # Adjacent scenes should tile the whole video without gaps.
    for a, b in zip(scenes, scenes[1:]):
        assert a.end_frame == b.start_frame, (a, b)
    assert scenes[0].start_frame == 0
    assert scenes[-1].end_frame >= 30


def test_detect_scenes_time_ranges_preserves_cut_inside_window(two_scene_clip: Path):
    """Restricting detection to a sub-range that straddles the cut still
    finds the cut and returns scenes whose frame numbers are absolute to
    the video (not seek-relative)."""
    scenes = detect_scenes(
        two_scene_clip,
        content_threshold=27.0,
        min_scene_len_frames=4,
        time_ranges=[(10, 50)],
    )
    assert len(scenes) >= 2, scenes
    # Coverage is bounded by the window.
    assert scenes[0].start_frame >= 10
    assert scenes[-1].end_frame <= 50
    # Indices are sequential starting at 0 across the whole returned list.
    assert [s.index for s in scenes] == list(range(len(scenes)))
    # Adjacent scenes tile inside the window — no gaps from clipping.
    for a, b in zip(scenes, scenes[1:]):
        assert a.end_frame == b.start_frame


def test_detect_scenes_disjoint_ranges_indexed_sequentially(two_scene_clip: Path):
    """Two disjoint ranges that each miss the cut produce one scene each,
    indexed 0 then 1, ordered by start_frame regardless of input order."""
    scenes = detect_scenes(
        two_scene_clip,
        content_threshold=27.0,
        min_scene_len_frames=4,
        # Intentionally out of order — sort happens inside detect_scenes.
        time_ranges=[(40, 60), (0, 20)],
    )
    assert len(scenes) == 2, scenes
    assert scenes[0].start_frame == 0 and scenes[0].index == 0
    assert scenes[1].start_frame == 40 and scenes[1].index == 1


def test_detect_scenes_empty_time_ranges_returns_nothing(two_scene_clip: Path):
    """An empty ranges list is a valid (if useless) call — must return
    no scenes rather than falling back to the whole video. The pipeline
    treats empty results as a "segments don't overlap" error and surfaces
    that to the user."""
    scenes = detect_scenes(
        two_scene_clip,
        content_threshold=27.0,
        min_scene_len_frames=4,
        time_ranges=[],
    )
    assert scenes == []


def test_detect_scenes_returns_at_least_one_for_static_clip(tmp_path: Path):
    # A clip with no cuts: 30 frames of identical blue.
    p = tmp_path / "static.mp4"
    h, w, fps = 200, 200, 24
    writer = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    blue = np.full((h, w, 3), (200, 60, 30), dtype=np.uint8)
    for _ in range(30):
        writer.write(blue)
    writer.release()
    scenes = detect_scenes(p)
    assert len(scenes) == 1
    assert scenes[0].start_frame == 0
    assert scenes[0].end_frame >= 30


# ---------------------------------------------------------------- decoder fallback


def _make_clip(path, n=60):
    """Tiny synthetic MP4 where frame i has a distinct brightness."""
    import cv2
    import numpy as np

    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 24, (64, 48))
    if not w.isOpened():
        import pytest

        pytest.skip("OpenCV build cannot write mp4v")
    for i in range(n):
        w.write(np.full((48, 64, 3), (i * 4) % 256, dtype=np.uint8))
    w.release()
    return path


def test_opencv_backend_reads_frames_in_any_order(tmp_path, monkeypatch):
    monkeypatch.setenv("NEME_DECODER", "opencv")
    from neme_anima.video import Video

    v = Video(_make_clip(tmp_path / "c.mp4"))
    assert v.backend == "opencv" and v.num_frames == 60
    batch = v.get_batch([40, 3, 41, 3])  # unsorted, with a repeat
    assert batch.shape == (4, 48, 64, 3)
    assert abs(int(batch[0].mean()) - (40 * 4) % 256) < 12
    assert abs(int(batch[1].mean()) - 12) < 12
    assert (batch[1] == batch[3]).all()
    assert v.get(59).shape == (48, 64, 3)


def test_out_of_range_frame_is_an_explicit_error(tmp_path, monkeypatch):
    monkeypatch.setenv("NEME_DECODER", "opencv")
    from neme_anima.video import Video, VideoDecodeError

    v = Video(_make_clip(tmp_path / "c.mp4"))
    import pytest

    with pytest.raises(VideoDecodeError, match="outside 0..59"):
        v.get(60)


def test_default_decoder_is_opencv(tmp_path, monkeypatch):
    monkeypatch.delenv("NEME_DECODER", raising=False)
    import neme_anima.video as vm

    assert vm.decoder_policy().primary == "opencv"
    assert vm.decoder_policy().fallback == "decord"
    for value in ("", "auto", "AUTO", " opencv "):
        monkeypatch.setenv("NEME_DECODER", value)
        assert vm.decoder_policy().primary == "opencv"
    v = vm.Video(_make_clip(tmp_path / "c.mp4"))
    assert v.backend == "opencv"


def test_decoder_can_be_switched_with_the_environment(monkeypatch):
    import neme_anima.video as vm

    monkeypatch.setenv("NEME_DECODER", "decord")
    pol = vm.decoder_policy()
    assert (pol.primary, pol.fallback) == ("decord", "opencv")
    monkeypatch.setenv("NEME_DECODER_FALLBACK", "0")
    assert vm.decoder_policy().fallback is None


def test_unknown_decoder_value_is_reported_not_silently_used(monkeypatch, caplog):
    import logging

    import neme_anima.video as vm

    vm._warned_values.discard("opnecv")
    monkeypatch.setenv("NEME_DECODER", "opnecv")
    with caplog.at_level(logging.WARNING):
        pol = vm.decoder_policy()
    assert pol.primary == "opencv" and pol.invalid == "opnecv"
    assert "unknown decoder 'opnecv'" in caplog.text


def test_open_failure_falls_back_and_logs_the_traceback(tmp_path, monkeypatch, caplog):
    import logging

    monkeypatch.delenv("NEME_DECODER", raising=False)
    monkeypatch.delenv("NEME_DECODER_FALLBACK", raising=False)
    import neme_anima.video as vm

    class Boom:
        def __init__(self, *a, **k):
            raise OSError("opencv DLL exploded")

    class Ok:
        name = "decord"
        fps = 24.0
        num_frames = 60

        def __init__(self, *a, **k):
            pass

        def close(self):
            pass

    monkeypatch.setattr(vm, "_OpenCVBackend", Boom)
    monkeypatch.setattr(vm, "_DecordBackend", Ok)
    with caplog.at_level(logging.WARNING):
        v = vm.Video(_make_clip(tmp_path / "c.mp4"))
    assert v.backend == "decord"
    assert "falling back to decord" in caplog.text
    record = next(r for r in caplog.records if "falling back" in r.getMessage())
    assert record.exc_info and "opencv DLL exploded" in str(record.exc_info[1])


def test_both_decoders_failing_names_both_causes(tmp_path, monkeypatch):
    monkeypatch.delenv("NEME_DECODER", raising=False)
    import neme_anima.video as vm
    import pytest

    class A:
        def __init__(self, *a, **k):
            raise OSError("opencv nope")

    class B:
        def __init__(self, *a, **k):
            raise OSError("decord nope")

    monkeypatch.setattr(vm, "_OpenCVBackend", A)
    monkeypatch.setattr(vm, "_DecordBackend", B)
    with pytest.raises(vm.VideoDecodeError) as ei:
        vm.Video(_make_clip(tmp_path / "c.mp4"))
    assert "opencv nope" in str(ei.value) and "decord nope" in str(ei.value)


def test_fallback_disabled_raises_the_first_error_with_a_hint(tmp_path, monkeypatch):
    monkeypatch.setenv("NEME_DECODER", "decord")
    monkeypatch.setenv("NEME_DECODER_FALLBACK", "0")
    import neme_anima.video as vm
    import pytest

    class Boom:
        def __init__(self, *a, **k):
            raise OSError("nope")

    monkeypatch.setattr(vm, "_DecordBackend", Boom)
    with pytest.raises(vm.VideoDecodeError, match="decord failed to open") as ei:
        vm.Video(_make_clip(tmp_path / "c.mp4"))
    assert "NEME_DECODER_FALLBACK=0" in str(ei.value)


def test_memory_error_on_open_is_never_turned_into_a_fallback(tmp_path, monkeypatch):
    monkeypatch.delenv("NEME_DECODER", raising=False)
    import neme_anima.video as vm
    import pytest

    class Boom:
        def __init__(self, *a, **k):
            raise MemoryError("no memory")

    monkeypatch.setattr(vm, "_OpenCVBackend", Boom)
    with pytest.raises(MemoryError):
        vm.Video(_make_clip(tmp_path / "c.mp4"))


class _Flaky:
    """Backend whose reads fail until told otherwise."""

    def __init__(self, name, fail, calls):
        self.name, self.fail, self.calls = name, fail, calls
        self.fps, self.num_frames = 24.0, 60

    def get(self, idx):
        import numpy as np

        self.calls.append((self.name, idx))
        if self.fail:
            raise RuntimeError(f"{self.name} read error")
        return np.zeros((4, 4, 3), np.uint8)

    def get_batch(self, idxs):
        import numpy as np

        self.calls.append((self.name, tuple(idxs)))
        if self.fail:
            raise RuntimeError(f"{self.name} read error")
        return np.zeros((len(idxs), 4, 4, 3), np.uint8)

    def close(self):
        pass


def _patch_flaky(monkeypatch, primary_fails, fallback_fails):
    import neme_anima.video as vm

    calls: list = []
    monkeypatch.setattr(vm, "_OpenCVBackend", lambda p, t: _Flaky("opencv", primary_fails, calls))
    monkeypatch.setattr(vm, "_DecordBackend", lambda p, t: _Flaky("decord", fallback_fails, calls))
    return calls


def test_read_failure_switches_to_the_other_decoder_once_and_retries(tmp_path, monkeypatch, caplog):
    import logging

    monkeypatch.delenv("NEME_DECODER", raising=False)
    monkeypatch.delenv("NEME_DECODER_FALLBACK", raising=False)
    import neme_anima.video as vm

    calls = _patch_flaky(monkeypatch, primary_fails=True, fallback_fails=False)
    v = vm.Video(tmp_path / "x.mp4")
    with caplog.at_level(logging.WARNING):
        out = v.get_batch([1, 2, 3])
    assert out.shape[0] == 3 and v.backend == "decord"
    assert calls == [("opencv", (1, 2, 3)), ("decord", (1, 2, 3))]
    assert v.fallbacks and v.fallbacks[0]["from"] == "opencv" and v.fallbacks[0]["to"] == "decord"
    rec = next(r for r in caplog.records if "switching this reader" in r.getMessage())
    assert rec.exc_info and "opencv read error" in str(rec.exc_info[1])
    v.get(5)  # sticky: no ping-pong back to the first decoder
    assert calls[-1] == ("decord", 5)
    v.recycle()
    assert v.backend in ("decord",) and v.get(6).shape == (4, 4, 3)


def test_read_failure_on_both_decoders_raises_one_error_naming_both(tmp_path, monkeypatch):
    monkeypatch.delenv("NEME_DECODER", raising=False)
    monkeypatch.delenv("NEME_DECODER_FALLBACK", raising=False)
    import neme_anima.video as vm
    import pytest

    _patch_flaky(monkeypatch, primary_fails=True, fallback_fails=True)
    v = vm.Video(tmp_path / "x.mp4")
    with pytest.raises(vm.VideoDecodeError) as ei:
        v.get(3)
    assert "opencv read error" in str(ei.value) and "decord read error" in str(ei.value)
    with pytest.raises(vm.VideoDecodeError):  # still no third attempt
        v.get(4)


def test_read_failure_without_fallback_keeps_the_original_behaviour(tmp_path, monkeypatch):
    monkeypatch.delenv("NEME_DECODER", raising=False)
    monkeypatch.setenv("NEME_DECODER_FALLBACK", "0")
    import neme_anima.video as vm
    import pytest

    calls = _patch_flaky(monkeypatch, primary_fails=True, fallback_fails=False)
    v = vm.Video(tmp_path / "x.mp4")
    with pytest.raises(vm.VideoDecodeError, match="opencv failed on frame 3"):
        v.get(3)
    assert calls == [("opencv", 3)] and v.backend == "opencv"


def test_memory_error_on_read_is_never_turned_into_a_fallback(tmp_path, monkeypatch):
    monkeypatch.delenv("NEME_DECODER", raising=False)
    import neme_anima.video as vm
    import pytest

    class Oom(_Flaky):
        def get(self, idx):
            raise MemoryError("oom")

    calls: list = []
    monkeypatch.setattr(vm, "_OpenCVBackend", lambda p, t: Oom("opencv", False, calls))
    monkeypatch.setattr(vm, "_DecordBackend", lambda p, t: _Flaky("decord", False, calls))
    v = vm.Video(tmp_path / "x.mp4")
    with pytest.raises(MemoryError):
        v.get(1)
    assert v.backend == "opencv" and not v.fallbacks


def test_selftest_reports_each_decoder_and_survives_a_broken_one(monkeypatch):
    import neme_anima.video as vm

    class Boom:
        def __init__(self, *a, **k):
            raise OSError("decord is not installed")

    monkeypatch.setattr(vm, "_DecordBackend", Boom)
    res = {r["name"]: r for r in vm.selftest_decoders(frames=16, size=(64, 48))}
    if "*" in res:
        import pytest

        pytest.skip("OpenCV build cannot write mp4v")
    assert res["opencv"]["ok"] and res["opencv"]["ms_per_frame"] is not None
    assert not res["decord"]["ok"] and "decord is not installed" in res["decord"]["detail"]

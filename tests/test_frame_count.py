import shutil
import subprocess
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import typer

from neme_anima import cli, video
from neme_anima.video import Video, VideoDecodeError, detect_scenes

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


def _clip(path, *, video_s=4, audio_s=None):
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
           f"testsrc2=size=160x120:rate=24:duration={video_s}"]
    if audio_s:
        cmd += ["-f", "lavfi", "-i", f"sine=duration={audio_s}", "-c:a", "aac"]
    subprocess.run([*cmd, "-c:v", "mpeg4", "-g", "48", str(path)], check=True)
    return path


@needs_ffmpeg
@pytest.mark.parametrize("audio_s", [5, 12])
def test_longer_audio_does_not_inflate_the_frame_count(tmp_path, audio_s):
    clip = _clip(tmp_path / "tail.mkv", audio_s=audio_s)
    cap = cv2.VideoCapture(str(clip))
    assert cap.get(cv2.CAP_PROP_FRAME_COUNT) > 96
    cap.release()
    v = Video(clip, backend="opencv")
    try:
        assert v.num_frames == 96
        got = [i for i, _ in v.iter_frames(stride=2, batch_size=16)]
        assert got == list(range(0, 96, 2))
        assert v.fallbacks == []
    finally:
        v.close()


@needs_ffmpeg
def test_parallel_scenes_end_at_the_last_real_frame(tmp_path):
    clip = _clip(tmp_path / "tail.mkv", audio_s=6)
    assert detect_scenes(clip, workers=2)[-1].end_frame == 96


@needs_ffmpeg
def test_correct_count_is_kept_and_probed_once(tmp_path, monkeypatch):
    clip = _clip(tmp_path / "exact.mkv")
    calls = []
    real = video._last_decodable_count
    monkeypatch.setattr(video, "_last_decodable_count",
                        lambda *a: calls.append(a) or real(*a))
    for _ in range(3):
        v = Video(clip, backend="opencv")
        assert v.num_frames == 96
        v.close()
    assert len(calls) == 1


class _FakeCapture:
    def __init__(self, real):
        self.real, self.pos = real, 0

    def set(self, _prop, idx):
        self.pos = idx

    def read(self):
        ok = self.pos < self.real
        return ok, np.zeros((2, 2, 3), np.uint8) if ok else None

    def release(self):
        pass


@pytest.mark.parametrize("real,reported", [
    (34047, 34071), (100, 100), (99, 100), (1, 5000), (0, 50)])
def test_search_finds_the_boundary(real, reported):
    fake = SimpleNamespace(VideoCapture=lambda _: _FakeCapture(real), CAP_PROP_POS_FRAMES=1)
    assert video._last_decodable_count(fake, "x", reported) == (real or reported)


def test_one_undecodable_video_does_not_stop_the_batch():
    p = SimpleNamespace(sources=[SimpleNamespace(path=f"ep0{i}.mkv") for i in (1, 2, 3)])
    ran, done, finished = [], [], []

    def run_extract(*, source_idx, **_):
        ran.append(source_idx)
        if source_idx == 1:
            raise VideoDecodeError("boom [x]")

    with pytest.raises(typer.Exit) as exit_info:
        cli._extract_loop(p, [0, 1, 2], 2, finished, run_extract, MemoryError, done,
                          lambda _: None)
    assert exit_info.value.exit_code == 4
    assert ran == [0, 1, 2]
    assert done == [0, 2]

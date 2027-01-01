"""Fase 1.2: decoder memory governor, recyclable readers, bounded submission, log noise."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace
import warnings

import pytest

from neme_anima import perf, pipeline
from neme_anima import video as video_mod
from neme_anima.bounded import iter_bounded
from neme_anima.perf import ReaderMemoryGovernor
from neme_anima.pipeline_progress import PipelineProgress

# ---------------------------------------------------------------- iter_bounded


def test_iter_bounded_keeps_window_and_order():
    lock = threading.Lock()
    live = {"now": 0, "max": 0}

    def work(i):
        with lock:
            live["now"] += 1
            live["max"] = max(live["max"], live["now"])
        time.sleep(0.005)
        with lock:
            live["now"] -= 1
        return i

    submitted = []

    class Pool(ThreadPoolExecutor):
        def submit(self, fn, *a, **kw):
            submitted.append(a[0])
            return super().submit(fn, *a, **kw)

    with Pool(max_workers=3) as pool:
        out = []
        for r in iter_bounded(pool, work, range(60), window=4):
            out.append(r)
            # never more than window tasks submitted-but-not-yet-consumed
            assert len(submitted) - len(out) <= 4
    assert out == list(range(60))
    assert live["max"] <= 3


def test_iter_bounded_unordered_yields_everything():
    with ThreadPoolExecutor(max_workers=4) as pool:
        got = sorted(iter_bounded(pool, lambda i: i * 2, range(50), window=6, ordered=False))
    assert got == [i * 2 for i in range(50)]


def test_iter_bounded_cancels_queue_when_a_task_fails():
    ran = []

    def work(i):
        ran.append(i)
        if i == 3:
            raise RuntimeError("boom")
        time.sleep(0.01)
        return i

    with ThreadPoolExecutor(max_workers=2) as pool:
        with pytest.raises(RuntimeError, match="boom"):
            for _ in iter_bounded(pool, work, range(1000), window=4):
                pass
    assert len(ran) < 30


# ------------------------------------------------------------- Video recycling


class _FakeBackend:
    opened = 0
    closed = 0

    def __init__(self, name="decord"):
        type(self).opened += 1
        self.name = name
        self.fps = 24.0
        self.num_frames = 100

    def get(self, idx):
        return idx

    def get_batch(self, idxs):
        return list(idxs)

    def close(self):
        type(self).closed += 1


@pytest.fixture
def fake_backend(monkeypatch):
    _FakeBackend.opened = _FakeBackend.closed = 0
    chosen = []

    def make(path, threads, backend=None):
        chosen.append(backend)
        return _FakeBackend(backend or "decord")

    monkeypatch.setattr(video_mod, "_make_backend", make)
    return chosen


def test_video_recycle_reopens_lazily_from_another_thread(fake_backend):
    v = video_mod.Video(Path("x.mkv"))
    assert _FakeBackend.opened == 1
    t = threading.Thread(target=v.recycle)
    t.start()
    t.join()
    assert _FakeBackend.closed == 1 and v._be is None
    assert v.get(5) == 5  # reopened on demand
    assert _FakeBackend.opened == 2 and v.opens == 2


def test_video_recycle_can_switch_backend_and_close_is_final(fake_backend):
    v = video_mod.Video(Path("x.mkv"))
    v.recycle("opencv")
    v.get_batch([1, 2])
    assert fake_backend[-1] == "opencv" and v.backend == "opencv"
    v.close()
    with pytest.raises(video_mod.VideoDecodeError, match="closed"):
        v.get(1)
    v.recycle()  # no-op after close, must not reopen
    assert v._be is None


def test_video_readers_recycle_and_set_backend(fake_backend):
    readers = perf.VideoReaders(Path("x.mkv"), workers=2)
    vids = []

    def grab():
        vids.append(readers.get())

    ts = [threading.Thread(target=grab) for _ in range(2)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert readers.recycle() == 2 and _FakeBackend.closed == 2
    readers.set_backend("opencv")
    assert readers.backend == "opencv" and readers.recycles == 2
    for v in vids:
        v.get(1)
    assert fake_backend[-2:] == ["opencv", "opencv"]
    readers.close()


# --------------------------------------------------------------- governor logic


class _Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


class _Readers:
    backend = None

    def __init__(self, on_recycle=None):
        self.recycle_calls = 0
        self.backend_set = []
        self._on = on_recycle

    def recycle(self):
        self.recycle_calls += 1
        if self._on:
            self._on()

    def set_backend(self, name):
        self.backend_set.append(name)
        self.backend = name
        self.recycle()


def _gov(readers, mem, budget=1000.0, **kw):
    clock = _Clock()
    gov = ReaderMemoryGovernor(
        readers, budget_mb=budget, clock=clock, mem_fn=lambda: mem["mb"], **kw)
    gov.start()
    return gov, clock


def test_governor_idle_below_budget():
    mem = {"mb": 500.0}
    r = _Readers()
    gov, clock = _gov(r, mem)
    mem["mb"] = 1400.0  # +900 < 1000
    assert gov.tick(10) is False and r.recycle_calls == 0


def test_governor_recycles_when_over_budget_and_respects_interval():
    mem = {"mb": 500.0}
    r = _Readers(on_recycle=lambda: mem.update(mb=520.0))
    gov, clock = _gov(r, mem)
    mem["mb"] = 1700.0
    assert gov.tick(10) is True and r.recycle_calls == 1
    mem["mb"] = 1700.0
    clock.t += 0.5
    assert gov.tick(11) is False  # too soon
    clock.t += 2.0
    assert gov.tick(12) is True and r.recycle_calls == 2


def test_governor_effective_recycle_never_downgrades():
    mem = {"mb": 500.0}
    r = _Readers(on_recycle=lambda: mem.update(mb=520.0))  # frees almost everything
    gov, clock = _gov(r, mem)
    for _ in range(6):
        mem["mb"] = 1700.0
        clock.t += 3.0
        gov.tick()
        clock.t += 2.0
        gov.tick()
    assert gov.recycles >= 3 and gov.ineffective == 0 and not gov.downgraded
    assert r.backend_set == []


def test_governor_downgrades_to_opencv_when_recycling_frees_nothing():
    mem = {"mb": 500.0}
    r = _Readers()  # recycle frees nothing: growth is not decoder-bound
    gov, clock = _gov(r, mem)
    for step in range(8):
        mem["mb"] = 1700.0 + step
        clock.t += 3.0
        gov.tick()
    assert gov.downgraded and r.backend_set == ["opencv"]


def test_governor_gives_up_when_even_the_fallback_does_not_help():
    mem = {"mb": 500.0}
    r = _Readers()
    gov, clock = _gov(r, mem)
    for step in range(20):
        mem["mb"] = 1700.0 + step
        clock.t += 3.0
        gov.tick()
    assert gov.downgraded and not gov.enabled
    calls = r.recycle_calls
    clock.t += 5
    gov.tick()
    assert r.recycle_calls == calls  # stopped churning


def test_governor_relief_request_recycles_even_below_budget():
    mem = {"mb": 500.0}
    r = _Readers()
    gov, clock = _gov(r, mem)
    gov.request_relief()
    assert gov.tick() is True and r.recycle_calls == 1
    clock.t += 5
    assert gov.tick() is False  # one request = one recycle


def test_governor_disabled_with_zero_budget():
    mem = {"mb": 500.0}
    r = _Readers()
    gov, _ = _gov(r, mem, budget=0.0)
    mem["mb"] = 10_000.0
    assert gov.tick() is False and r.recycle_calls == 0


def test_detect_memory_budget_defaults_and_override(monkeypatch):
    monkeypatch.delenv("NEME_DETECT_MEM_GB", raising=False)
    assert perf.detect_memory_budget_mb(98304.0) == pytest.approx(7.68 * 1024, rel=1e-3)
    assert perf.detect_memory_budget_mb(16384.0) == 3 * 1024  # floor
    assert perf.detect_memory_budget_mb(500_000.0) == 10 * 1024  # cap
    monkeypatch.setenv("NEME_DETECT_MEM_GB", "0")
    assert perf.detect_memory_budget_mb(98304.0) == 0.0
    monkeypatch.setenv("NEME_DETECT_MEM_GB", "2.5")
    assert perf.detect_memory_budget_mb(98304.0) == 2.5 * 1024


# ----------------------------------------------------------- guard relief hooks


def _low_memory(monkeypatch, free_mb):
    state = {"free": free_mb}
    monkeypatch.setattr(perf, "system_memory", lambda: {
        "total_mb": 98304.0, "avail_mb": state["free"],
        "commit_total_mb": None, "commit_avail_mb": None})
    return state


def test_guard_fires_relief_callbacks_under_soft_pressure_and_traces_notes(
        monkeypatch, tmp_path):
    from neme_anima import _winenv

    monkeypatch.setattr(_winenv, "log_dir", lambda: tmp_path)
    state = _low_memory(monkeypatch, 90000.0)
    guard = perf.MemoryGuard(interval=0.2)
    guard.relief_interval_s = 0.2
    fired = []
    guard.add_relief(lambda: fired.append(1))
    guard.add_relief(lambda: (_ for _ in ()).throw(RuntimeError("bad callback")))
    guard.start()
    guard.note(frames_done=1234, reader_recycles=2)
    state["free"] = guard.soft_mb - 100
    deadline = time.time() + 5
    while len(fired) < 2 and time.time() < deadline:
        time.sleep(0.05)
    state["free"] = 90000.0
    guard.event("custom", extra=7)
    guard.stop()
    assert len(fired) >= 2  # repeated while pressure lasts, a failing callback does not stop it
    rows = [json.loads(x) for x in guard.trace_path.read_text().splitlines()]
    custom = next(r for r in rows if r.get("event") == "custom")
    assert custom["extra"] == 7 and custom["frames_done"] == 1234
    assert custom["reader_recycles"] == 2


def test_guarded_progress_exposes_guard():
    guard = perf.MemoryGuard()
    guard.enabled = False
    gp = perf.GuardedProgress(PipelineProgress(), guard)
    assert gp.memory_guard is guard


# ---------------------------------------- leaky-decoder integration (the incident)


def test_detect_parallel_stays_bounded_when_the_decoder_leaks(monkeypatch):
    """A reader that retains ~25 MB per sampled frame until it is recycled.

    Without the governor the simulated process grows without bound (as in the field
    trace: 2.3 GB -> 77 GB in 3,010 frames); with it, growth stays near the budget.
    """
    leak_mb_per_frame = 25.0
    budget_mb = 600.0
    state = {"held": 0.0, "peak": 0.0, "recycles": 0}
    lock = threading.Lock()

    class LeakyVid:
        def iter_frames(self, *, start, end, stride, batch_size):
            out = []
            for i in range(start, end, stride):
                with lock:
                    state["held"] += leak_mb_per_frame
                    state["peak"] = max(state["peak"], state["held"])
                out.append((i, None))
            return out

    class LeakyReaders:
        backend = None

        def __init__(self, path, workers):
            pass

        def get(self):
            return LeakyVid()

        def recycle(self):
            with lock:
                state["held"] = 0.0
                state["recycles"] += 1
            return 1

        def set_backend(self, name):
            self.backend = name

        def close(self):
            pass

    class Det:
        def detect_frames(self, items, with_faces=False):
            time.sleep(0.003)
            return [SimpleNamespace(frame_idx=i) for i, _ in items]

    monkeypatch.setattr(pipeline, "VideoReaders", LeakyReaders)
    monkeypatch.setattr(perf, "_proc_mem_mb", lambda: (state["held"], state["held"]))
    monkeypatch.setenv("NEME_DETECT_MEM_GB", str(budget_mb / 1024))
    monkeypatch.setattr(ReaderMemoryGovernor, "JUDGE_AFTER_S", 0.0)
    real_init = ReaderMemoryGovernor.__init__

    def fast_init(self, *a, **kw):
        kw["min_interval_s"] = 0.0
        real_init(self, *a, **kw)

    monkeypatch.setattr(ReaderMemoryGovernor, "__init__", fast_init)
    scene = SimpleNamespace(index=0, start_frame=0, end_frame=8 * 4 * 150)
    out = pipeline._detect_parallel(
        video_path=Path("x.mkv"), scenes=[scene], stride=4, detector=Det(),
        with_faces=False, workers=3, chunk=8, progress=PipelineProgress(), total_frames=1200)
    assert sum(len(v) for v in out.values()) == 1200  # nothing lost
    assert state["recycles"] >= 5
    # 1200 frames x 25 MB = 30,000 MB if never recycled; stays within a few chunks of budget
    assert state["peak"] < budget_mb + 6 * 8 * leak_mb_per_frame
    assert state["peak"] < 5000


def test_detect_parallel_works_with_readers_that_cannot_recycle(monkeypatch):
    class Vid:
        def iter_frames(self, *, start, end, stride, batch_size):
            return [(i, None) for i in range(start, end, stride)]

    class OldReaders:
        def __init__(self, path, workers):
            pass

        def get(self):
            return Vid()

        def close(self):
            pass

    class Det:
        def detect_frames(self, items, with_faces=False):
            return [SimpleNamespace(frame_idx=i) for i, _ in items]

    monkeypatch.setattr(pipeline, "VideoReaders", OldReaders)
    scene = SimpleNamespace(index=0, start_frame=0, end_frame=8 * 4 * 10)
    out = pipeline._detect_parallel(
        video_path=Path("x.mkv"), scenes=[scene], stride=4, detector=Det(),
        with_faces=False, workers=2, chunk=8, progress=PipelineProgress(), total_frames=80)
    assert sum(len(v) for v in out.values()) == 80


# ------------------------------------------------------------------- log noise


def test_tracker_has_no_supervision_warning_source():
    """Fase 2: the supervision FutureWarning cannot occur because supervision is not used."""
    from neme_anima.bytetrack import ByteTrackCore

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ByteTrackCore(frame_rate=6.0).update(
            __import__("numpy").array([[0.0, 0, 10, 20]]), __import__("numpy").array([0.9]))


def test_timecode_frames_supports_old_and_new_scenedetect():
    class New:
        frame_num = 42

    class Old:
        def get_frames(self):
            return 7

    assert video_mod.timecode_frames(New()) == 42
    assert video_mod.timecode_frames(Old()) == 7


def test_ort_log_level_defaults_to_errors_only(monkeypatch):
    from neme_anima import _winenv

    monkeypatch.delenv("NEME_ORT_LOG_LEVEL", raising=False)
    assert _winenv.ort_log_level() == 3
    monkeypatch.setenv("NEME_ORT_LOG_LEVEL", "2")
    assert _winenv.ort_log_level() == 2
    monkeypatch.setenv("NEME_ORT_LOG_LEVEL", "garbage")
    assert _winenv.ort_log_level() == 3


def test_governor_trace_label_reports_the_decoder_actually_requested(monkeypatch):
    """The memory trace said "auto" even with NEME_DECODER=opencv, so an opencv
    A/B run looked identical to the default one in the trace."""
    mem = {"mb": 500.0}
    r = _Readers()
    gov, _ = _gov(r, mem)
    monkeypatch.delenv("NEME_DECODER", raising=False)
    assert gov._decoder_label() == "opencv"  # the default decoder
    monkeypatch.setenv("NEME_DECODER", "decord")
    assert gov._decoder_label() == "decord"
    r.backend = "opencv"  # the governor's own downgrade wins over the environment
    assert gov._decoder_label() == "opencv"

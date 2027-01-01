import threading
import time

import pytest

from neme_anima import scheduler as sch
from neme_anima.scheduler import PrefetchOutcome, ScenePrefetcher, SceneKey


def key(**kw):
    base = dict(path="a.mkv", size=1, mtime_ns=1, threshold=27.0, min_len=8, ranges=None, workers=4)
    base.update(kw)
    return SceneKey(**base)


def producer_of(k, scenes, delay=0.0, gate=None):
    def run(should_cancel):
        if gate is not None:
            gate.wait(5)
        time.sleep(delay)
        return k, scenes
    return run


def test_hit_returns_the_scenes_and_reports_overlap():
    p = ScenePrefetcher()
    assert p.submit("ep2", producer_of(key(), ["s"], delay=0.3))
    time.sleep(0.5)
    out = p.take("ep2", key())
    assert out.status == "hit" and out.scenes == ["s"] and out.overlap_s > 0.1


def test_take_without_prefetch_is_none():
    assert ScenePrefetcher().take("ep2", key()).status == "none"


def test_other_parameters_are_discarded_as_stale():
    p = ScenePrefetcher()
    p.submit("ep2", producer_of(key(threshold=20.0), ["s"]))
    assert p.take("ep2", key()).status == "stale"


def test_producer_failure_is_reported_with_traceback(caplog):
    p = ScenePrefetcher()

    def boom(_c):
        raise OSError("disk gone")
    p.submit("ep2", boom)
    with caplog.at_level("ERROR"):
        out = p.take("ep2", key())
    assert out.status == "failed" and "disk gone" in out.error
    assert "Traceback" in caplog.text


def test_only_one_scan_at_a_time_is_bounded():
    p = ScenePrefetcher()
    gate = threading.Event()
    assert p.submit("ep2", producer_of(key(), [], gate=gate))
    assert p.submit("ep3", producer_of(key(), [])) is False
    assert p.busy()
    gate.set()
    assert p.take("ep2", key()).status == "hit"


def test_finished_result_for_another_episode_is_dropped():
    p = ScenePrefetcher()
    p.submit("ep2", producer_of(key(), ["old"]))
    time.sleep(0.2)
    assert p.submit("ep3", producer_of(key(), ["new"]))
    assert p.take("ep2", key()).status == "none"
    assert p.take("ep3", key()).scenes == ["new"]


def test_cancel_check_raising_in_take_cancels_the_scan():
    p = ScenePrefetcher()
    seen = {}

    def slow(should_cancel):
        for _ in range(100):
            if should_cancel():
                seen["cancelled"] = True
                raise RuntimeError("stop")
            time.sleep(0.05)
        return key(), []
    p.submit("ep2", slow)

    class Stop(Exception):
        pass

    def check():
        raise Stop
    with pytest.raises(Stop):
        p.take("ep2", key(), cancel_check=check, poll_s=0.01)
    p.shutdown(5)
    assert seen.get("cancelled")


def test_shutdown_waits_for_a_cancelled_scan():
    p = ScenePrefetcher()
    p.submit("ep2", lambda c: (time.sleep(0.2), (key(), []))[1])
    p.shutdown(5)
    assert not p.busy()


def test_overlap_limit_env_config_and_cap(monkeypatch):
    monkeypatch.delenv("NEME_OVERLAP_EPISODES", raising=False)
    assert sch.overlap_limit(0) == 2 and sch.overlap_limit(1) == 1 and sch.overlap_limit(9) == 2
    monkeypatch.setenv("NEME_OVERLAP_EPISODES", "1")
    assert sch.overlap_limit(0) == 1
    monkeypatch.setenv("NEME_OVERLAP_EPISODES", "x")
    assert sch.overlap_limit(0) == 2
    monkeypatch.setenv("NEME_OVERLAP_EPISODES", "0")
    assert sch.overlap_disabled_by_env()


def test_scene_key_changes_with_every_parameter(tmp_path):
    f = tmp_path / "v.mkv"
    f.write_bytes(b"x")
    base = sch.scene_key(f, threshold=27, min_len=8, ranges=[(0, 5)], workers=4)
    assert base == sch.scene_key(f, threshold=27, min_len=8, ranges=[(0, 5)], workers=4)
    for kw in (dict(threshold=20), dict(min_len=4), dict(ranges=None), dict(workers=2)):
        args = dict(threshold=27, min_len=8, ranges=[(0, 5)], workers=4) | kw
        assert sch.scene_key(f, **args) != base
    f.write_bytes(b"xy")
    assert sch.scene_key(f, threshold=27, min_len=8, ranges=[(0, 5)], workers=4) != base


def test_scene_scan_cancel_is_not_swallowed_by_the_serial_fallback(tmp_path, monkeypatch):
    import neme_anima.video as vm

    def parallel(*a, cancel_check=None, **k):
        raise vm.SceneScanCancelled("x")
    monkeypatch.setattr(vm, "_detect_scenes_parallel", parallel)
    monkeypatch.setattr(vm, "_detect_scenes_full", lambda *a, **k: pytest.fail("fell back"))
    with pytest.raises(vm.SceneScanCancelled):
        vm.detect_scenes(tmp_path / "x.mkv", workers=4, cancel_check=lambda: True)


def test_governor_without_alternative_decoder_gives_up_instead_of_switching():
    from neme_anima.perf import ReaderMemoryGovernor

    class R:
        backend = None
        recycles = 0
        def recycle(self): return 1
        def set_backend(self, n): pytest.fail("must not switch")

    mem = {"mb": 500.0}
    t = {"now": 0.0}
    g = ReaderMemoryGovernor(R(), budget_mb=100, min_interval_s=0, clock=lambda: t["now"],
                             mem_fn=lambda: mem["mb"], fallback_backend=None)
    g.start()
    for _ in range(6):
        mem["mb"] += 500
        t["now"] += 5
        g.tick(1)
    assert not g.enabled and not g.downgraded


def test_pipeline_start_prefetch_respects_switches(monkeypatch, tmp_path):
    from neme_anima import pipeline
    from neme_anima.config import Thresholds

    started = []
    monkeypatch.setattr(pipeline.scene_prefetcher, "submit", lambda tag, prod: started.append(tag) or True)
    monkeypatch.setattr(pipeline, "memory_is_low", lambda: False)

    class P:
        root = tmp_path
        sources = [object(), object()]
        def video_stem(self, i): return f"ep{i}"

    class Prog: 
        def note(self, **k): pass

    t = Thresholds()
    w = {"scene": 4}
    monkeypatch.delenv("NEME_OVERLAP_EPISODES", raising=False)
    assert pipeline._start_scene_prefetch(P(), 1, t, w, Prog()) is not None
    assert pipeline._start_scene_prefetch(P(), None, t, w, Prog()) is None
    assert pipeline._start_scene_prefetch(P(), 1, t, {"scene": 1}, Prog()) is None
    monkeypatch.setenv("NEME_OVERLAP_EPISODES", "1")
    assert pipeline._start_scene_prefetch(P(), 1, t, w, Prog()) is None
    monkeypatch.delenv("NEME_OVERLAP_EPISODES")
    monkeypatch.setattr(pipeline, "memory_is_low", lambda: True)
    assert pipeline._start_scene_prefetch(P(), 1, t, w, Prog()) is None
    assert len(started) == 1


def test_queue_reports_next_pending_extract_source():
    import asyncio

    from neme_anima.server.queue import JobQueue

    async def go():
        q = JobQueue(runner=lambda *a: asyncio.sleep(0))
        a = await q.submit({"kind": "extract", "project_folder": "P", "source_idx": 0})
        await q.submit({"kind": "rerun", "project_folder": "P", "video_stem": "x"})
        await q.submit({"kind": "extract", "project_folder": "Q", "source_idx": 7})
        await q.submit({"kind": "extract", "project_folder": "P", "source_idx": 3})
        assert q.next_pending_extract_source("P", current_job_id=a) == 3
        assert q.next_pending_extract_source("Z", current_job_id=a) is None

    asyncio.run(go())

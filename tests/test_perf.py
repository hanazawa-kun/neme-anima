import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import pytest

from neme_anima import perf, pipeline
from neme_anima.config import PerfConfig, Thresholds
from neme_anima.perf import resolve_workers
from neme_anima.pipeline_progress import PipelineCancelled, PipelineProgress
from neme_anima.storage.metadata import FrameRecord, MetadataLog
from neme_anima.video import CachedVideo


class _FakeVideo:
    fps = 24.0
    num_frames = 100

    def __init__(self):
        self.calls = []

    def get_batch(self, idxs):
        self.calls.append(list(idxs))
        return np.stack([np.full((4, 4, 3), i, dtype=np.uint8) for i in idxs])

    def get(self, i):
        return self.get_batch([i])[0]


def test_cached_video_decodes_each_frame_once():
    inner = _FakeVideo()
    v = CachedVideo(inner)
    a = v.get_batch([5, 1, 3])
    assert [int(x[0, 0, 0]) for x in a] == [5, 1, 3]  # caller order preserved
    v.get_batch([3, 5, 9])
    v.get(1)
    assert inner.calls == [[1, 3, 5], [9]]


def test_resolve_workers_auto_and_explicit(monkeypatch):
    monkeypatch.setattr("neme_anima.perf.cpu_threads", lambda: 20)
    w = resolve_workers(PerfConfig())
    assert w == {"scene": 6, "detect": 4, "identify": 6, "tag": 3}
    assert resolve_workers(PerfConfig(detect_workers=3))["detect"] == 3


def test_perf_roundtrips_json_and_is_not_in_cache_stamp(tmp_path):
    t = Thresholds()
    t.perf.detect_workers = 5
    p = tmp_path / "t.json"
    t.to_json(p)
    assert Thresholds.from_json(p).perf.detect_workers == 5
    from neme_anima.extraction_cache import ExtractionCacheMeta
    meta = ExtractionCacheMeta.from_thresholds(t)
    assert not hasattr(meta, "perf")  # speed knobs never invalidate the cache


def test_safe_mode_forces_single_workers(monkeypatch):
    monkeypatch.setattr("neme_anima.perf.cpu_threads", lambda: 20)
    monkeypatch.setenv("NEME_SAFE_MODE", "1")
    assert resolve_workers(PerfConfig(detect_workers=8)) == {
        "scene": 1, "detect": 1, "identify": 1, "tag": 1}


class _Recorder(PipelineProgress):
    def __init__(self):
        self.calls = []

    def stage_start(self, key, label, *, total=0, message=""):
        self.calls.append(("start", key, total))

    def stage_advance(self, key, n=1):
        self.calls.append(("advance", key, n))

    def stage_done(self, key, *, message=""):
        self.calls.append(("done", key))

    def stage_fail(self, key, error):
        self.calls.append(("fail", key, error))

    def finish(self, summary=None):
        self.calls.append(("finish", summary))


def _runs(tmp_path):
    return perf.load_runs(tmp_path / "output" / perf.PERF_LOG_NAME)


def test_profile_run_records_stages_phases_and_delegates(tmp_path, monkeypatch):
    monkeypatch.setenv("NEME_PROFILE_INTERVAL", "0.2")
    project = SimpleNamespace(root=tmp_path)
    inner = _Recorder()
    with perf.profile_run(project=project, kind="extract", progress=inner,
                          release_models=False, video_stem="ep01") as progress:
        perf.note(progress, video_stem="ep01x", tracklets=7)
        with perf.phase(progress, "ref_init"):
            time.sleep(0.05)
        progress.stage_start("detect", "Person detection", total=10)
        time.sleep(0.45)
        progress.stage_advance("detect", 4)
        progress.stage_advance("detect", 6)
        progress.stage_done("detect")
        progress.finish({"kept": 3, "rejected": 1, "label": "x"})
    assert [c[0] for c in inner.calls] == ["start", "advance", "advance", "done", "finish"]
    (run,) = _runs(tmp_path)
    assert run["status"] == "ok"
    assert run["kind"] == "extract"
    assert run["video_stem"] == "ep01x"
    assert run["release_models"] is False
    assert run["info"]["tracklets"] == 7
    assert run["info"]["kept"] == 3 and "label" not in run["info"]
    det = run["stages"]["detect"]
    assert det["items"] == 10 and det["items_total"] == 10
    assert det["items_per_s"] > 0
    assert det["first_advance_s"] >= 0.4
    assert run["phases"]["ref_init"]["sec"] >= 0.04
    assert run["untracked_s"] < run["wall_s"]
    assert run["total"]["samples"] >= 1
    assert run["total"]["rss_peak_mb"] > 0
    assert run["session"] == perf.SESSION_ID


def test_profile_run_statuses(tmp_path):
    project = SimpleNamespace(root=tmp_path)
    with pytest.raises(PipelineCancelled):
        with perf.profile_run(project=project, kind="rerun", progress=_Recorder(),
                              release_models=True, video_stem="a"):
            raise PipelineCancelled()
    with pytest.raises(RuntimeError):
        with perf.profile_run(project=project, kind="rerun", progress=_Recorder(),
                              release_models=True, video_stem="b"):
            raise RuntimeError("boom")
    assert [r["status"] for r in _runs(tmp_path)] == ["cancelled", "failed"]


def test_profile_run_pause_is_excluded_and_disabled_flag(tmp_path, monkeypatch):
    project = SimpleNamespace(root=tmp_path)

    class _Pausing(_Recorder):
        def wait_for_resume(self, *, message=""):
            time.sleep(0.2)

    with perf.profile_run(project=project, kind="extract", progress=_Pausing(),
                          release_models=True, video_stem="p") as progress:
        progress.wait_for_resume(message="x")
    (run,) = _runs(tmp_path)
    assert run["paused_s"] >= 0.19
    assert run["untracked_s"] < 0.1

    monkeypatch.setenv("NEME_PROFILE", "0")
    inner = _Recorder()
    with perf.profile_run(project=project, kind="extract", progress=inner,
                          release_models=True) as progress:
        assert getattr(progress, "profiler", None) is None
        perf.note(progress, x=1)
        with perf.phase(progress, "ref_init"):
            pass
    assert len(_runs(tmp_path)) == 1


def _run(session, stem, detect_sec, gpu, release):
    return {
        "session": session, "video_stem": stem, "wall_s": detect_sec + 1.0,
        "release_models": release,
        "paused_s": 0.0, "untracked_s": 0.5, "phases": {"ref_init": {"sec": 2.0}},
        "total": {"vram_peak_mb": 9000.0 + len(stem), "rss_peak_mb": 4000.0},
        "stages": {"detect": {
            "sec": detect_sec, "items": 100, "gpu_util_avg": gpu, "gpu_idle_frac": 0.5,
            "cpu_sys_avg": 20.0, "cpu_proc_cores_avg": 3.0, "vram_peak_mb": 8000.0,
            "rss_peak_mb": 3000.0, "first_advance_s": 4.0}},
    }


def test_select_session_and_summary():
    runs = [_run("old", "x", 1, 1, True), _run("new", "a", 10, 20.0, True),
            _run("new", "bb", 30, 60.0, False)]
    picked = perf.select_session(runs)
    assert [r["video_stem"] for r in picked] == ["a", "bb"]
    assert [r["video_stem"] for r in perf.select_session(runs, last=1)] == ["bb"]
    assert perf.select_session([]) == []
    s = perf.session_summary(picked)
    assert s["runs"] == 2 and s["wall_s"] == 42.0
    assert s["ref_init_s"] == 4.0 and s["models_released_runs"] == 1
    d = s["stages"]["detect"]
    assert d["sec"] == 40.0 and d["items"] == 200 and d["items_per_s"] == 5.0
    assert d["gpu_util_avg"] == 50.0
    assert d["vram_peak_mb"] == 8000.0
    assert s["vram_peak_mb"] == 9002.0


def _rec(frame, bbox, slug, kept=True, name=None):
    return FrameRecord(
        filename=name or f"v__s0_t0_f{frame}_{slug}", kept=kept, scene_idx=0, tracklet_id=0,
        frame_idx=frame, timestamp_seconds=0.0, bbox=bbox, ccip_distance=0.1, sharpness=1.0,
        visibility=1.0, aspect=1.0, score=1.0, video_stem="v", character_slug=slug or "default")


def test_evaluate_golden_metrics():
    box_a, box_b = (0, 0, 100, 100), (200, 0, 300, 100)
    kept = [
        _rec(100, box_a, "alice"),
        _rec(200, box_b, "alice"),
        _rec(300, box_a, "bob"),
        _rec(400, box_b, "alice"),
        _rec(900, box_a, "bob"),
    ]
    rejected = [_rec(500, box_a, None, kept=False), _rec(600, box_b, None, kept=False)]
    golden = {"tolerance_frames": 8, "min_iou": 0.3, "labels": [
        {"frame": 104, "bbox": [2, 0, 102, 100], "character": "alice"},
        {"frame": 200, "bbox": [200, 0, 300, 100], "character": "bob"},
        {"frame": 300, "bbox": [0, 0, 100, 100], "character": "bob"},
        {"frame": 400, "bbox": [200, 0, 300, 100], "character": None},
        {"frame": 500, "bbox": [0, 0, 100, 100], "character": "alice"},
        {"frame": 600, "bbox": [200, 0, 300, 100], "character": None},
        {"frame": 700, "bbox": [0, 0, 100, 100], "character": "alice"},
        {"frame": 130, "bbox": [0, 0, 100, 100], "character": "alice"},
    ]}
    r = perf.evaluate_golden(golden, kept, rejected)
    assert r["labels"] == 8
    a, b = r["characters"]["alice"], r["characters"]["bob"]
    assert (a["tp"], a["fp"], a["fn"]) == (1, 2, 3)
    assert (b["tp"], b["fp"], b["fn"]) == (1, 0, 1)
    assert b["precision"] == 1.0 and b["recall"] == 0.5
    assert r["confusion"]["alice->none"] == 3
    assert r["confusion"]["bob->alice"] == 1
    assert r["confusion"]["none->alice"] == 1
    assert r["negatives"] == 2 and r["negatives_clean"] == 1
    assert r["unlabeled_kept"] == 1
    assert r["accuracy"] == round(3 / 8, 4)


def test_golden_template_roundtrip_scores_perfect():
    kept = [_rec(10, (0, 0, 50, 50), "alice"), _rec(40, (60, 0, 110, 50), "bob")]
    rejected = [_rec(70, (0, 0, 50, 50), None, kept=False)]
    golden = perf.export_golden_template("v", kept, rejected)
    assert [x["character"] for x in golden["labels"]] == ["alice", "bob", None]
    r = perf.evaluate_golden(json.loads(json.dumps(golden)), kept, rejected)
    assert r["accuracy"] == 1.0 and r["macro_f1"] == 1.0 and r["confusion"] == {}


def test_collect_predictions_uses_files_on_disk(tmp_path):
    kept_dir, rej_dir = tmp_path / "output" / "kept", tmp_path / "output" / "rejected"
    kept_dir.mkdir(parents=True)
    rej_dir.mkdir(parents=True)
    project = SimpleNamespace(
        kept_dir=kept_dir, rejected_dir=rej_dir,
        metadata_path=tmp_path / "output" / "metadata.jsonl")
    log = MetadataLog(project.metadata_path)
    log.append(_rec(1, (0, 0, 9, 9), "alice", name="k1"))
    log.append(_rec(2, (0, 0, 9, 9), "alice", name="gone"))
    log.append(_rec(3, (0, 0, 9, 9), None, kept=False, name="r1"))
    log.append(_rec(1, (0, 0, 9, 9), None, kept=False, name="k1"))
    (kept_dir / "k1.png").write_bytes(b"x")
    (rej_dir / "r1.png").write_bytes(b"x")
    kept, rejected = perf.collect_predictions(project, "v")
    assert [r.filename for r in kept] == ["k1"]
    assert [r.filename for r in rejected] == ["r1"]


def test_cli_perf_and_golden(tmp_path):
    from typer.testing import CliRunner

    from neme_anima.cli import app
    from neme_anima.storage.project import Project

    runner = CliRunner()
    p = Project.create(tmp_path / "proj", name="proj")
    res = runner.invoke(app, ["project", "perf", str(p.root)])
    assert res.exit_code == 1
    out = p.root / "output"
    (out / perf.PERF_LOG_NAME).write_text(
        "\n".join(json.dumps(_run("s", stem, 5.0, 40.0, True)) for stem in ("ep1", "ep2")) + "\n",
        encoding="utf-8")
    res = runner.invoke(app, ["project", "perf", str(p.root)], env={"COLUMNS": "200"})
    assert res.exit_code == 0, res.output
    assert "ep1" in res.output and "detect" in res.output

    MetadataLog(p.metadata_path).append(_rec(5, (0, 0, 20, 20), "alice", name="v__k"))
    (p.kept_dir / "v__k.png").write_bytes(b"x")
    tpl = tmp_path / "labels.json"
    res = runner.invoke(app, ["project", "golden", str(p.root), "-v", "v", "--export", str(tpl)])
    assert res.exit_code == 0, res.output
    res = runner.invoke(app, ["project", "golden", str(p.root), "-v", "v", "--export", str(tpl)])
    assert res.exit_code == 1
    res = runner.invoke(app, ["project", "golden", str(p.root), "-v", "v", "--labels", str(tpl)])
    assert res.exit_code == 0, res.output
    assert "alice" in res.output
    res = runner.invoke(app, ["project", "golden", str(p.root), "-v", "v"])
    assert res.exit_code == 1


def test_run_extract_profiles_and_still_reports_failure(tmp_path, monkeypatch):
    from neme_anima import pipeline

    seen = {}

    def boom(*, project, source_idx, progress, release_models, next_source_idx=None):
        seen["profiling"] = getattr(progress, "profiler", None) is not None
        progress.stage_start("setup", "Setup")
        raise ValueError("bad source")

    monkeypatch.setattr(pipeline, "_run_extract_inner", boom)
    inner = _Recorder()
    with pytest.raises(ValueError):
        pipeline.run_extract(project=SimpleNamespace(root=tmp_path), source_idx=0,
                             progress=inner, release_models=False)
    assert seen["profiling"] is True
    assert ("fail", "setup", "ValueError: bad source") in inner.calls
    (run,) = _runs(tmp_path)
    assert run["status"] == "failed" and run["kind"] == "extract"
    assert run["release_models"] is False
    assert run["stages"]["setup"]["status"] == "failed"


def test_batch_bucket_and_pad_keep_few_shapes():
    from neme_anima._winenv import batch_bucket, pad_batch

    assert [batch_bucket(n, 16) for n in range(1, 17)] == [
        1, 2, 4, 4, 8, 8, 8, 8, 16, 16, 16, 16, 16, 16, 16, 16]
    assert batch_bucket(5, 5) == 5 and batch_bucket(3, 20) == 4 and batch_bucket(17, 20) == 20
    assert len({batch_bucket(n, 16) for n in range(1, 17)}) == 5
    x = np.ones((3, 2, 2), np.float32)
    y = pad_batch(x, 4)
    assert y.shape == (4, 2, 2) and y[:3].all() and not y[3].any()
    assert pad_batch(x, 3) is x


def _low_memory(monkeypatch, free_mb, commit_free_mb=None):
    state = {"free": free_mb}

    def fake():
        return {"total_mb": 98304.0, "avail_mb": state["free"],
                "commit_total_mb": None if commit_free_mb is None else 110000.0,
                "commit_avail_mb": commit_free_mb}

    monkeypatch.setattr(perf, "system_memory", fake)
    return state


def test_memory_guard_trips_writes_trace_and_blocks_workers(monkeypatch, tmp_path):
    from neme_anima import _winenv

    monkeypatch.setattr(_winenv, "log_dir", lambda: tmp_path)
    _low_memory(monkeypatch, 90000.0)
    guard = perf.MemoryGuard(interval=0.2, trace_interval=0.2)
    guard.start()
    guard.set_stage("detect")
    guard.check()
    state = _low_memory(monkeypatch, 500.0)
    deadline = time.time() + 5
    while guard.tripped is None and time.time() < deadline:
        time.sleep(0.05)
    assert guard.tripped is not None
    with pytest.raises(perf.MemoryPressureError, match="detect"):
        guard.check()
    guard.stop()
    lines = [json.loads(x) for x in guard.trace_path.read_text().splitlines()]
    assert lines[0]["event"] == "start" and any(r.get("event") == "TRIPPED" for r in lines)
    assert state["free"] == 500.0 and guard.summary()["tripped"]


def test_memory_guard_commit_exhaustion_trips_even_with_free_ram(monkeypatch, tmp_path):
    from neme_anima import _winenv

    monkeypatch.setattr(_winenv, "log_dir", lambda: tmp_path)
    _low_memory(monkeypatch, 60000.0, commit_free_mb=300.0)
    guard = perf.MemoryGuard(interval=0.2)
    guard.start()
    deadline = time.time() + 5
    while guard.tripped is None and time.time() < deadline:
        time.sleep(0.05)
    guard.stop()
    assert guard.tripped is not None


def test_memory_guard_soft_pressure_waits_once_then_gives_up(monkeypatch, tmp_path):
    from neme_anima import _winenv

    monkeypatch.setattr(_winenv, "log_dir", lambda: tmp_path)
    monkeypatch.setenv("NEME_MEM_SOFT_WAIT_S", "0.3")
    state = _low_memory(monkeypatch, 90000.0)
    guard = perf.MemoryGuard(interval=0.2)
    guard.start()
    state["free"] = guard.soft_mb - 100
    deadline = time.time() + 5
    while not guard._soft.is_set() and time.time() < deadline:
        time.sleep(0.05)
    t0 = time.time()
    guard.check()
    assert 0.25 <= time.time() - t0 < 2
    t1 = time.time()
    guard.check()
    assert time.time() - t1 < 0.1
    state["free"] = 90000.0
    guard.stop()


def test_guarded_progress_raises_after_trip_and_delegates(monkeypatch, tmp_path):
    guard = perf.MemoryGuard()
    guard.enabled = False
    inner = _Recorder()
    gp = perf.GuardedProgress(inner, guard)
    gp.stage_start("detect", "Detect", total=3)
    gp.stage_advance("detect", 2)
    assert inner.calls and guard._stage == "detect"
    gp.raise_if_cancelled()
    guard.tripped = "boom"
    with pytest.raises(perf.MemoryPressureError, match="boom"):
        gp.raise_if_cancelled()


def test_video_readers_close_releases_every_thread_reader(monkeypatch):
    import threading

    from neme_anima import video as video_mod

    closed = []

    class FakeVideo:
        def __init__(self, path, decode_threads=1):
            self.name = threading.current_thread().name

        def close(self):
            closed.append(self.name)

    monkeypatch.setattr(video_mod, "Video", FakeVideo)
    readers = perf.VideoReaders(Path("x.mkv"), workers=3)
    ts = [threading.Thread(target=readers.get, name=f"t{i}") for i in range(3)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    readers.get()
    readers.close()
    assert len(closed) == 4
    readers.close()
    assert len(closed) == 4


def test_detect_parallel_bounds_queue_and_cancels_pending_on_failure(monkeypatch):
    import threading

    started = []
    lock = threading.Lock()

    class FakeVid:
        def iter_frames(self, *, start, end, stride, batch_size):
            return [(i, None) for i in range(start, end, stride)]

    class FakeReaders:
        def __init__(self, path, workers):
            pass

        def get(self):
            return FakeVid()

        def close(self):
            started.append("closed")

    class FakeDetector:
        def detect_frames(self, items, with_faces=False):
            with lock:
                started.append(items[0][0])
            if items[0][0] >= 3 * 8 * 4:
                raise RuntimeError("boom")
            time.sleep(0.02)
            return [SimpleNamespace(frame_idx=i) for i, _ in items]

    monkeypatch.setattr(pipeline, "VideoReaders", FakeReaders)
    scene = SimpleNamespace(index=0, start_frame=0, end_frame=8 * 4 * 200)
    with pytest.raises(RuntimeError, match="boom"):
        pipeline._detect_parallel(
            video_path=Path("x.mkv"), scenes=[scene], stride=4, detector=FakeDetector(),
            with_faces=False, workers=2, chunk=8, progress=PipelineProgress(), total_frames=1600)
    assert started[-1] == "closed"
    assert len(started) < 20

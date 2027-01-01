"""Fase 3: SQLite index, universal quality gate, full-frame export (no GPU needed)."""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from neme_anima import pipeline
from neme_anima.config import QualityConfig, Thresholds
from neme_anima.detect import Detection, DetectionKind
from neme_anima.frame_select import FramePick
from neme_anima.output import OutputWriter
from neme_anima.pipeline_progress import NULL_PROGRESS
from neme_anima.quality import assess_crop, edge_masked_sharpness
from neme_anima.storage import db as dbmod
from neme_anima.storage.metadata import FrameRecord, MetadataLog
from neme_anima.storage.project import Project
from neme_anima.track import TrackedDetection, Tracklet

# ----------------------------------------------------------------- helpers

def _cel_image(h=300, w=200, blur=0) -> np.ndarray:
    """Flat colour areas with crisp black outlines (what anime looks like)."""
    img = np.full((h, w, 3), (240, 200, 180), np.uint8)
    cv2.rectangle(img, (20, 20), (w - 20, h - 20), (30, 30, 30), 3)
    cv2.circle(img, (w // 2, h // 3), 40, (20, 20, 20), 3)
    cv2.line(img, (20, h // 2), (w - 20, h - 40), (20, 20, 20), 3)
    if blur:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    return img


def _project(tmp_path: Path) -> Project:
    return Project.create(tmp_path / "p", name="p")


def _rec(name, *, kept, frame_idx=40, status="", slug="default", stem="ep01",
         bbox=(0, 0, 200, 300), edge=0.0, quality="") -> FrameRecord:
    return FrameRecord(
        filename=name, kept=kept, scene_idx=0, tracklet_id=1, frame_idx=frame_idx,
        timestamp_seconds=frame_idx / 24, bbox=bbox, ccip_distance=0.1, sharpness=1.0,
        visibility=1.0, aspect=0.6, score=0.5, video_stem=stem, character_slug=slug,
        status=status, edge_sharpness=edge, quality=quality)


# ----------------------------------------------------------- quality gate

def test_edge_sharpness_ranks_sharp_above_blurred():
    sharp, _ = edge_masked_sharpness(_cel_image())
    soft, _ = edge_masked_sharpness(_cel_image(blur=4))
    assert sharp > 5 * soft > 0


def test_edge_sharpness_flat_crop_is_zero_with_no_edges():
    val, n = edge_masked_sharpness(np.full((200, 100, 3), 128, np.uint8))
    assert (val, n) == (0.0, 0)


def test_edge_sharpness_is_size_independent():
    """Canonical rescale: the same drawing at 2x size scores about the same."""
    a, _ = edge_masked_sharpness(_cel_image(300, 200))
    b, _ = edge_masked_sharpness(cv2.resize(_cel_image(300, 200), (400, 600),
                                            interpolation=cv2.INTER_NEAREST))
    assert 0.5 < a / b < 2.0


def test_gate_passes_a_normal_crop_and_reports_metrics():
    frame = np.zeros((1080, 1920, 3), np.uint8)
    frame[100:400, 100:300] = _cel_image()
    v = assess_crop(frame, (100, 100, 300, 400), QualityConfig())
    assert v.passed and v.reasons == () and (v.width, v.height) == (200, 300)
    assert v.edge_sharpness > 0 and v.edge_pixels > 0


@pytest.mark.parametrize("bbox,reason", [
    ((0, 0, 50, 300), "too_small"),
    ((0, 0, 300, 50), "too_small"),
    ((0, 0, 100, 600), "bad_aspect"),     # 0.166 < 0.2
    ((0, 0, 700, 100), "bad_aspect"),     # 7.0 > 4.0
    ((10, 10, 10, 90), "empty_box"),
])
def test_gate_rejects_objective_defects(bbox, reason):
    frame = np.zeros((1080, 1920, 3), np.uint8)
    v = assess_crop(frame, bbox, QualityConfig())
    assert not v.passed and reason in v.reasons


def test_sharpness_threshold_is_measure_only_by_default_and_enforced_when_set():
    frame = np.zeros((600, 400, 3), np.uint8)
    frame[:300, :200] = _cel_image(blur=6)
    box = (0, 0, 200, 300)
    assert assess_crop(frame, box, QualityConfig()).passed             # default: never rejects
    strict = QualityConfig(min_edge_sharpness=1e6)
    assert "blurry" in assess_crop(frame, box, strict).reasons
    flat = QualityConfig(min_edge_pixels=10)
    assert "flat" in assess_crop(np.full((600, 400, 3), 90, np.uint8), box, flat).reasons


def test_gate_clips_boxes_that_leave_the_frame():
    frame = np.zeros((200, 200, 3), np.uint8)
    v = assess_crop(frame, (-50, -50, 400, 400), QualityConfig())
    assert (v.width, v.height) == (200, 200)


# ------------------------------------------------------------------ config

def test_config_roundtrip_and_legacy_json(tmp_path):
    t = Thresholds()
    t.quality.min_edge_sharpness = 12.5
    t.output.full_frames = "kept"
    p = tmp_path / "t.json"
    t.to_json(p)
    back = Thresholds.from_json(p)
    assert back.quality.min_edge_sharpness == 12.5 and back.output.full_frames == "kept"
    p.write_text('{"scene": {}}', encoding="utf-8")        # pre-Fase-3 file
    legacy = Thresholds.from_json(p)
    assert legacy.quality.enabled and legacy.output.full_frames == "selected"


# ------------------------------------------------------------- episode no.

@pytest.mark.parametrize("stem,expected", [
    ("ep01", 1), ("EP12", 12), ("[Grp] Show - S02E05 [1080p]", 5), ("Show Episode 3", 3),
    ("Show - 07", 7), ("movie", None), ("Show 2 - 03 [1080p]", None),
])
def test_parse_episode_number(stem, expected):
    assert dbmod.parse_episode_number(stem) == expected


# ------------------------------------------------------- full frame export

def test_full_frame_written_once_under_thread_race(tmp_path):
    project = _project(tmp_path)
    writer = OutputWriter(project=project, video_stem="ep01")
    frame = np.zeros((64, 96, 3), np.uint8)
    wrote = []
    start = threading.Barrier(8)

    def go():
        start.wait()
        wrote.append(writer.save_full_frame(846, frame))

    threads = [threading.Thread(target=go) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sum(1 for w in wrote if w is not None) == 1
    out = project.root / "output/full_frames/ep01/ep01__F00000847.png"   # 1-based
    assert out.is_file() and not list(out.parent.glob("*.part"))


def test_existing_full_frame_is_not_rewritten(tmp_path):
    project = _project(tmp_path)
    w1 = OutputWriter(project=project, video_stem="ep01")
    assert w1.save_full_frame(5, np.zeros((8, 8, 3), np.uint8)) is not None
    w2 = OutputWriter(project=project, video_stem="ep01")      # e.g. next run, preserved crops
    assert w2.save_full_frame(5, np.zeros((8, 8, 3), np.uint8)) is None


def test_low_quality_image_goes_to_review_not_rejected(tmp_path):
    project = _project(tmp_path)
    writer = OutputWriter(project=project, video_stem="ep01")
    rec = _rec("ep01__s000_t001_f000040", kept=False, status="low_quality")
    p = writer.save_low_quality_image(rec, np.zeros((16, 16, 3), np.uint8))
    assert p == project.low_quality_dir / "ep01__s000_t001_f000040.png" and p.is_file()
    assert not project.rejected_dir.exists() or not any(project.rejected_dir.iterdir())


# ---------------------------------------------------------------- SQLite

def _populate(project: Project) -> None:
    img = np.zeros((16, 16, 3), np.uint8)
    w = OutputWriter(project=project, video_stem="ep01")
    k = _rec("ep01__s000_t001_f000040", kept=True, status="matched", edge=33.0)
    w.write_kept(k, img, "tag")
    w.save_full_frame(40, img)
    w.write_rejected(_rec("ep01__s000_t002_f000040", kept=False, status="unmatched"), img)
    lq = _rec("ep01__s001_t003_f000100", kept=False, status="low_quality", frame_idx=100,
              quality="too_small,bad_aspect")
    w.save_low_quality_image(lq, img)
    w.append_record(lq)
    # dedup demotion: kept record, file now in rejected/
    d = _rec("ep01__s002_t004_f000200", kept=True, frame_idx=200, status="matched")
    w.append_record(d)
    (project.rejected_dir).mkdir(parents=True, exist_ok=True)
    from neme_anima.output import save_png
    save_png(img, project.rejected_dir / "ep01__s002_t004_f000200.png")
    # record whose file vanished (user deleted it in the UI)
    w.append_record(_rec("ep01__s003_t005_f000300", kept=True, frame_idx=300))


def test_rebuild_episode_indexes_by_disk_location(tmp_path):
    project = _project(tmp_path)
    _populate(project)
    counts = dbmod.rebuild_episode(project, "ep01")
    assert counts == {"matched": 1, "unmatched": 1, "low_quality": 1, "duplicate": 1,
                      "frames": 3, "full_frames": 1}
    with dbmod.connect(project.db_path) as conn:
        rows = {r["filename"]: r for r in conn.execute("SELECT * FROM detections")}
        assert len(rows) == 4                                    # vanished file is not indexed
        lq = rows["ep01__s001_t003_f000100"]
        assert lq["status"] == "low_quality" and lq["kept"] == 0
        assert lq["quality"] == "too_small,bad_aspect"
        assert lq["crop_path"] == "output/review/low_quality/ep01__s001_t003_f000100.png"
        m = rows["ep01__s000_t001_f000040"]
        assert m["edge_sharpness"] == 33.0 and m["kept"] == 1
        # two detections share ONE frame row; 1-based frame number; full frame linked
        fr = conn.execute("SELECT * FROM frames WHERE frame_uid='ep01:40'").fetchone()
        assert fr["frame_no"] == 41
        assert fr["full_frame_path"] == "output/full_frames/ep01/ep01__F00000041.png"
        assert conn.execute("SELECT COUNT(*) FROM detections WHERE frame_uid='ep01:40'"
                            ).fetchone()[0] == 2
        assert conn.execute("SELECT episode_no FROM episodes").fetchone()[0] == 1
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"


def test_rebuild_is_idempotent_and_replaces_stale_rows(tmp_path):
    project = _project(tmp_path)
    _populate(project)
    dbmod.rebuild_episode(project, "ep01")
    (project.kept_dir / "ep01__s000_t001_f000040.png").unlink()     # UI delete
    dbmod.rebuild_episode(project, "ep01")
    dbmod.rebuild_episode(project, "ep01")
    with dbmod.connect(project.db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM detections").fetchone()[0] == 3
        assert conn.execute("SELECT COUNT(*) FROM frames").fetchone()[0] == 3


def test_rebuild_one_episode_leaves_other_episodes_alone(tmp_path):
    project = _project(tmp_path)
    _populate(project)
    img = np.zeros((16, 16, 3), np.uint8)
    w2 = OutputWriter(project=project, video_stem="ep02")
    w2.write_kept(_rec("ep02__s000_t001_f000010", kept=True, stem="ep02", frame_idx=10), img, "t")
    dbmod.rebuild_all(project)
    dbmod.rebuild_episode(project, "ep01")
    with dbmod.connect(project.db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM detections WHERE video_stem='ep02'"
                            ).fetchone()[0] == 1


def test_failed_rebuild_rolls_back_whole_episode(tmp_path, monkeypatch):
    project = _project(tmp_path)
    _populate(project)
    dbmod.rebuild_episode(project, "ep01")
    before = dbmod.summary(project)
    real = dbmod.frame_uid
    monkeypatch.setattr(dbmod, "frame_uid", lambda *a: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError):
        dbmod.rebuild_episode(project, "ep01")
    monkeypatch.setattr(dbmod, "frame_uid", real)
    assert [tuple(r) for r in dbmod.summary(project)] == [tuple(r) for r in before]


def test_verify_detects_stale_index_and_rebuild_repairs_it(tmp_path):
    project = _project(tmp_path)
    _populate(project)
    dbmod.rebuild_all(project)
    assert dbmod.verify(project) == []
    (project.kept_dir / "ep01__s000_t001_f000040.png").unlink()
    problems = dbmod.verify(project)
    assert problems and "ep01" in problems[0] and "extra 1" in problems[0]
    dbmod.rebuild_all(project)
    assert dbmod.verify(project) == []


def test_concurrent_reader_is_not_blocked_by_writer(tmp_path):
    project = _project(tmp_path)
    _populate(project)
    dbmod.rebuild_episode(project, "ep01")
    reader = sqlite3.connect(project.db_path, timeout=1)
    reader.execute("BEGIN")
    reader.execute("SELECT COUNT(*) FROM detections").fetchone()   # open read txn
    dbmod.rebuild_episode(project, "ep01")                          # WAL: must not raise "locked"
    reader.close()


# ------------------------------------------- identify stage (stubbed GPU)

class _FakeVideo:
    fps = 24.0
    num_frames = 1000

    def __init__(self, frames):
        self._frames = frames

    def get(self, i):
        return self._frames[i]

    def get_batch(self, idx):
        return np.stack([self._frames[i] for i in idx])


def _tracklet(tid, frame_idx, bbox):
    det = Detection(kind=DetectionKind.PERSON, x1=bbox[0], y1=bbox[1], x2=bbox[2], y2=bbox[3],
                    label="person", score=0.9)
    items = tuple(TrackedDetection(scene_idx=0, tracklet_id=tid, frame_idx=frame_idx + i,
                                   detection=det) for i in range(3))
    return Tracklet(scene_idx=0, tracklet_id=tid, items=items)


def _run_identify(tmp_path, monkeypatch, *, mode="selected", quality=True):
    project = _project(tmp_path)
    frame = np.zeros((1080, 1920, 3), np.uint8)
    frame[100:400, 100:300] = _cel_image()
    frames = {i: frame for i in range(0, 1000)}
    video = _FakeVideo(frames)

    class _Readers:
        def __init__(self, *a, **k): pass
        def get(self): return video
        def close(self): pass

    class _Router:
        def route_tracklet(self, tracklet, vid):
            # tracklet 1 -> character; 2, 3, 4 -> unmatched
            slug = "default" if tracklet.tracklet_id == 1 else None
            return SimpleNamespace(character_slug=slug,
                                   score=SimpleNamespace(median_distance=0.4))
        def reference_features(self, slug): return []

    def fake_select(tracklet, vid, ref, cfg):
        it = tracklet.items[0]
        d = it.detection
        return [FramePick(scene_idx=0, tracklet_id=tracklet.tracklet_id, frame_idx=it.frame_idx,
                          detection_bbox=(d.x1, d.y1, d.x2, d.y2), score=0.9, sharpness=10.0,
                          visibility=1.0, aspect=0.6, ccip_distance=0.0)]

    monkeypatch.setattr(pipeline, "VideoReaders", _Readers)
    monkeypatch.setattr(pipeline, "select_frames", fake_select)
    t = Thresholds()
    t.output.full_frames = mode
    t.quality.enabled = quality
    good = (100, 100, 300, 400)
    tracklets = [
        _tracklet(1, 10, good),                       # matched
        _tracklet(2, 10, good),                       # unmatched, same frame idx as matched
        _tracklet(3, 20, (100, 100, 150, 150)),       # unmatched, 50x50 -> too_small
        _tracklet(4, 30, (100, 100, 300, 400)),       # unmatched, fine
    ]
    writer = OutputWriter(project=project, video_stem="ep01")
    out = pipeline._identify_parallel(
        tracklets=tracklets, router=_Router(), video_path=Path("x.mkv"), writer=writer,
        project=project, thresholds=t, video_stem="ep01", workers=3, progress=NULL_PROGRESS)
    return project, out


def test_identify_routes_unmatched_by_quality_and_keeps_everything(tmp_path, monkeypatch):
    project, (kept, rejected, skipped) = _run_identify(tmp_path, monkeypatch)
    assert (kept, rejected, skipped) == (1, 3, 0)               # counters keep old meaning
    names = lambda d: sorted(p.name for p in d.glob("*.png"))   # noqa: E731
    assert names(project.kept_dir) == ["ep01__s000_t001_f000010.png"]
    assert names(project.low_quality_dir) == ["ep01__s000_t003_f000021.png"]
    assert names(project.rejected_dir) == ["ep01__s000_t002_f000011.png",
                                           "ep01__s000_t004_f000031.png"]
    recs = {r.filename: r for r in MetadataLog(project.metadata_path).iter_records()}
    lq = recs["ep01__s000_t003_f000021"]
    assert lq.status == "low_quality" and not lq.kept and "too_small" in lq.quality
    assert recs["ep01__s000_t002_f000011"].status == "unmatched"
    assert recs["ep01__s000_t001_f000010"].status == "matched"
    assert recs["ep01__s000_t001_f000010"].edge_sharpness > 0
    assert recs["ep01__s000_t004_f000031"].edge_sharpness > 0


def test_full_frames_selected_mode_writes_one_png_per_distinct_frame(tmp_path, monkeypatch):
    project, _ = _run_identify(tmp_path, monkeypatch, mode="selected")
    names = sorted(p.name for p in (project.full_frames_dir / "ep01").glob("*.png"))
    # matched pick = frame 10; unmatched mid frames = 11, 21, 31; names are 1-based
    assert names == ["ep01__F00000011.png", "ep01__F00000012.png",
                     "ep01__F00000022.png", "ep01__F00000032.png"]


def test_full_frames_kept_mode_only_exports_matched_frames(tmp_path, monkeypatch):
    project, _ = _run_identify(tmp_path, monkeypatch, mode="kept")
    assert [p.name for p in (project.full_frames_dir / "ep01").glob("*.png")] == [
        "ep01__F00000011.png"]


def test_full_frames_off_mode_writes_nothing(tmp_path, monkeypatch):
    project, _ = _run_identify(tmp_path, monkeypatch, mode="off")
    assert not project.full_frames_dir.exists()


def test_quality_gate_can_be_disabled_to_restore_old_behaviour(tmp_path, monkeypatch):
    project, (kept, rejected, _) = _run_identify(tmp_path, monkeypatch, quality=False)
    assert not project.low_quality_dir.exists()
    assert len(list(project.rejected_dir.glob("*.png"))) == 3


def test_invalid_full_frame_mode_fails_loudly(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="full_frames"):
        _run_identify(tmp_path, monkeypatch, mode="everything")


# ------------------------------------------------- wipe / golden / auto-delete

def test_wipe_clears_low_quality_and_full_frames_when_nothing_is_preserved(tmp_path):
    project = _project(tmp_path)
    _populate(project)
    pipeline._wipe_outputs_for_stem(project, "ep01")
    assert not list(project.low_quality_dir.glob("ep01__*"))
    assert not list((project.full_frames_dir / "ep01").glob("*"))


def test_wipe_keeps_full_frames_when_a_curated_crop_is_preserved(tmp_path):
    project = _project(tmp_path)
    _populate(project)
    pipeline._wipe_outputs_for_stem(project, "ep01", preserve_owned_by={"default"})
    assert (project.kept_dir / "ep01__s000_t001_f000040.png").is_file()
    assert list((project.full_frames_dir / "ep01").glob("*.png"))      # still referenced
    assert not list(project.low_quality_dir.glob("ep01__*"))           # diagnostic: always wiped


def test_auto_delete_rejected_also_clears_low_quality(tmp_path):
    project = _project(tmp_path)
    _populate(project)
    project.auto_delete_rejected = True
    n = pipeline._maybe_delete_rejected_for_stem(project, "ep01")
    assert n >= 2 and not list(project.low_quality_dir.glob("ep01__*"))


def test_golden_counts_low_quality_crops_as_rejected_predictions(tmp_path):
    from neme_anima.perf import collect_predictions
    project = _project(tmp_path)
    _populate(project)
    kept, rejected = collect_predictions(project, "ep01")
    assert {r.filename for r in rejected} >= {"ep01__s001_t003_f000100",
                                              "ep01__s000_t002_f000040"}


def test_legacy_metadata_rows_without_phase3_fields_still_load(tmp_path):
    project = _project(tmp_path)
    project.metadata_path.parent.mkdir(parents=True, exist_ok=True)
    project.metadata_path.write_text(
        '{"filename": "a", "kept": true, "scene_idx": 0, "tracklet_id": 1, "frame_idx": 3, '
        '"timestamp_seconds": 0.1, "bbox": [0,0,5,5], "ccip_distance": 0.1, "sharpness": 1.0, '
        '"visibility": 1.0, "aspect": 1.0, "score": 1.0, "video_stem": "ep01"}\n', encoding="utf-8")
    (rec,) = MetadataLog(project.metadata_path).iter_records()
    assert rec.status == "" and rec.edge_sharpness == 0.0 and rec.quality == ""

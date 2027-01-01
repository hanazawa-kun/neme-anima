"""Phase 1 (quick wins + GPU efficiency): behaviour that must not change, and
the call counts that are supposed to drop.

No weights, no network, no GPU: imgutils' own pre/post-processing runs for real,
only the ONNX sessions are replaced by small deterministic fakes. The one test
that needs the real CCIP metric network is marked ``gpu``.
"""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from neme_anima import detect as detect_mod
from neme_anima.cli import app
from neme_anima.config import IdentifyConfig
from neme_anima.detect import Detection, DetectionKind, Detector
from neme_anima.identify import (
    Identifier,
    MultiCharacterRouter,
    extract_tracklet_features,
    sample_positions,
)
from neme_anima.pipeline_progress import NULL_PROGRESS
from neme_anima.storage.project import Project
from neme_anima.tag import Tagger, tag_batch_size
from neme_anima.track import TrackedDetection, Tracklet
from neme_anima.video import Video

runner = CliRunner()


# --------------------------------------------------------------------------- CLI

def _project_with_sources(tmp_path: Path, n: int) -> Project:
    p = Project.create(tmp_path / "p", name="p")
    for i in range(n):
        f = tmp_path / f"ep{i + 1:02d}.mkv"
        f.write_bytes(b"")
        p.add_source(f)
    return Project.load(tmp_path / "p")


def test_cli_extract_keeps_models_loaded_until_last_episode(tmp_path, monkeypatch):
    _project_with_sources(tmp_path, 3)
    calls: list[tuple[int, bool]] = []
    monkeypatch.setattr(
        "neme_anima.pipeline.run_extract",
        lambda *, project, source_idx, progress=None, release_models=True, next_source_idx=None:
            calls.append((source_idx, release_models)),
    )
    res = runner.invoke(app, ["project", "extract", str(tmp_path / "p")])
    assert res.exit_code == 0, res.output
    assert calls == [(0, False), (1, False), (2, True)]


def test_cli_extract_single_video_still_releases_models(tmp_path, monkeypatch):
    _project_with_sources(tmp_path, 3)
    calls: list[tuple[int, bool]] = []
    monkeypatch.setattr(
        "neme_anima.pipeline.run_extract",
        lambda *, project, source_idx, progress=None, release_models=True, next_source_idx=None:
            calls.append((source_idx, release_models)),
    )
    res = runner.invoke(app, ["project", "extract", str(tmp_path / "p"), "--video", "ep02"])
    assert res.exit_code == 0, res.output
    assert calls == [(1, True)]


# ---------------------------------------------------------------- CCIP once per tracklet

class _FakeCCIP:
    """Deterministic stand-ins for the three imgutils CCIP entry points."""

    def __init__(self):
        self.extract_calls = 0
        self.metric_calls = 0
        self.metric_rows: list[int] = []

    @staticmethod
    def _feat(img) -> np.ndarray:
        m = np.asarray(img, dtype=np.float32).reshape(-1, 3).mean(axis=0) / 255.0
        return np.tile(m, 256).astype(np.float32)  # 768-d

    def extract_feature(self, img, *a, **k):
        return self._feat(img)

    def batch_extract(self, imgs, *a, **k):
        self.extract_calls += 1
        return np.stack([self._feat(i) for i in imgs])

    def batch_differences(self, feats, *a, **k):
        self.metric_calls += 1
        self.metric_rows.append(len(feats))
        x = np.stack(list(feats))
        return np.linalg.norm(x[:, None, :] - x[None, :, :], axis=-1).astype(np.float32)

    def difference(self, x, y, *a, **k):
        return float(self.batch_differences([x, y])[0, 1])


@pytest.fixture
def fake_ccip(monkeypatch) -> _FakeCCIP:
    import imgutils.metrics as m

    f = _FakeCCIP()
    monkeypatch.setattr(m, "ccip_extract_feature", f.extract_feature)
    monkeypatch.setattr(m, "ccip_batch_extract_features", f.batch_extract)
    monkeypatch.setattr(m, "ccip_batch_differences", f.batch_differences)
    monkeypatch.setattr(m, "ccip_difference", f.difference)
    return f


@pytest.fixture
def gradient_clip(tmp_path: Path) -> Path:
    p = tmp_path / "clip.mp4"
    h, w, fps = 120, 160, 24
    wr = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(24):
        wr.write(np.full((h, w, 3), (20 + i * 9, 200 - i * 5, 90 + i * 3), dtype=np.uint8))
    wr.release()
    return p


def _ref(tmp_path: Path, name: str, color: tuple[int, int, int]) -> Path:
    p = tmp_path / f"{name}.png"
    Image.fromarray(np.full((64, 64, 3), color, dtype=np.uint8)).save(p)
    return p


def _tracklet(box=(10, 10, 100, 100), frames=range(0, 24, 3)) -> Tracklet:
    det = Detection(DetectionKind.PERSON, *box, "person", 0.9)
    items = tuple(TrackedDetection(0, 1, fi, det) for fi in frames)
    return Tracklet(scene_idx=0, tracklet_id=1, items=items)


def _legacy_median(fake: _FakeCCIP, tracklet, video, refs, cfg) -> tuple[float, list[float]]:
    """v4 algorithm: crop, embed, then one metric call per (sample, reference)."""
    pos = sample_positions(tracklet, cfg.sample_frames_per_tracklet)
    items = [tracklet.items[i] for i in pos]
    frames = video.get_batch([it.frame_idx for it in items])
    out = []
    for it, fr in zip(items, frames, strict=True):
        d = it.detection
        crop = fr[max(0, d.y1):d.y2, max(0, d.x1):d.x2]
        if crop.size == 0 or min(crop.shape[:2]) < 8:
            out.append(float("inf"))
            continue
        feat = fake.batch_extract([Image.fromarray(crop)])[0]
        out.append(float(min(fake.difference(feat, r) for r in refs)))
    return float(np.median(out)), out


def test_router_extracts_ccip_once_for_all_characters(tmp_path, gradient_clip, fake_ccip):
    cfg = IdentifyConfig(sample_frames_per_tracklet=5)
    refs = {s: [_ref(tmp_path, s, c)] for s, c in
            {"a": (30, 190, 100), "b": (120, 120, 120), "c": (200, 40, 60)}.items()}
    router = MultiCharacterRouter(refs_by_slug=refs, cfg=cfg)
    fake_ccip.extract_calls = fake_ccip.metric_calls = 0

    routed = router.route_tracklet(_tracklet(), Video(gradient_clip))

    assert fake_ccip.extract_calls == 1, "backbone must run once, not once per character"
    assert fake_ccip.metric_calls == 3, "one metric call per character, not per sample"
    assert set(routed.per_character) == {"a", "b", "c"}


def test_score_matches_v4_per_pair_algorithm(tmp_path, gradient_clip, fake_ccip):
    cfg = IdentifyConfig(sample_frames_per_tracklet=5)
    ref_paths = [_ref(tmp_path, "r1", (30, 190, 100)), _ref(tmp_path, "r2", (200, 40, 60))]
    ident = Identifier(ref_paths=ref_paths, cfg=cfg)
    video = Video(gradient_clip)
    tracklet = _tracklet()

    got = ident.score_tracklet(tracklet, video)
    want_median, want_samples = _legacy_median(
        fake_ccip, tracklet, video, ident.reference_features(), cfg)

    assert got.median_distance == pytest.approx(want_median, abs=1e-6)
    assert list(got.per_sample_distances) == pytest.approx(want_samples, abs=1e-6)


def test_unusable_crop_scores_inf_and_skips_the_gpu(tmp_path, gradient_clip, fake_ccip):
    cfg = IdentifyConfig(sample_frames_per_tracklet=4)
    ident = Identifier(ref_paths=[_ref(tmp_path, "r", (30, 190, 100))], cfg=cfg)
    fake_ccip.extract_calls = fake_ccip.metric_calls = 0

    score = ident.score_tracklet(_tracklet(box=(10, 10, 14, 14)), Video(gradient_clip))

    assert score.median_distance == float("inf")
    assert fake_ccip.extract_calls == 0 and fake_ccip.metric_calls == 0


def test_features_expose_which_samples_were_usable(gradient_clip, fake_ccip):
    cfg = IdentifyConfig(sample_frames_per_tracklet=3)
    tf = extract_tracklet_features(_tracklet(), Video(gradient_clip), cfg)
    assert tf.valid == (True, True, True)
    assert tf.features is not None and tf.features.shape == (3, 768)
    assert len(tf.sampled_frame_idxs) == 3


def test_sample_positions_matches_v4_linspace():
    t = _tracklet(frames=range(0, 40, 2))
    for cap in (1, 3, 5, 50):
        n = min(cap, t.num_frames)
        want = np.linspace(0, t.num_frames - 1, n).astype(int).tolist()
        assert sample_positions(t, cap) == want
    assert sample_positions(t, 0) == []


# ------------------------------------------------------------------ YOLO batching

class _FakeYoloSession:
    """Per-image deterministic YOLOv8-style output (4+1 rows x 200 anchors)."""

    def __init__(self, batch_dim="batch", fail_on_batch=False):
        self._shape = [batch_dim, 3, 640, 640]
        self.fail_on_batch = fail_on_batch
        self.run_sizes: list[int] = []

    def get_inputs(self):
        return [SimpleNamespace(name="images", shape=self._shape)]

    def run(self, names, feed):
        x = feed["images"]
        self.run_sizes.append(len(x))
        if self.fail_on_batch and len(x) > 1:
            raise RuntimeError("Got invalid dimensions for input: images")
        out = np.zeros((len(x), 5, 200), dtype=np.float32)
        for i, img in enumerate(x):
            m = float(img.mean())
            out[i, :, 0] = [320, 320, 180 + 200 * m, 400, 0.4 + 0.5 * m]
            if m > 0.5:
                out[i, :, 1] = [100, 150, 80, 120, 0.7]
        return (out,)


@pytest.fixture
def fake_yolo(monkeypatch):
    from imgutils.generic import yolo

    detect_mod.release_shared_sessions()
    monkeypatch.setattr(detect_mod, "_BATCH_BROKEN", False)
    state = SimpleNamespace(session=_FakeYoloSession(), opens=0)
    ym = yolo.YOLOModel("deepghs/anime_person_detection")

    def open_model(name):
        state.opens += 1
        return state.session, 640, ["person"], threading.Lock()

    monkeypatch.setattr(ym, "_open_model", open_model)
    monkeypatch.setattr(ym, "_get_model_type", lambda model_name: "yolo")
    monkeypatch.setattr(yolo, "_open_models_for_repo_id", lambda repo_id, hf_token=None: ym)
    yield state
    detect_mod.release_shared_sessions()


def _frames(n: int) -> list[np.ndarray]:
    rng = np.random.default_rng(7)
    return [np.clip(rng.normal(30 + 200 * i / max(1, n - 1), 8, (90, 160, 3)), 0, 255)
            .astype(np.uint8) for i in range(n)]


def _same_persons(a, b):
    assert len(a) == len(b)
    for xs, ys in zip(a, b, strict=True):
        assert len(xs) == len(ys)
        for x, y in zip(xs, ys, strict=True):
            assert (x.kind, x.x1, x.y1, x.x2, x.y2, x.label) == (y.kind, y.x1, y.y1, y.x2, y.y2, y.label)
            assert x.score == pytest.approx(y.score, abs=1e-5)


def _legacy(frames):
    d = Detector(person_score_min=0.35)
    return [d.detect_persons(f) for f in frames]


def test_batched_detection_equals_one_frame_at_a_time(fake_yolo, monkeypatch):
    monkeypatch.setenv("NEME_DETECT_BATCH", "1")
    frames = _frames(10)
    want = _legacy(frames)
    assert fake_yolo.session.run_sizes == [1] * 10

    fake_yolo.session.run_sizes.clear()
    detect_mod.release_shared_sessions()
    monkeypatch.setenv("NEME_DETECT_BATCH", "4")
    got = Detector(person_score_min=0.35).detect_frames(list(enumerate(frames)), with_faces=False)

    _same_persons([g.persons for g in got], want)
    assert [g.frame_idx for g in got] == list(range(10))
    assert fake_yolo.session.run_sizes == [4, 4, 2]
    assert any(len(w) == 2 for w in want) and any(len(w) == 1 for w in want)


def test_threads_share_one_session(fake_yolo, monkeypatch):
    monkeypatch.setenv("NEME_DETECT_BATCH", "4")
    frames = _frames(8)
    det = Detector(person_score_min=0.35)
    results: list = [None] * 4

    def work(k):
        results[k] = det.detect_frames(list(enumerate(frames)), with_faces=False)

    ts = [threading.Thread(target=work, args=(k,)) for k in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]

    assert fake_yolo.opens == 1, "imgutils would have opened one session per thread"
    assert all(r == results[0] for r in results)


def test_static_batch_model_falls_back_to_single_runs(fake_yolo, monkeypatch):
    fake_yolo.session = _FakeYoloSession(batch_dim=1)
    monkeypatch.setenv("NEME_DETECT_BATCH", "4")
    frames = _frames(5)
    got = Detector(person_score_min=0.35).detect_frames(list(enumerate(frames)), with_faces=False)
    assert fake_yolo.session.run_sizes == [1] * 5
    monkeypatch.setenv("NEME_DETECT_BATCH", "1")
    _same_persons([g.persons for g in got], _legacy(frames))


def test_failing_batch_call_retries_singly_with_same_result(fake_yolo, monkeypatch):
    fake_yolo.session = _FakeYoloSession(fail_on_batch=True)
    monkeypatch.setenv("NEME_DETECT_BATCH", "4")
    frames = _frames(6)
    got = Detector(person_score_min=0.35).detect_frames(list(enumerate(frames)), with_faces=False)
    monkeypatch.setenv("NEME_DETECT_BATCH", "1")
    _same_persons([g.persons for g in got], _legacy(frames))


def test_missing_imgutils_internals_disable_batching_not_the_run(fake_yolo, monkeypatch):
    import imgutils.data

    monkeypatch.setenv("NEME_DETECT_BATCH", "4")
    monkeypatch.delattr(imgutils.data, "rgb_encode")  # only the batched path imports it here
    frames = _frames(3)
    got = Detector(person_score_min=0.35).detect_frames(list(enumerate(frames)), with_faces=False)
    assert detect_mod._BATCH_BROKEN is True
    _same_persons([g.persons for g in got], _legacy(frames))


def test_detect_batch_size_env(monkeypatch):
    monkeypatch.delenv("NEME_DETECT_BATCH", raising=False)
    assert detect_mod.detect_batch_size() == 16
    monkeypatch.setenv("NEME_DETECT_BATCH", "0")
    assert detect_mod.detect_batch_size() == 1
    monkeypatch.setenv("NEME_DETECT_BATCH", "999")
    assert detect_mod.detect_batch_size() == 64
    monkeypatch.setenv("NEME_DETECT_BATCH", "abc")
    assert detect_mod.detect_batch_size() == 16


def test_release_drops_shared_sessions(fake_yolo, monkeypatch):
    from neme_anima.pipeline import _release_pipeline_models

    monkeypatch.setenv("NEME_DETECT_BATCH", "4")
    Detector().detect_frames(list(enumerate(_frames(2))), with_faces=False)
    assert detect_mod._SHARED
    _release_pipeline_models()
    assert not detect_mod._SHARED


def test_detect_parallel_collects_every_frame_in_order(gradient_clip):
    from neme_anima.detect import FrameDetections
    from neme_anima.pipeline import _detect_parallel

    class FakeDetector:
        def __init__(self):
            self.batches: list[int] = []
            self.lock = threading.Lock()

        def detect_frames(self, items, *, with_faces=True):
            with self.lock:
                self.batches.append(len(items))
            return [FrameDetections(fi, (), ()) for fi, _ in items]

    scenes = [SimpleNamespace(index=0, start_frame=0, end_frame=12),
              SimpleNamespace(index=1, start_frame=12, end_frame=24)]
    det = FakeDetector()
    out = _detect_parallel(
        video_path=gradient_clip, scenes=scenes, stride=2, detector=det, with_faces=False,
        workers=2, chunk=4, progress=NULL_PROGRESS, total_frames=12,
    )
    assert [fd.frame_idx for fd in out[0]] == [0, 2, 4, 6, 8, 10]
    assert [fd.frame_idx for fd in out[1]] == [12, 14, 16, 18, 20, 22]
    assert sorted(det.batches) == [2, 2, 4, 4]


# -------------------------------------------------------------------- WD14 batching

class _FakeWd14Session:
    def __init__(self, batch_dim=None, fail_on_batch=False, max_batch=None):
        self.max_batch = max_batch
        self._in = SimpleNamespace(name="input", shape=[batch_dim, 448, 448, 3])
        self.fail_on_batch = fail_on_batch
        self.run_sizes: list[int] = []

    def get_inputs(self):
        return [self._in]

    def get_outputs(self):
        return [SimpleNamespace(name="preds"), SimpleNamespace(name="emb")]

    def run(self, names, feed):
        x = feed["input"]
        self.run_sizes.append(len(x))
        if self.fail_on_batch and len(x) > 1:
            raise RuntimeError("batch not supported")
        if self.max_batch is not None and len(x) > self.max_batch:
            raise RuntimeError("BFCArena::AllocateRawInternal Available memory is smaller")
        preds = np.zeros((len(x), 8), dtype=np.float32)
        for i, img in enumerate(x):
            m = float(img.mean()) / 255.0
            preds[i] = [0.9, 0.1, 0.2 + 0.7 * m, 0.9 - 0.6 * m, 0.5, 0.95 * m, 0.1, 0.4]
        return preds, np.ones((len(x), 4), dtype=np.float32)


@pytest.fixture
def fake_wd14(monkeypatch):
    from imgutils.tagging import wd14

    from neme_anima import tag as _tag

    _tag.reset_batch_caps()
    state = SimpleNamespace(session=_FakeWd14Session())
    monkeypatch.setattr(wd14, "_get_wd14_model", lambda name: state.session)
    monkeypatch.setattr(wd14, "drop_overlap_tags", lambda tags: tags)  # table lives on the Hub
    monkeypatch.setattr(
        wd14, "_get_wd14_labels",
        lambda name, no_underline=False: (
            ["general", "sensitive", "tag a", "tag b", "tag c", "tag d", "tag e", "char x"],
            [0, 1], [2, 3, 4, 5, 6], [7]),
    )
    yield state
    _tag.reset_batch_caps()


def _tag_images(n: int) -> list[np.ndarray]:
    rng = np.random.default_rng(3)
    return [rng.integers(0, 256, (60 + 7 * i, 90, 3), dtype=np.uint8) for i in range(n)]


def test_tag_batch_equals_tag_per_image(fake_wd14):
    t = Tagger()
    imgs = _tag_images(5)
    want = [t.tag(i) for i in imgs]
    fake_wd14.session.run_sizes.clear()
    got = t.tag_batch(imgs)
    assert fake_wd14.session.run_sizes == [8]
    for g, w in zip(got, want, strict=True):
        assert g.text == w.text and g.rating == w.rating
        assert g.general == w.general and g.character == w.character


def test_tag_batch_falls_back_when_model_is_static_or_fails(fake_wd14):
    t = Tagger()
    imgs = _tag_images(3)
    want = [t.tag(i).text for i in imgs]
    for sess in (_FakeWd14Session(batch_dim=1), _FakeWd14Session(fail_on_batch=True)):
        fake_wd14.session = sess
        assert [r.text for r in t.tag_batch(imgs)] == want


def test_tag_batch_halves_on_arena_oom_and_remembers_the_size(fake_wd14, monkeypatch):
    """Insiden log Fase 1: batch 16 minta ~1 GiB dan gagal; kini dibelah, bukan 1 gambar per panggilan.

    Batch 16 dipilih eksplisit (NEME_TAG_BATCH=16): default Fase 6 adalah 8, supaya kegagalan
    yang berulang tiga kali di PC target tidak terjadi lagi (lihat test_default_tag_batch_*)."""
    monkeypatch.setenv("NEME_TAG_BATCH", "16")
    t = Tagger()
    imgs = _tag_images(16)
    want = [t.tag(i).text for i in imgs]
    fake_wd14.session = _FakeWd14Session(max_batch=4)
    assert [r.text for r in t.tag_batch(imgs)] == want
    sizes = fake_wd14.session.run_sizes
    assert sizes[0] == 16 and 4 in sizes and 1 not in sizes  # never degraded to per-image
    fake_wd14.session.run_sizes.clear()
    assert [r.text for r in t.tag_batch(imgs)] == want
    assert max(fake_wd14.session.run_sizes) <= 4  # remembered: no repeated failure at 16
    # a NEW Tagger (the pipeline makes one per episode) inherits the size
    fake_wd14.session.run_sizes.clear()
    Tagger().tag_batch(imgs)
    assert max(fake_wd14.session.run_sizes) <= 4
    from neme_anima.tag import reset_batch_caps

    reset_batch_caps()  # what releasing the models does
    fake_wd14.session.run_sizes.clear()
    Tagger().tag_batch(imgs)
    assert fake_wd14.session.run_sizes[0] == 16


def test_default_tag_batch_stays_below_the_attention_matrix_that_failed(monkeypatch):
    """16 images x 16 heads x 1025^2 x 4 B = 1.076 GB failed at the PC target three times;
    the default must keep the single Softmax allocation well below that."""
    monkeypatch.delenv("NEME_TAG_BATCH", raising=False)
    per_image = 16 * 1025 * 1025 * 4
    assert tag_batch_size() * per_image <= 0.6e9
    assert tag_batch_size() == 8


def test_tag_batch_size_env(monkeypatch):
    monkeypatch.delenv("NEME_TAG_BATCH", raising=False)
    assert tag_batch_size() == 8
    monkeypatch.setenv("NEME_TAG_BATCH", "1")
    assert tag_batch_size() == 1
    monkeypatch.setenv("NEME_TAG_BATCH", "x")
    assert tag_batch_size() == 8


class _RecordingTagger:
    def __init__(self, fail_batch=False):
        self.batch_sizes: list[int] = []
        self.single = 0
        self.fail_batch = fail_batch

    @staticmethod
    def _res(arr):
        from neme_anima.tag import TagResult
        return TagResult({}, {}, {}, f"tag{int(arr[0, 0, 0])}")

    def tag(self, arr):
        self.single += 1
        return self._res(arr)

    def tag_batch(self, arrs):
        self.batch_sizes.append(len(arrs))
        if self.fail_batch:
            raise RuntimeError("boom")
        return [self._res(a) for a in arrs]


def _write_pngs(root: Path, n: int) -> list[Path]:
    root.mkdir(parents=True, exist_ok=True)
    out = []
    for i in range(n):
        p = root / f"ep01__s000_t{i:03d}_f{i:06d}.png"
        Image.fromarray(np.full((16, 16, 3), i, dtype=np.uint8)).save(p)
        out.append(p)
    return out


@pytest.mark.parametrize("fail_batch", [False, True])
def test_tag_parallel_batches_and_writes_every_sidecar(tmp_path, monkeypatch, fail_batch):
    from neme_anima.pipeline import _tag_parallel

    monkeypatch.setenv("NEME_TAG_BATCH", "4")
    pngs = _write_pngs(tmp_path / "kept", 10)
    tg = _RecordingTagger(fail_batch=fail_batch)
    n = _tag_parallel(
        pending=pngs, tagger=tg, project=SimpleNamespace(root=tmp_path), llm_active=False,
        flush_every=0, workers=2, progress=NULL_PROGRESS,
    )
    assert n == 10
    for i, p in enumerate(pngs):
        assert p.with_suffix(".txt").read_text(encoding="utf-8") == f"tag{i}\n"
    if fail_batch:
        assert tg.single == 10
    else:
        assert sorted(tg.batch_sizes) == [2, 4, 4] and tg.single == 0


def test_tag_parallel_keeps_one_image_per_task_when_llm_active(tmp_path, monkeypatch):
    from neme_anima import pipeline
    from neme_anima.pipeline import _tag_parallel

    monkeypatch.setenv("NEME_TAG_BATCH", "8")
    monkeypatch.setattr(pipeline, "_safe_describe", lambda *a, **k: "a description")
    pngs = _write_pngs(tmp_path / "kept", 3)
    tg = _RecordingTagger()
    _tag_parallel(
        pending=pngs, tagger=tg, project=SimpleNamespace(root=tmp_path), llm_active=True,
        flush_every=0, workers=3, progress=NULL_PROGRESS,
    )
    assert tg.batch_sizes == [] and tg.single == 3
    assert pngs[0].with_suffix(".txt").read_text(encoding="utf-8") == "tag0\na description\n"


def test_tag_parallel_isolates_an_unreadable_image(tmp_path, monkeypatch):
    from neme_anima.pipeline import _tag_parallel

    monkeypatch.setenv("NEME_TAG_BATCH", "4")
    pngs = _write_pngs(tmp_path / "kept", 4)
    pngs[1].write_bytes(b"not a png")
    tg = _RecordingTagger()
    n = _tag_parallel(
        pending=pngs, tagger=tg, project=SimpleNamespace(root=tmp_path), llm_active=False,
        flush_every=0, workers=1, progress=NULL_PROGRESS,
    )
    assert n == 3
    assert not pngs[1].with_suffix(".txt").exists()
    assert pngs[2].with_suffix(".txt").exists()


# --------------------------------------------------- needs the real CCIP weights

@pytest.mark.gpu
def test_ccip_metric_block_equals_pairwise_calls():
    """The one numerical assumption behind ``min_distances_to_refs``."""
    from imgutils.metrics import ccip_batch_extract_features, ccip_difference

    from neme_anima.identify import min_distances_to_refs

    rng = np.random.default_rng(0)
    imgs = [Image.fromarray(rng.integers(0, 256, (200, 150, 3), dtype=np.uint8))
            for _ in range(7)]
    feats = ccip_batch_extract_features(imgs)
    samples, refs = feats[:5], list(feats[5:])
    got = min_distances_to_refs(samples, refs)
    want = [min(ccip_difference(s, r) for r in refs) for s in samples]
    assert np.allclose(got, want, atol=1e-5)


# -------------------------------------------------------------- safety valves / env

def test_pairwise_valve_gives_the_same_distances(fake_ccip, monkeypatch):
    from neme_anima.identify import min_distances_to_refs

    rng = np.random.default_rng(1)
    feats = rng.random((5, 768)).astype(np.float32)
    refs = [rng.random(768).astype(np.float32) for _ in range(3)]
    fake_ccip.metric_calls = 0
    block = min_distances_to_refs(feats, refs)
    assert fake_ccip.metric_calls == 1
    monkeypatch.setenv("NEME_CCIP_PAIRWISE", "1")
    fake_ccip.metric_calls = 0
    pairwise = min_distances_to_refs(feats, refs)
    assert fake_ccip.metric_calls == 15
    assert np.allclose(block, pairwise, atol=1e-6)


def test_ort_thread_env_is_off_by_default_and_applies_when_set(monkeypatch):
    ort = pytest.importorskip("onnxruntime")
    from neme_anima._winenv import apply_ort_thread_env

    for k in ("NEME_ORT_INTRA_THREADS", "NEME_ORT_NO_SPIN"):
        monkeypatch.delenv(k, raising=False)
    opts = ort.SessionOptions()
    default_threads = opts.intra_op_num_threads
    apply_ort_thread_env(opts)
    assert opts.intra_op_num_threads == default_threads

    monkeypatch.setenv("NEME_ORT_INTRA_THREADS", "2")
    monkeypatch.setenv("NEME_ORT_NO_SPIN", "1")
    apply_ort_thread_env(opts)
    assert opts.intra_op_num_threads == 2

    monkeypatch.setenv("NEME_ORT_INTRA_THREADS", "junk")
    opts2 = ort.SessionOptions()
    apply_ort_thread_env(opts2)
    assert opts2.intra_op_num_threads == default_threads

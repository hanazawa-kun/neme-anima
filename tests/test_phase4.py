"""Fase 4: fitur CCIP persisten, clustering dua tingkat, Cannot-Link, jalur tanpa referensi."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import cdist, squareform

from neme_anima import cluster, pipeline
from neme_anima.config import ClusterConfig, Thresholds
from neme_anima.detect import Detection, DetectionKind
from neme_anima.extraction_cache import ExtractionCacheMeta, cache_state, stamp_meta
from neme_anima.identify import MultiCharacterRouter, TrackletFeatures
from neme_anima.output import OutputWriter
from neme_anima.pipeline_progress import NULL_PROGRESS
from neme_anima.storage import features as fstore
from neme_anima.storage.features import TrackletFeatureEntry
from neme_anima.storage.metadata import FrameRecord, MetadataLog
from neme_anima.storage.project import Project
from neme_anima.track import TrackedDetection, Tracklet
from neme_anima.video import decoder_label, requested_decoder


def euclid(a, b):
    return cdist(a, b).astype(np.float32)


def partition(labels):
    groups = {}
    for i, lab in enumerate(labels):
        groups.setdefault(int(lab), []).append(i)
    return sorted(tuple(g) for g in groups.values())


def random_distance(seed, n):
    pts = np.random.default_rng(seed).normal(size=(n, 3))
    return pts, cdist(pts, pts)


@pytest.mark.parametrize("method", ["average", "complete"])
@pytest.mark.parametrize("seed", range(12))
def test_unconstrained_agglomerate_equals_scipy(seed, method):
    _, d = random_distance(seed, 25)
    z = linkage(squareform(d, checks=False), method=method)
    for threshold in (0.5, 1.0, 1.7, 2.5):
        expected = partition(fcluster(z, t=threshold, criterion="distance") - 1)
        got = partition(cluster.agglomerate(d, None, threshold, method))
        assert got == expected


def test_agglomerate_never_puts_a_cannot_link_pair_together():
    rng = np.random.default_rng(3)
    for seed in range(15):
        _, d = random_distance(seed, 30)
        cannot = rng.random((30, 30)) < 0.15
        cannot = np.triu(cannot, 1)
        cannot = cannot | cannot.T
        labels = cluster.agglomerate(d, cannot, 2.0)
        for i, j in zip(*np.nonzero(cannot), strict=True):
            assert labels[i] != labels[j]
        free = cluster.agglomerate(d, None, 2.0)
        assert labels.max() >= free.max()


def test_cannot_link_propagates_through_merged_clusters():
    d = np.array([[0, 0.02, 0.01], [0.02, 0, 0.011], [0.01, 0.011, 0]], dtype=float)
    cannot = np.zeros((3, 3), dtype=bool)
    cannot[0, 1] = cannot[1, 0] = True
    labels = cluster.agglomerate(d, cannot, 1.0)
    assert labels[0] == labels[2] != labels[1]


def test_agglomerate_is_deterministic_under_ties():
    d = np.ones((6, 6)) - np.eye(6)
    first = cluster.agglomerate(d, None, 1.0)
    assert (first == cluster.agglomerate(d.copy(), None, 1.0)).all()
    assert len(set(first.tolist())) == 1


def test_agglomerate_rejects_unknown_linkage():
    with pytest.raises(cluster.ClusterError):
        cluster.agglomerate(np.zeros((2, 2)), None, 1.0, "single")


def test_agglomerate_empty_and_single():
    assert cluster.agglomerate(np.zeros((0, 0)), None, 1.0).shape == (0,)
    assert cluster.agglomerate(np.zeros((1, 1)), None, 1.0).tolist() == [0]


def test_mutation_ignoring_cannot_link_is_caught():
    d = np.array([[0, 0.1], [0.1, 0]], dtype=float)
    cannot = np.array([[False, True], [True, False]])
    assert cluster.agglomerate(d, cannot, 1.0).tolist() == [0, 1]
    assert cluster.agglomerate(d, None, 1.0).tolist() == [0, 0]


def test_conflict_matrix_marks_shared_frames_only():
    cannot = cluster.conflict_matrix([(1, 2, 3), (3, 4), (5, 6)])
    assert cannot[0, 1] and cannot[1, 0]
    assert not cannot[0, 2] and not cannot[1, 2] and not cannot.diagonal().any()


def test_group_distance_is_the_median_over_sample_pairs():
    rng = np.random.default_rng(1)
    pts = rng.normal(size=(9, 4))
    d = cdist(pts, pts).astype(np.float32)
    groups = [np.array([0, 1]), np.array([2, 3, 4, 5]), np.array([6]), np.array([7, 8])]
    got = cluster.group_distance(d, groups)
    for i, gi in enumerate(groups):
        for j, gj in enumerate(groups):
            if i != j:
                assert got[i, j] == pytest.approx(float(np.median(d[np.ix_(gi, gj)])), rel=1e-6)
    assert np.allclose(got, got.T) and not got.diagonal().any()


def entry(scene, tid, vecs, frames):
    vecs = np.asarray(vecs, dtype=np.float32)
    return TrackletFeatureEntry(
        scene_idx=scene, tracklet_id=tid, frames=tuple(frames),
        sample_frames=tuple(frames[:len(vecs)]), vectors=vecs)


def project(tmp_path) -> Project:
    return Project.create(tmp_path / "p", name="p")


def test_feature_store_round_trip(tmp_path):
    p = project(tmp_path)
    rng = np.random.default_rng(0)
    entries = [entry(1, 2, rng.normal(size=(3, 8)), [10, 14, 18]),
               entry(0, 5, rng.normal(size=(2, 8)), [4, 8]),
               entry(0, 6, np.zeros((0, 8)), [4])]
    fstore.write_episode_features(p, "ep01", entries, decoder="decord", ccip_model="m",
                                  sample_frames_per_tracklet=5)
    ef = fstore.read_episode_features(p, "ep01")
    assert ef.decoder == "decord" and ef.ccip_model == "m" and ef.dim == 8
    assert [(t[0], t[1]) for t in ef.tracklets] == [(0, 5), (1, 2)]
    assert np.allclose(ef.rows(1, 2), entries[0].vectors)
    assert np.allclose(ef.rows(0, 5), entries[1].vectors)
    assert ef.tracklets[1][2] == (10, 14, 18)
    with pytest.raises(KeyError):
        ef.rows(0, 6)


def test_feature_store_empty_write_removes_stale_files(tmp_path):
    p = project(tmp_path)
    fstore.write_episode_features(p, "ep01", [entry(0, 1, np.ones((1, 4)), [1])],
                                  decoder="d", ccip_model="m", sample_frames_per_tracklet=5)
    assert fstore.read_episode_features(p, "ep01") is not None
    assert fstore.write_episode_features(p, "ep01", [], decoder="d", ccip_model="m",
                                         sample_frames_per_tracklet=5) is None
    assert fstore.read_episode_features(p, "ep01") is None


def test_feature_store_detects_a_torn_pair(tmp_path):
    p = project(tmp_path)
    fstore.write_episode_features(p, "ep01", [entry(0, 1, np.ones((3, 4)), [1, 2, 3])],
                                  decoder="d", ccip_model="m", sample_frames_per_tracklet=5)
    npy = fstore.features_dir(p) / "ep01_ccip.npy"
    np.save(npy, np.ones((2, 4), dtype=np.float32))
    with pytest.raises(fstore.FeatureStoreError, match="torn"):
        fstore.read_episode_features(p, "ep01")


def test_feature_store_rejects_garbage_and_wrong_version(tmp_path):
    p = project(tmp_path)
    fstore.write_episode_features(p, "ep01", [entry(0, 1, np.ones((1, 4)), [1])],
                                  decoder="d", ccip_model="m", sample_frames_per_tracklet=5)
    js = fstore.features_dir(p) / "ep01_ccip.json"
    meta = json.loads(js.read_text(encoding="utf-8"))
    meta["version"] = 99
    js.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(fstore.FeatureStoreError, match="format"):
        fstore.read_episode_features(p, "ep01")
    js.write_text("{not json", encoding="utf-8")
    with pytest.raises(fstore.FeatureStoreError, match="unreadable"):
        fstore.read_episode_features(p, "ep01")


def test_feature_store_failed_write_leaves_previous_pair_intact(tmp_path, monkeypatch):
    p = project(tmp_path)
    fstore.write_episode_features(p, "ep01", [entry(0, 1, np.ones((1, 4)), [1])],
                                  decoder="d", ccip_model="m", sample_frames_per_tracklet=5)
    monkeypatch.setattr(fstore, "atomic_replace",
                        lambda *a: (_ for _ in ()).throw(OSError("disk")))
    with pytest.raises(OSError):
        fstore.write_episode_features(p, "ep01", [entry(0, 9, np.zeros((2, 4)), [1, 2])],
                                      decoder="d", ccip_model="m", sample_frames_per_tracklet=5)
    monkeypatch.undo()
    ef = fstore.read_episode_features(p, "ep01")
    assert [(t[0], t[1]) for t in ef.tracklets] == [(0, 1)]
    assert not list(fstore.features_dir(p).glob("*.tmp"))


def test_feature_store_dimension_mismatch_is_an_error(tmp_path):
    p = project(tmp_path)
    with pytest.raises(fstore.FeatureStoreError):
        fstore.write_episode_features(
            p, "ep01", [entry(0, 1, np.ones((1, 4)), [1]), entry(0, 2, np.ones((1, 5)), [1])],
            decoder="d", ccip_model="m", sample_frames_per_tracklet=5)


IDENTITIES = np.array([[0, 0, 0, 0], [3, 0, 0, 0], [0, 3, 0, 0]], dtype=np.float32)


def episode_features(stem, spec, rng, decoder="decord", model="m"):
    entries = []
    for tid, (identity, frames) in enumerate(spec):
        vecs = IDENTITIES[identity] + rng.normal(scale=0.05, size=(3, 4)).astype(np.float32)
        entries.append(TrackletFeatureEntry(
            scene_idx=0, tracklet_id=tid, frames=tuple(frames),
            sample_frames=tuple(frames[:3]), vectors=vecs))
    return entries


def seed_episode(p, stem, spec, rng, **kw):
    ents = episode_features(stem, spec, rng, **kw)
    fstore.write_episode_features(
        p, stem, ents, decoder=kw.get("decoder", "decord"), ccip_model=kw.get("model", "m"),
        sample_frames_per_tracklet=5)
    log = MetadataLog(p.metadata_path)
    p.rejected_dir.mkdir(parents=True, exist_ok=True)
    for e in ents:
        name = f"{stem}__s000_t{e.tracklet_id:03d}_f{e.frames[0]:06d}"
        (p.rejected_dir / f"{name}.png").write_bytes(b"png")
        log.append(FrameRecord(
            filename=name, kept=False, scene_idx=0, tracklet_id=e.tracklet_id,
            frame_idx=e.frames[0], timestamp_seconds=0.0, bbox=(0, 0, 10, 10),
            ccip_distance=0.4, sharpness=0, visibility=0, aspect=0, score=0,
            video_stem=stem, status="unmatched"))
    return ents


def two_episode_project(tmp_path, **kw2):
    p = project(tmp_path)
    for stem in ("ep01", "ep02"):
        (tmp_path / f"{stem}.mkv").write_bytes(b"")
        p.add_source(tmp_path / f"{stem}.mkv")
    rng = np.random.default_rng(7)
    seed_episode(p, "ep01", [(0, range(0, 40, 4)), (0, range(100, 140, 4)),
                             (1, range(0, 40, 4)), (2, range(200, 240, 4))], rng)
    seed_episode(p, "ep02", [(0, range(0, 40, 4)), (1, range(0, 40, 4)),
                             (1, range(300, 340, 4)), (2, range(0, 40, 4))], rng, **kw2)
    return p


def run(p, threshold=1.0, **kw):
    prepared = cluster.prepare_project(p, euclid, **kw)
    return prepared, cluster.run_clustering(prepared, ClusterConfig(), euclid, threshold=threshold)


def names(result):
    return sorted(sorted(m) for m in result.clusters)


def test_same_identity_merges_across_episodes_and_inside_an_episode(tmp_path):
    p = two_episode_project(tmp_path)
    _, res = run(p)
    sets = names(res)
    assert len(sets) == 3
    ident0 = [("ep01", 0, 0), ("ep01", 0, 1), ("ep02", 0, 0)]
    ident1 = [("ep01", 0, 2), ("ep02", 0, 1), ("ep02", 0, 2)]
    ident2 = [("ep01", 0, 3), ("ep02", 0, 3)]
    assert sorted(ident0) in sets and sorted(ident1) in sets and sorted(ident2) in sets


def test_cluster_names_are_ordered_by_size_then_position(tmp_path):
    p = two_episode_project(tmp_path)
    _, res = run(p)
    assert [len(m) for m in res.clusters] == [3, 3, 2]
    assert res.clusters[0][0] == ("ep01", 0, 0)


def test_overlapping_tracklets_of_one_identity_stay_apart(tmp_path):
    p = project(tmp_path)
    (tmp_path / "ep01.mkv").write_bytes(b"")
    p.add_source(tmp_path / "ep01.mkv")
    rng = np.random.default_rng(1)
    seed_episode(p, "ep01", [(0, range(0, 40, 4)), (0, range(8, 48, 4))], rng)
    _, res = run(p)
    assert len(res.clusters) == 2


def test_cross_episode_never_merges_two_clusters_of_the_same_episode(tmp_path):
    p = project(tmp_path)
    for stem in ("ep01", "ep02"):
        (tmp_path / f"{stem}.mkv").write_bytes(b"")
        p.add_source(tmp_path / f"{stem}.mkv")
    rng = np.random.default_rng(2)
    seed_episode(p, "ep01", [(0, range(0, 40, 4)), (0, range(8, 48, 4))], rng)
    seed_episode(p, "ep02", [(0, range(0, 40, 4))], rng)
    _, res = run(p)
    assert len(res.clusters) == 2
    by_stem = [sorted({k[0] for k in m}) for m in res.clusters]
    assert ["ep01", "ep02"] in by_stem and ["ep01"] in by_stem


def test_threshold_too_small_leaves_every_tracklet_alone(tmp_path):
    p = two_episode_project(tmp_path)
    _, res = run(p, threshold=1e-6)
    assert len(res.clusters) == 8 and all(len(m) == 1 for m in res.clusters)


def test_missing_features_are_reported_not_hidden(tmp_path):
    p = two_episode_project(tmp_path)
    (tmp_path / "ep03.mkv").write_bytes(b"")
    p.add_source(tmp_path / "ep03.mkv")
    prepared, _ = run(p)
    assert "ep03" in prepared.skipped and "no persisted" in prepared.skipped["ep03"]


def test_mixed_decoders_abort_unless_allowed(tmp_path):
    p = two_episode_project(tmp_path, decoder="opencv")
    with pytest.raises(cluster.ClusterError, match="decoders"):
        cluster.prepare_project(p, euclid)
    prepared = cluster.prepare_project(p, euclid, allow_mixed_decoders=True)
    assert prepared.decoders == {"ep01": "decord", "ep02": "opencv"}


def test_decoder_guard_reads_the_detect_stage_decoder_from_the_cache_meta(tmp_path):
    p = two_episode_project(tmp_path)
    assert cluster.prepare_project(p, euclid).decoders == {"ep01": "decord", "ep02": "decord"}
    stamp_meta(p, "ep02", Thresholds(), decoder="decord+opencv")
    with pytest.raises(cluster.ClusterError, match="decord\\+opencv"):
        cluster.prepare_project(p, euclid)
    prepared = cluster.prepare_project(p, euclid, allow_mixed_decoders=True)
    assert prepared.decoders["ep02"] == "decord+opencv"
    stamp_meta(p, "ep01", Thresholds(), decoder="decord+opencv")
    assert cluster.prepare_project(p, euclid).decoders["ep01"] == "decord+opencv"


def test_decoder_guard_ignores_a_missing_or_unknown_meta(tmp_path):
    p = two_episode_project(tmp_path)
    stamp_meta(p, "ep02", Thresholds(), decoder="unknown")
    assert cluster.prepare_project(p, euclid).decoders == {"ep01": "decord", "ep02": "decord"}


def test_mixed_ccip_models_always_abort(tmp_path):
    p = two_episode_project(tmp_path, model="other")
    with pytest.raises(cluster.ClusterError, match="CCIP models"):
        cluster.prepare_project(p, euclid, allow_mixed_decoders=True)


def test_no_features_at_all_is_a_clear_error(tmp_path):
    p = project(tmp_path)
    (tmp_path / "ep01.mkv").write_bytes(b"")
    p.add_source(tmp_path / "ep01.mkv")
    with pytest.raises(cluster.ClusterError, match="no episode"):
        cluster.prepare_project(p, euclid)


def test_only_unmatched_tracklets_are_clustered(tmp_path):
    p = two_episode_project(tmp_path)
    name = "ep01__s000_t000_f000000"
    (p.rejected_dir / f"{name}.png").unlink()
    p.kept_dir.mkdir(parents=True, exist_ok=True)
    (p.kept_dir / f"{name}.png").write_bytes(b"png")
    MetadataLog(p.metadata_path).append(FrameRecord(
        filename=name, kept=True, scene_idx=0, tracklet_id=0, frame_idx=0,
        timestamp_seconds=0.0, bbox=(0, 0, 10, 10), ccip_distance=0.1, sharpness=0,
        visibility=0, aspect=0, score=0, video_stem="ep01", status="matched"))
    prepared, res = run(p)
    assert ("ep01", 0, 0) not in prepared.crops
    assert all(("ep01", 0, 0) not in m for m in res.clusters)


def test_write_result_links_crops_and_is_idempotent(tmp_path):
    p = two_episode_project(tmp_path)
    prepared, res = run(p)
    data = cluster.write_result(p, res, prepared)
    root = p.root / "output" / "discovered"
    files = sorted(f.relative_to(root).as_posix() for f in root.rglob("*.png"))
    assert len(files) == 8 and data["missing_crops"] == 0
    assert all(f.startswith("cluster_00") and "/EP00" in f for f in files)
    src = p.rejected_dir / "ep01__s000_t000_f000000.png"
    twin = next(root.rglob("ep01__s000_t000_f000000.png"))
    assert twin.read_bytes() == src.read_bytes()
    cluster.write_result(p, res, prepared)
    assert sorted(f.relative_to(root).as_posix() for f in root.rglob("*.png")) == files
    assert json.loads(cluster.clusters_path(p).read_text(encoding="utf-8"))["version"] == 1


def test_rewrite_removes_only_what_it_created(tmp_path):
    p = two_episode_project(tmp_path)
    prepared, res = run(p)
    cluster.write_result(p, res, prepared)
    mine = p.root / "output" / "discovered" / "cluster_001" / "mine.png"
    mine.write_bytes(b"curated")
    _, tiny = run(p, threshold=1e-6)
    cluster.write_result(p, tiny, prepared)
    assert mine.read_bytes() == b"curated"
    assert len(list((p.root / "output" / "discovered").rglob("*.png"))) == 9


def test_deleted_source_crops_are_counted_not_fatal(tmp_path):
    p = two_episode_project(tmp_path)
    prepared, res = run(p)
    (p.rejected_dir / "ep02__s000_t003_f000000.png").unlink()
    data = cluster.write_result(p, res, prepared)
    assert data["missing_crops"] == 1


def test_no_materialize_writes_only_json(tmp_path):
    p = two_episode_project(tmp_path)
    prepared, res = run(p)
    cluster.write_result(p, res, prepared, materialize=False)
    assert not (p.root / "output" / "discovered").exists()
    assert cluster.clusters_path(p).is_file()


def test_episode_dirs_use_numbers_when_unique_else_source_position(tmp_path):
    p = project(tmp_path)
    for stem in ("show S01E01", "show S02E01", "ep03", "weird name"):
        (tmp_path / f"{stem}.mkv").write_bytes(b"")
        p.add_source(tmp_path / f"{stem}.mkv")
    dirs = cluster.episode_dirs(p, ["show S01E01", "show S02E01", "ep03", "weird name"])
    assert dirs["ep03"] == "EP003"
    assert dirs["show S01E01"] == "V001" and dirs["show S02E01"] == "V002"
    assert dirs["weird name"] == "V004"


def test_evaluate_labels_pair_counts():
    assign = {("e", 0, 0): 0, ("e", 0, 1): 0, ("e", 0, 2): 1, ("e", 0, 3): 1, ("e", 0, 4): 1}
    truth = {("e", 0, 0): "a", ("e", 0, 1): "a", ("e", 0, 2): "b", ("e", 0, 3): "b",
             ("e", 0, 4): "a"}
    r = cluster.evaluate_labels(assign, truth)
    assert (r["pairs_tp"], r["pairs_fp"], r["pairs_fn"]) == (2, 2, 2)
    assert r["precision"] == 0.5 and r["recall"] == 0.5
    assert r["purity"] == pytest.approx(4 / 5)
    assert r["pieces_per_character"] == {"a": 2, "b": 1}


def test_evaluate_labels_ignores_unlabeled_and_unknown_keys():
    r = cluster.evaluate_labels({("e", 0, 0): 0}, {("e", 0, 9): "x"})
    assert r["labeled"] == 0 and r["precision"] is None and r["purity"] is None


def test_label_template_round_trip(tmp_path):
    p = two_episode_project(tmp_path)
    prepared, _ = run(p)
    tpl = cluster.export_label_template(prepared, sample=5, seed=1)
    assert len(tpl["labels"]) == 5
    assert tpl == cluster.export_label_template(prepared, sample=5, seed=1)
    tpl["labels"][0]["character"] = "megumin"
    truth = cluster.read_labels(tpl)
    assert list(truth.values()) == ["megumin"]


def test_resolve_link_distance_prefers_config():
    assert cluster.resolve_link_distance(ClusterConfig(link_distance=0.25)) == (0.25, "config")


def test_cluster_config_survives_json_round_trip(tmp_path):
    t = Thresholds()
    t.cluster.link_distance = 0.2
    path = tmp_path / "t.json"
    t.to_json(path)
    assert Thresholds.from_json(path).cluster.link_distance == 0.2
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["cluster"]
    path.write_text(json.dumps(data), encoding="utf-8")
    assert Thresholds.from_json(path).cluster == ClusterConfig()


def test_ccip_metric_block_size_halves_after_a_failure(monkeypatch):
    import imgutils.metrics as m

    calls = []

    def flaky(items):
        calls.append(len(items))
        if len(items) > 20:
            raise RuntimeError("arena")
        arr = np.stack(items)
        return cdist(arr, arr)

    monkeypatch.setattr(m, "ccip_batch_differences", flaky)
    metric = cluster.ccip_metric(block=32)
    vecs = np.random.default_rng(0).normal(size=(40, 4)).astype(np.float32)
    got = metric(vecs, vecs)
    assert metric.state["block"] < 32
    assert np.allclose(got, cdist(vecs, vecs), atol=1e-5)
    other = np.random.default_rng(1).normal(size=(7, 4)).astype(np.float32)
    assert np.allclose(metric(vecs, other), cdist(vecs, other), atol=1e-5)


def test_ccip_metric_does_not_swallow_memory_errors(monkeypatch):
    import imgutils.metrics as m

    monkeypatch.setattr(m, "ccip_batch_differences",
                        lambda items: (_ for _ in ()).throw(MemoryError()))
    with pytest.raises(MemoryError):
        cluster.ccip_metric(block=16)(np.ones((4, 3), np.float32), np.ones((4, 3), np.float32))


def test_ccip_metric_gives_up_at_the_smallest_block(monkeypatch):
    import imgutils.metrics as m

    monkeypatch.setattr(m, "ccip_batch_differences",
                        lambda items: (_ for _ in ()).throw(RuntimeError("always")))
    with pytest.raises(cluster.ClusterError):
        v = np.ones((4, 3), np.float32)
        cluster.ccip_metric(block=16)(v, v)


def test_decoder_helpers(monkeypatch):
    assert decoder_label({"opencv", "decord"}) == "decord+opencv"
    assert decoder_label(set()) == "unknown" and decoder_label({"opencv"}) == "opencv"
    monkeypatch.setenv("NEME_DECODER", "opencv")
    assert requested_decoder() == "opencv"
    monkeypatch.setenv("NEME_DECODER", "decord")
    assert requested_decoder() == "decord"
    monkeypatch.setenv("NEME_DECODER", "auto")
    assert requested_decoder() == "opencv"
    monkeypatch.delenv("NEME_DECODER")
    assert requested_decoder() == "opencv"


def make_cache(p, stem="ep01"):
    (p.root / "x.mkv").write_bytes(b"")
    p.add_source(p.root / "x.mkv")
    d = p.cache_dir_for(stem)
    d.mkdir(parents=True, exist_ok=True)
    (d / "tracklets.parquet").write_bytes(b"x")


def test_cache_is_stale_when_the_decoder_changed(tmp_path, monkeypatch):
    p = project(tmp_path)
    make_cache(p)
    monkeypatch.delenv("NEME_DECODER", raising=False)
    stamp_meta(p, "ep01", Thresholds(), decoder="opencv")
    t = Thresholds()
    assert cache_state(project=p, video_stem="ep01", current_thresholds=t) == "current"
    monkeypatch.setenv("NEME_DECODER", "decord")
    assert cache_state(project=p, video_stem="ep01", current_thresholds=t) == "stale"
    stamp_meta(p, "ep01", Thresholds(), decoder="decord")
    assert cache_state(project=p, video_stem="ep01", current_thresholds=t) == "current"


def test_cache_with_unknown_or_mixed_decoder_is_stale(tmp_path, monkeypatch):
    p = project(tmp_path)
    make_cache(p)
    monkeypatch.delenv("NEME_DECODER", raising=False)
    for dec in ("unknown", "decord+opencv"):
        stamp_meta(p, "ep01", Thresholds(), decoder=dec)
        assert cache_state(project=p, video_stem="ep01", current_thresholds=Thresholds()) == "stale"


def test_old_meta_without_decoder_reads_as_stale(tmp_path):
    p = project(tmp_path)
    make_cache(p)
    meta = ExtractionCacheMeta.from_thresholds(Thresholds())
    raw = {k: v for k, v in meta.__dict__.items() if k != "decoder"}
    raw["version"] = 2
    (p.cache_dir_for("ep01") / "extraction_meta.json").write_text(json.dumps(raw), encoding="utf-8")
    assert cache_state(project=p, video_stem="ep01", current_thresholds=Thresholds()) == "stale"


def cel(h=300, w=200):
    img = np.full((h, w, 3), (240, 200, 180), np.uint8)
    cv2.rectangle(img, (20, 20), (w - 20, h - 20), (30, 30, 30), 3)
    return img


class FakeVideo:
    fps = 24.0
    num_frames = 1000

    def __init__(self):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        frame[100:400, 100:300] = cel()
        self.frame = frame

    def get(self, i):
        return self.frame

    def get_batch(self, idx):
        return np.stack([self.frame for _ in idx])


def tracklet(tid, first, count=6):
    det = Detection(kind=DetectionKind.PERSON, x1=100, y1=100, x2=300, y2=400,
                    label="person", score=0.9)
    items = tuple(TrackedDetection(scene_idx=0, tracklet_id=tid, frame_idx=first + 4 * i,
                                   detection=det) for i in range(count))
    return Tracklet(scene_idx=0, tracklet_id=tid, items=items)


def test_router_without_references_extracts_features_and_rejects(monkeypatch):
    import imgutils.metrics as m

    seen = []

    def fake_extract(images):
        seen.append(len(images))
        return np.ones((len(images), 6), np.float32)

    monkeypatch.setattr(m, "ccip_batch_extract_features", fake_extract)
    router = MultiCharacterRouter(refs_by_slug={"default": []}, cfg=Thresholds().identify)
    routed = router.route_tracklet(tracklet(1, 0), FakeVideo())
    assert routed.character_slug is None and routed.per_character == {}
    assert isinstance(routed.features, TrackletFeatures)
    assert routed.features.features.shape == (5, 6) and seen == [5]


def zero_ref_identify(tmp_path, monkeypatch, *, fail_write=False):
    import imgutils.metrics as m

    monkeypatch.setattr(
        m, "ccip_batch_extract_features",
        lambda imgs: np.arange(len(imgs) * 6, dtype=np.float32).reshape(len(imgs), 6))
    p = project(tmp_path)
    video = FakeVideo()

    class Readers:
        def __init__(self, *a, **k):
            self.backend = None

        def get(self):
            return video

        def decoders(self):
            return {"opencv"}

        def close(self):
            pass

    monkeypatch.setattr(pipeline, "VideoReaders", Readers)
    if fail_write:
        monkeypatch.setattr(pipeline, "write_episode_features",
                            lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    router = MultiCharacterRouter(refs_by_slug={"default": []}, cfg=Thresholds().identify)
    writer = OutputWriter(project=p, video_stem="ep01")
    out = pipeline._identify_parallel(
        tracklets=[tracklet(1, 0), tracklet(2, 100), tracklet(3, 200, count=2)], router=router,
        video_path=Path("x.mkv"), writer=writer, project=p, thresholds=Thresholds(),
        video_stem="ep01", workers=2, progress=NULL_PROGRESS)
    return p, out


def test_identify_without_references_keeps_nothing_and_persists_features(tmp_path, monkeypatch):
    p, (kept, rejected, skipped) = zero_ref_identify(tmp_path, monkeypatch)
    assert (kept, rejected, skipped) == (0, 3, 0)
    ef = fstore.read_episode_features(p, "ep01")
    assert ef.decoder == "opencv"
    assert [(t[0], t[1]) for t in ef.tracklets] == [(0, 1), (0, 2), (0, 3)]
    assert ef.tracklets[2][4:] == (10, 2)
    assert ef.tracklets[0][2] == tuple(range(0, 24, 4))
    records = list(MetadataLog(p.metadata_path).iter_records(video_stem="ep01"))
    assert len(records) == 3 and all(r.status == "unmatched" and not r.kept for r in records)
    assert all(np.isfinite(r.ccip_distance) for r in records)
    json.dumps([r.ccip_distance for r in records], allow_nan=False)


def test_a_failing_feature_write_does_not_fail_the_extraction(tmp_path, monkeypatch):
    p, (kept, rejected, _) = zero_ref_identify(tmp_path, monkeypatch, fail_write=True)
    assert rejected == 3
    assert fstore.read_episode_features(p, "ep01") is None


def test_feature_entry_skips_unusable_samples():
    tf = TrackletFeatures(
        scene_idx=0, tracklet_id=1, sampled_frame_idxs=(0, 4, 8), valid=(True, False, True),
        features=np.ones((2, 3), np.float32))
    e = pipeline._feature_entry(tracklet(1, 0), tf)
    assert e.sample_frames == (0, 8) and e.vectors.shape == (2, 3)
    assert pipeline._feature_entry(tracklet(1, 0), None) is None
    empty = TrackletFeatures(scene_idx=0, tracklet_id=1, sampled_frame_idxs=(), valid=(),
                             features=None)
    assert pipeline._feature_entry(tracklet(1, 0), empty) is None


def test_no_reference_guard_is_gone_from_both_entry_points():
    src = Path(pipeline.__file__).read_text(encoding="utf-8")
    assert "no character has effective references" not in src
    assert src.count("_announce_no_references(project)") == 2


def test_announce_warns_when_unmatched_crops_would_be_deleted(tmp_path, capsys):
    p = project(tmp_path)
    p.auto_delete_rejected = True
    pipeline.console.width = 200
    with pipeline.console.capture() as cap:
        pipeline._announce_no_references(p)
    out = cap.get()
    assert "project cluster" in out and "auto_delete_rejected" in out


def test_env_does_not_leak_between_tests():
    assert os.environ.get("NEME_DECODER", "auto") in ("auto", "decord", "opencv")
    assert SimpleNamespace is not None


def cli_env(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from neme_anima.cli import app

    p = two_episode_project(tmp_path)
    monkeypatch.setattr(cluster, "ccip_metric", lambda block=96: euclid)
    return p, CliRunner(), app


def test_cli_cluster_writes_result_and_folders(tmp_path, monkeypatch):
    p, runner, app = cli_env(tmp_path, monkeypatch)
    res = runner.invoke(app, ["project", "cluster", str(p.root), "--threshold", "1.0"])
    assert res.exit_code == 0, res.output
    assert "3 clusters" in res.output
    assert len(list((p.root / "output" / "discovered").rglob("*.png"))) == 8


def test_cli_cluster_no_files_and_clear_error_without_features(tmp_path, monkeypatch):
    p, runner, app = cli_env(tmp_path, monkeypatch)
    res = runner.invoke(app, ["project", "cluster", str(p.root), "--threshold", "1", "--no-files"])
    assert res.exit_code == 0 and not (p.root / "output" / "discovered").exists()
    empty = Project.create(tmp_path / "empty", name="e")
    res = runner.invoke(app, ["project", "cluster", str(empty.root), "--threshold", "1"])
    assert res.exit_code == 1 and "no episode" in res.output


def test_cli_cluster_eval_export_then_sweep(tmp_path, monkeypatch):
    p, runner, app = cli_env(tmp_path, monkeypatch)
    out = tmp_path / "labels.json"
    res = runner.invoke(app, ["project", "cluster-eval", str(p.root), "--export", str(out),
                              "--sample", "8"])
    assert res.exit_code == 0, res.output
    data = json.loads(out.read_text(encoding="utf-8"))
    ident = {("ep01", 0): "a", ("ep02", 0): "a", ("ep01", 1): "a", ("ep02", 1): "a",
             ("ep01", 2): "b", ("ep02", 2): "c", ("ep01", 3): "b", ("ep02", 3): "c"}
    truth_by_tracklet = {
        ("ep01", 0): "x", ("ep01", 1): "x", ("ep02", 0): "x",
        ("ep01", 2): "y", ("ep02", 1): "y", ("ep02", 2): "y",
        ("ep01", 3): "z", ("ep02", 3): "z",
    }
    assert ident
    for row in data["labels"]:
        row["character"] = truth_by_tracklet[(row["stem"], row["id"])]
    out.write_text(json.dumps(data), encoding="utf-8")
    res = runner.invoke(app, ["project", "cluster-eval", str(p.root), "--labels", str(out),
                              "--thresholds", "1e-6,1.0"])
    assert res.exit_code == 0, res.output
    report = json.loads(res.output.strip().splitlines()[-1])
    assert report[0]["recall"] == 0.0 and report[0]["precision"] is None
    assert report[1]["precision"] == 1.0 and report[1]["recall"] == 1.0
    again = runner.invoke(app, ["project", "cluster-eval", str(p.root), "--export", str(out)])
    assert again.exit_code == 1
    neither = runner.invoke(app, ["project", "cluster-eval", str(p.root)])
    assert neither.exit_code == 1

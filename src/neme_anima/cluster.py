"""Clustering ulang-identifikasi dua tingkat untuk tracklet tanpa referensi (Fase 4)."""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime

import numpy as np

from neme_anima.config import ClusterConfig
from neme_anima.extraction_cache import detect_decoder_of
from neme_anima.pipeline_progress import PipelineCancelled
from neme_anima.storage import cluster_store as cstore
from neme_anima.storage.cluster_store import (  # noqa: F401 - re-exported, tests and CLI use them
    cluster_name,
    clusters_path,
    episode_dirs,
)
from neme_anima.storage.db import connect, rebuild_episode
from neme_anima.storage.features import EpisodeFeatures, FeatureStoreError, read_episode_features
from neme_anima.storage.project import Project
from neme_anima.video import decoder_label

log = logging.getLogger("neme_anima.cluster")

RESULT_VERSION = 1
Key = tuple[int, int]
MetricFn = Callable[[np.ndarray, np.ndarray], np.ndarray]


class ClusterError(RuntimeError):
    pass


def ccip_metric(block: int = 96) -> MetricFn:
    from imgutils.metrics import ccip_batch_differences

    state = {"block": max(8, int(block))}

    def diagonal(a: np.ndarray) -> np.ndarray:
        return np.asarray(ccip_batch_differences(list(a)), dtype=np.float32)

    def tile(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        stacked = np.concatenate([a, b], axis=0)
        full = np.asarray(ccip_batch_differences(list(stacked)), dtype=np.float32)
        return full[:len(a), len(a):]

    def run(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        step = state["block"]
        symmetric = a is b
        out = np.zeros((len(a), len(b)), dtype=np.float32)
        for i in range(0, len(a), step):
            ai = a[i:i + step]
            for j in range(i if symmetric else 0, len(b), step):
                bj = b[j:j + step]
                if symmetric and i == j:
                    out[i:i + len(ai), j:j + len(bj)] = diagonal(ai)
                    continue
                out[i:i + len(ai), j:j + len(bj)] = tile(ai, bj)
                if symmetric:
                    out[j:j + len(bj), i:i + len(ai)] = out[i:i + len(ai), j:j + len(bj)].T
        return out

    def guarded(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        while True:
            try:
                return run(a, b)
            except (MemoryError, PipelineCancelled):
                raise
            except Exception as exc:  # noqa: BLE001
                if state["block"] <= 8:
                    raise ClusterError(
                        f"CCIP metric failed at block {state['block']}: {exc}") from exc
                state["block"] = max(8, state["block"] // 2)
                log.warning("CCIP metric call failed (%s); retrying with block %d",
                            type(exc).__name__, state["block"])

    guarded.state = state
    return guarded


def resolve_link_distance(cfg: ClusterConfig) -> tuple[float, str]:
    if cfg.link_distance > 0:
        return float(cfg.link_distance), "config"
    from imgutils.metrics import ccip_default_threshold

    return float(ccip_default_threshold()), "ccip_default_threshold"


def conflict_matrix(frames_per_tracklet: list[tuple[int, ...]]) -> np.ndarray:
    n = len(frames_per_tracklet)
    by_frame: dict[int, list[int]] = defaultdict(list)
    for i, frames in enumerate(frames_per_tracklet):
        for f in set(frames):
            by_frame[f].append(i)
    cannot = np.zeros((n, n), dtype=bool)
    for ids in by_frame.values():
        if len(ids) > 1:
            arr = np.asarray(ids)
            cannot[np.ix_(arr, arr)] = True
    np.fill_diagonal(cannot, False)
    return cannot


def group_distance(sample_dist: np.ndarray, groups: list[np.ndarray]) -> np.ndarray:
    n = len(groups)
    out = np.zeros((n, n), dtype=np.float32)
    if n == 0:
        return out
    size = len(sample_dist)
    width = max(len(g) for g in groups)
    pad = np.full((n, width), size, dtype=np.int64)
    for i, g in enumerate(groups):
        pad[i, :len(g)] = g
    ext = np.full((size + 1, size + 1), np.nan, dtype=np.float32)
    ext[:size, :size] = sample_dist
    step = max(1, 4_000_000 // max(1, n * width * width))
    for i0 in range(0, n, step):
        i1 = min(n, i0 + step)
        block = ext[pad[i0:i1, None, :, None], pad[None, :, None, :]]
        out[i0:i1] = np.nanmedian(block.reshape(i1 - i0, n, width * width), axis=2)
    np.fill_diagonal(out, 0.0)
    return out


def agglomerate(
    dist: np.ndarray, cannot: np.ndarray | None, threshold: float, linkage: str = "average",
) -> np.ndarray:
    if linkage not in ("average", "complete"):
        raise ClusterError(f"cluster.linkage must be average|complete, got {linkage!r}")
    n = len(dist)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    d = np.array(dist, dtype=np.float64, copy=True)
    d[np.isnan(d)] = np.inf
    if cannot is not None:
        d[cannot] = np.inf
    np.fill_diagonal(d, np.inf)
    size = np.ones(n)
    alive = np.ones(n, dtype=bool)
    label = np.arange(n)
    rowmin = d.min(axis=1)
    rowarg = d.argmin(axis=1)
    while True:
        i = int(np.argmin(rowmin))
        best = rowmin[i]
        if not np.isfinite(best) or best > threshold:
            break
        j = int(rowarg[i])
        a, b = (i, j) if i < j else (j, i)
        if linkage == "average":
            merged = (size[a] * d[a] + size[b] * d[b]) / (size[a] + size[b])
        else:
            merged = np.maximum(d[a], d[b])
        merged[a] = np.inf
        merged[b] = np.inf
        d[a, :] = merged
        d[:, a] = merged
        d[b, :] = np.inf
        d[:, b] = np.inf
        alive[b] = False
        size[a] += size[b]
        label[label == b] = a
        rowmin[b] = np.inf
        rowarg[b] = b
        column = d[:, a]
        stale = (rowarg == a) | (rowarg == b)
        stale[a] = True
        better = (~stale) & alive & (column < rowmin)
        rowmin[better] = column[better]
        rowarg[better] = a
        for k in np.nonzero(stale & alive)[0]:
            rowmin[k] = d[k].min()
            rowarg[k] = d[k].argmin()
    _, inverse = np.unique(label, return_inverse=True)
    return inverse.astype(np.int64)


@dataclass
class EpisodePrep:
    video_stem: str
    keys: list[Key]
    groups: list[np.ndarray]
    vectors: np.ndarray
    sample_dist: np.ndarray
    tracklet_dist: np.ndarray
    cannot: np.ndarray
    decoder: str = "unknown"


def prepare_episode(
    ef: EpisodeFeatures, eligible: set[Key], metric: MetricFn,
) -> EpisodePrep | None:
    picked = [t for t in ef.tracklets if (t[0], t[1]) in eligible]
    if not picked:
        return None
    keys: list[Key] = []
    groups: list[np.ndarray] = []
    chunks: list[np.ndarray] = []
    frames: list[tuple[int, ...]] = []
    offset = 0
    for scene, tid, all_frames, _samples, start, count in picked:
        keys.append((scene, tid))
        groups.append(np.arange(offset, offset + count))
        chunks.append(ef.vectors[start:start + count])
        frames.append(all_frames)
        offset += count
    vectors = np.concatenate(chunks, axis=0)
    sample_dist = np.asarray(metric(vectors, vectors), dtype=np.float32)
    return EpisodePrep(
        video_stem=ef.video_stem, keys=keys, groups=groups, vectors=vectors,
        sample_dist=sample_dist, tracklet_dist=group_distance(sample_dist, groups),
        cannot=conflict_matrix(frames), decoder=ef.decoder,
    )


def cluster_episode(prep: EpisodePrep, threshold: float, linkage: str) -> np.ndarray:
    return agglomerate(prep.tracklet_dist, prep.cannot, threshold, linkage)


def representatives(prep: EpisodePrep, member_idx: list[int], count: int) -> np.ndarray:
    rows = np.concatenate([prep.groups[i] for i in member_idx])
    if len(rows) <= count:
        return prep.vectors[rows]
    sub = prep.sample_dist[np.ix_(rows, rows)]
    order = np.argsort(sub.mean(axis=1), kind="stable")[:count]
    return prep.vectors[rows[np.sort(order)]]


@dataclass
class ClusterResult:
    threshold: float
    threshold_source: str
    linkage: str
    clusters: list[list[tuple[str, int, int]]]
    unclustered: list[tuple[str, int, int]] = field(default_factory=list)

    def assignment_by_stem(self) -> dict[tuple[str, int, int], int]:
        return {k: ci for ci, members in enumerate(self.clusters) for k in members}


def cluster_all(
    preps: list[EpisodePrep], threshold: float, cfg: ClusterConfig, metric: MetricFn,
) -> list[list[tuple[str, int, int]]]:
    nodes: list[tuple[int, list[tuple[str, int, int]]]] = []
    node_vectors: list[np.ndarray] = []
    for ei, prep in enumerate(preps):
        labels = cluster_episode(prep, threshold, cfg.linkage)
        by_label: dict[int, list[int]] = defaultdict(list)
        for ti, lab in enumerate(labels):
            by_label[int(lab)].append(ti)
        for lab in sorted(by_label):
            members = by_label[lab]
            nodes.append((ei, [(prep.video_stem, *prep.keys[ti]) for ti in members]))
            node_vectors.append(representatives(prep, members, max(1, cfg.reps_per_cluster)))
    if not nodes:
        return []
    stacked = np.concatenate(node_vectors, axis=0)
    groups: list[np.ndarray] = []
    offset = 0
    for vecs in node_vectors:
        groups.append(np.arange(offset, offset + len(vecs)))
        offset += len(vecs)
    sample_dist = np.asarray(metric(stacked, stacked), dtype=np.float32)
    node_dist = group_distance(sample_dist, groups)
    episode_of = np.asarray([ei for ei, _ in nodes])
    cannot = episode_of[:, None] == episode_of[None, :]
    np.fill_diagonal(cannot, False)
    labels = agglomerate(node_dist, cannot, threshold, cfg.linkage)
    merged: dict[int, list[tuple[str, int, int]]] = defaultdict(list)
    for (_, members), lab in zip(nodes, labels, strict=True):
        merged[int(lab)].extend(members)
    stem_order = {p.video_stem: i for i, p in enumerate(preps)}
    out = [sorted(m, key=lambda k: (stem_order[k[0]], k[1], k[2])) for m in merged.values()]
    out.sort(key=lambda m: (-len(m), stem_order[m[0][0]], m[0][1], m[0][2]))
    return out


def evaluate_labels(
    assignment: dict[tuple[str, int, int], int], truth: dict[tuple[str, int, int], str],
) -> dict:
    keys = [k for k in truth if k in assignment]
    tp = fp = fn = 0
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            same_label = truth[keys[i]] == truth[keys[j]]
            same_cluster = assignment[keys[i]] == assignment[keys[j]]
            if same_label and same_cluster:
                tp += 1
            elif same_cluster:
                fp += 1
            elif same_label:
                fn += 1
    per_cluster: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for k in keys:
        per_cluster[assignment[k]][truth[k]] += 1
    majority = sum(max(c.values()) for c in per_cluster.values())
    pieces: dict[str, set[int]] = defaultdict(set)
    for k in keys:
        pieces[truth[k]].add(assignment[k])
    return {
        "labeled": len(keys), "pairs_tp": tp, "pairs_fp": fp, "pairs_fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "purity": majority / len(keys) if keys else None,
        "clusters_touched": len(per_cluster),
        "pieces_per_character": {c: len(v) for c, v in sorted(pieces.items())},
    }


@dataclass
class Prepared:
    preps: list[EpisodePrep]
    skipped: dict[str, str]
    eligible_counts: dict[str, int]
    crops: dict[tuple[str, int, int], str | None]
    decoders: dict[str, str]
    ccip_model: str


def unmatched_crops(project: Project, video_stem: str) -> dict[Key, str]:
    out: dict[Key, str] = {}
    with connect(project.db_path) as conn:
        rows = conn.execute(
            "SELECT scene_idx, tracklet_id, crop_path FROM detections "
            "WHERE video_stem=? AND status='unmatched' ORDER BY filename", (video_stem,))
        for scene, tid, crop in rows:
            out[(int(scene), int(tid))] = str(crop)
    return out


def _episode_decoder_label(project: Project, stem: str, identify_label: str) -> str:
    """Decoders of BOTH stages: tracklets come from detect, features from identify.

    The feature file only knows the identify decoder, so an episode whose detect stage
    switched decoders halfway (label ``decord+opencv`` in the cache meta) used to pass
    as pure ``decord``. The union of both labels is compared instead.
    """
    parts: set[str] = set()
    for label in (identify_label, detect_decoder_of(project, stem)):
        if label and label != "unknown":
            parts.update(label.split("+"))
    return decoder_label(parts)


def prepare_project(
    project: Project, metric: MetricFn, *, allow_mixed_decoders: bool = False,
    say: Callable[[str], None] = lambda _m: None,
) -> Prepared:
    stems: list[str] = []
    for i in range(len(project.sources)):
        stem = project.video_stem(i)
        if stem not in stems:
            stems.append(stem)
    loaded: list[tuple[str, EpisodeFeatures]] = []
    skipped: dict[str, str] = {}
    for stem in stems:
        try:
            ef = read_episode_features(project, stem)
        except FeatureStoreError as exc:
            skipped[stem] = str(exc)
            continue
        if ef is None:
            skipped[stem] = "no persisted CCIP features (run extract or rerun for this episode)"
            continue
        loaded.append((stem, ef))
    if not loaded:
        raise ClusterError("no episode has persisted CCIP features; run `project extract` first")
    models = {ef.ccip_model for _, ef in loaded}
    if len(models) > 1:
        raise ClusterError(f"episodes were embedded with different CCIP models: {sorted(models)}")
    decoders = {stem: _episode_decoder_label(project, stem, ef.decoder) for stem, ef in loaded}
    if len(set(decoders.values())) > 1 and not allow_mixed_decoders:
        raise ClusterError(
            f"episodes were processed with different decoders {decoders}; results of "
            "different decoders are not comparable (pass --allow-mixed-decoders to override)")
    preps: list[EpisodePrep] = []
    eligible_counts: dict[str, int] = {}
    crops: dict[tuple[str, int, int], str | None] = {}
    for stem, ef in loaded:
        rebuild_episode(project, stem)
        found = unmatched_crops(project, stem)
        eligible_counts[stem] = len(found)
        say(f"{stem}: {len(found)} unmatched tracklets, {len(ef.tracklets)} with features")
        prep = prepare_episode(ef, set(found), metric)
        if prep is None:
            skipped[stem] = "no unmatched tracklet has features"
            continue
        preps.append(prep)
        for key, crop in found.items():
            crops[(stem, *key)] = crop
    if not preps:
        raise ClusterError("nothing to cluster: no unmatched tracklet has persisted features")
    return Prepared(
        preps=preps, skipped=skipped, eligible_counts=eligible_counts, crops=crops,
        decoders=decoders, ccip_model=next(iter(models)),
    )


def run_clustering(
    prepared: Prepared, cfg: ClusterConfig, metric: MetricFn, *,
    threshold: float | None = None, say: Callable[[str], None] = lambda _m: None,
) -> ClusterResult:
    if threshold is not None:
        value, source = float(threshold), "cli"
    else:
        value, source = resolve_link_distance(cfg)
    say(f"threshold {value:.4f} ({source}), linkage {cfg.linkage}")
    clusters = cluster_all(prepared.preps, value, cfg, metric)
    clustered = {k for m in clusters for k in m}
    return ClusterResult(
        threshold=value, threshold_source=source, linkage=cfg.linkage, clusters=clusters,
        unclustered=sorted(set(prepared.crops) - clustered),
    )


def write_result(
    project: Project, result: ClusterResult, prepared: Prepared, *, materialize: bool = True,
    discard_edits: bool = False,
) -> dict:
    """Store ``result`` in the project database (authoritative since Fase 6), make
    ``output/discovered`` match it, and rewrite ``database/clusters.json``.

    Raises :class:`ClusterError` while a person-edited cluster exists, unless
    ``discard_edits`` (the old state is backed up first).
    """
    stems = [p.video_stem for p in prepared.preps]
    run = {
        "created_at": datetime.now(UTC).isoformat(),
        "threshold": result.threshold, "threshold_source": result.threshold_source,
        "linkage": result.linkage, "ccip_model": prepared.ccip_model,
        "decoders": prepared.decoders, "episode_dirs": episode_dirs(project, stems),
        "eligible_tracklets": prepared.eligible_counts, "skipped_episodes": prepared.skipped,
    }
    try:
        cstore.replace_auto(project, result.clusters, run, materialize=materialize,
                            discard_edits=discard_edits)
    except cstore.ClusterEditedError as exc:
        raise ClusterError(str(exc)) from exc
    cstore.sync_files(project, purge=not materialize)
    return cstore.export_json(project)


def export_label_template(
    prepared: Prepared, sample: int, seed: int,
) -> dict:
    rng = np.random.default_rng(seed)
    keys = sorted(prepared.crops)
    take = min(sample, len(keys))
    chosen = sorted(rng.choice(len(keys), size=take, replace=False).tolist()) if take else []
    return {
        "note": "isi `character` dengan nama karakter; null = tidak tahu / lewati",
        "labels": [
            {"stem": keys[i][0], "scene": keys[i][1], "id": keys[i][2],
             "crop": prepared.crops[keys[i]], "character": None}
            for i in chosen
        ],
    }


def read_labels(data: dict) -> dict[tuple[str, int, int], str]:
    truth: dict[tuple[str, int, int], str] = {}
    for row in data.get("labels", []):
        name = row.get("character")
        if name:
            truth[(str(row["stem"]), int(row["scene"]), int(row["id"]))] = str(name)
    return truth


def labels_from_curated(project: Project) -> dict[tuple[str, int, int], str]:
    """Ground truth from the UI: every tracklet in a cluster a person edited, labeled with that
    cluster's name. Lets ``cluster-eval`` sweep the link distance against YOUR curation instead of
    a hand-written labels file (Fase 4: no labels existed, so cluster purity was never measured).
    Note the bias: curated clusters start from the algorithm's proposal."""
    ensure = cstore.ensure_imported(project)
    del ensure
    truth: dict[tuple[str, int, int], str] = {}
    with connect(project.db_path) as conn:
        for stem, scene, tid, name in conn.execute(
                "SELECT m.video_stem, m.scene_idx, m.tracklet_id, c.name FROM cluster_members m "
                "JOIN clusters c ON c.cluster_id=m.cluster_id WHERE c.edited=1"):
            truth[(stem, int(scene), int(tid))] = str(name)
    return truth

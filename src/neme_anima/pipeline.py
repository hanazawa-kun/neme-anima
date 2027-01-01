"""End-to-end orchestration for project-centric extraction + rerun."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import logging
import math
from pathlib import Path

import numpy as np
from PIL import Image
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from neme_anima.config import Thresholds
from neme_anima.crop import crop_frame
from neme_anima.dedup import dedup_kept_for_video
from neme_anima.detect import Detector, FrameDetections
from neme_anima.bounded import iter_bounded
from neme_anima.extraction_cache import mark_run_complete, mark_run_started, stamp_meta
from neme_anima.frame_select import select_frames
from neme_anima.fsutil import safe_unlink
from neme_anima.identify import MultiCharacterRouter, sample_positions
from neme_anima.output import OutputWriter
from neme_anima.pipeline_progress import NULL_PROGRESS, PipelineCancelled, PipelineProgress
from neme_anima.quality import assess_crop
from neme_anima.scheduler import (
    overlap_disabled_by_env, overlap_limit, scene_key, scene_prefetcher,
)
from neme_anima.storage.db import rebuild_episode
from neme_anima.storage.features import TrackletFeatureEntry, write_episode_features
from neme_anima.storage.metadata import FrameRecord
from neme_anima.storage.project import Project, Source
from neme_anima.tag import Tagger, join_sidecar
from neme_anima.track import Tracklet, effective_track_fps, track_scene
from neme_anima.perf import (
    MemoryPressureError,
    ReaderMemoryGovernor,
    VideoReaders,
    detect_memory_budget_mb,
    system_memory,
    memory_is_low,
    memory_report,
    note,
    phase,
    profile_run,
    resolve_workers,
)
from neme_anima.video import (
    CachedVideo, Video, decoder_label, decoder_policy, detect_scenes, requested_decoder,
)

console = Console()
logger = logging.getLogger(__name__)


def _report_failure(project: Project, stage: str, what: str, exc: BaseException) -> str:
    """Record one isolated failure loudly (console + log + output/errors.log).

    A single bad frame/tracklet must not throw away hours of work, but it must
    never vanish either: every failure is counted, written down and surfaced in
    the stage summary.
    """
    line = f"[{stage}] {what}: {type(exc).__name__}: {exc}"
    logger.error(line, exc_info=exc)
    console.print(f"[red]{line}[/red]")
    try:
        path = project.root / "output" / "errors.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8", newline="\n") as f:
            f.write(line.replace("\n", " ") + "\n")
    except OSError:
        pass
    return line


def _gpu_warnings(progress: PipelineProgress) -> None:
    """Tell the user (UI + console) if any model fell back to the CPU."""
    from neme_anima._winenv import GPU_DEGRADED

    note(progress, gpu_degraded=list(GPU_DEGRADED))
    for msg in GPU_DEGRADED:
        console.print(f"[bold yellow]GPU WARNING:[/bold yellow] {msg}")
        progress.stage_message("setup", f"GPU WARNING: {msg[:160]}")


def _flush_cuda_cache() -> None:
    """Release PyTorch's CUDA allocator pool back to CUDA.

    PyTorch's caching allocator never returns freed GPU memory to CUDA on its
    own — it holds the pool for potential reuse. ONNX Runtime's
    CUDAExecutionProvider allocates directly from CUDA, so it cannot claim the
    memory PyTorch is sitting on. Flushing before (and periodically during) the
    WD14 tagging loop gives the ONNX arena the headroom it needs and prevents
    gradual VRAM exhaustion on cards with <= 32 GB.
    """
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


_IMGUTILS_LRU_CACHES: tuple[tuple[str, tuple[str, ...]], ...] = (
    # WD14 tagger: ONNX session for the chosen model (e.g. EVA02_Large ~1.5 GB).
    ("imgutils.tagging.wd14", ("_get_wd14_model",)),
    # Person + face YOLOv8 detectors share one cache keyed by repo_id.
    ("imgutils.generic.yolo", ("_open_models_for_repo_id",)),
    # CCIP feat + metric sessions used by identify (router) and dedup.
    ("imgutils.metrics.ccip", (
        "_open_feat_model", "_open_metric_model",
        "_open_metrics", "_open_cluster_metrics",
    )),
)


def _release_pipeline_models() -> None:
    """Drop heavy GPU references and force the allocator to give VRAM back.

    Called from a ``finally`` in both pipeline entry points so a crash
    in the middle of a run still releases the model sessions. Each
    GPU-using imgutils subsystem (WD14, YOLO, CCIP) lazy-loads its ONNX
    ``InferenceSession`` into a module-level ``ts_lru_cache``. Dropping
    a ``Detector`` / ``Router`` / ``Tagger`` wrapper does NOT release
    those sessions — the lru_cache pins them for the life of the
    process. ``cache_clear()`` is the only path that breaks the
    reference, and ``gc.collect()`` then has to fire to actually run
    the ONNX destructors that release device memory. The CUDA flush at
    the end is just for PyTorch's pool (ONNX has its own).
    """
    import importlib

    from neme_anima.tag import reset_batch_caps
    reset_batch_caps()
    for module_path, fn_names in _IMGUTILS_LRU_CACHES:
        try:
            mod = importlib.import_module(module_path)
        except Exception:  # noqa: BLE001
            continue
        for fn_name in fn_names:
            fn = getattr(mod, fn_name, None)
            clear = getattr(fn, "cache_clear", None)
            if callable(clear):
                try:
                    clear()
                except Exception:  # noqa: BLE001
                    pass
    try:
        from neme_anima.detect import release_shared_sessions
        release_shared_sessions()
    except Exception:  # noqa: BLE001
        pass
    import gc
    gc.collect()
    _flush_cuda_cache()


def _announce_no_references(project: Project) -> None:
    console.print(
        "[yellow]no references: every tracklet goes to unmatched; run "
        "`neme-anima project cluster` after the episodes are done[/yellow]")
    if project.auto_delete_rejected:
        console.print(
            "[bold yellow]auto_delete_rejected is on: unmatched crops are deleted after "
            "identify and clusters will have no images[/bold yellow]")


def _make_progress() -> Progress:
    return Progress(
        TextColumn("[bold blue]{task.description}"),
        BarColumn(), MofNCompleteColumn(),
        TimeElapsedColumn(), TimeRemainingColumn(),
        console=console, transient=False,
    )


def _resolve_thresholds(project: Project) -> Thresholds:
    """Merge project.thresholds_overrides over the dataclass defaults."""
    base = Thresholds()
    overrides = project.thresholds_overrides or {}
    for section_name, section_overrides in overrides.items():
        section = getattr(base, section_name, None)
        if section is None:
            continue
        for k, v in section_overrides.items():
            if not hasattr(section, k):
                continue
            # ``TagConfig.exclude_tags`` is annotated ``tuple[str, ...]``
            # but JSON deserializes it as a list. Coerce so the runtime
            # type matches the annotation (also keeps set(...) callers
            # tolerant if the field ever ends up in a typed protocol).
            if section_name == "tag" and k == "exclude_tags":
                v = tuple(v)
            setattr(section, k, v)
    return base


def run_extract(
    *, project: Project, source_idx: int,
    progress: PipelineProgress | None = None,
    release_models: bool = True,
    next_source_idx: int | None = None,
) -> None:
    with profile_run(
        project=project, kind="extract", progress=progress or NULL_PROGRESS,
        release_models=release_models,
    ) as progress:
        try:
            _run_extract_inner(
                project=project, source_idx=source_idx, progress=progress,
                release_models=release_models, next_source_idx=next_source_idx,
            )
        except PipelineCancelled:
            raise
        except MemoryError as exc:
            detail = f"out of memory ({memory_report()})"
            progress.stage_fail("setup", detail)
            raise MemoryPressureError(detail) from exc
        except Exception as exc:
            progress.stage_fail("setup", f"{type(exc).__name__}: {exc}")
            raise


def _allowed_frame_ranges(
    source: Source, fps: float,
) -> list[tuple[int, int]] | None:
    """Convert a source's saved ``segments`` (in seconds) into frame ranges
    using the video's actual ``fps``. Returns ``None`` when no segments are
    configured so callers can short-circuit to "process the whole video"
    without ever building a sentinel range. Each range is half-open
    ``[start_frame, end_frame)`` like :class:`Scene` and is clamped to
    ``start_frame >= 0`` (``end_frame`` is not capped to ``num_frames``
    here — the scene-clip step does that intersection in one place).
    """
    if not source.segments:
        return None
    out: list[tuple[int, int]] = []
    for seg in source.segments:
        start_f = max(0, int(round(seg.start_seconds * fps)))
        end_f = int(round(seg.end_seconds * fps))
        if end_f > start_f:
            out.append((start_f, end_f))
    return out or None


def _scene_request(source: Source, video_path: Path, thresholds: Thresholds,
                   workers: dict, fps: float):
    ranges = _allowed_frame_ranges(source, fps)
    key = scene_key(
        video_path, threshold=thresholds.scene.threshold,
        min_len=thresholds.scene.min_scene_len_frames, ranges=ranges,
        workers=workers["scene"])
    return ranges, key


def _scene_tag(project: Project, source_idx: int) -> str:
    return f"{project.root}::{project.video_stem(source_idx)}"


def _prefetch_producer(project: Project, source_idx: int):
    def producer(should_cancel):
        thresholds = _resolve_thresholds(project)
        workers = resolve_workers(thresholds.perf)
        source = project.sources[source_idx]
        video_path = Path(source.path)
        probe = Video(video_path)
        try:
            fps = probe.fps
        finally:
            probe.close()
        ranges, key = _scene_request(source, video_path, thresholds, workers, fps)
        scenes = detect_scenes(
            video_path, content_threshold=thresholds.scene.threshold,
            min_scene_len_frames=thresholds.scene.min_scene_len_frames,
            time_ranges=ranges, workers=workers["scene"], cancel_check=should_cancel)
        return key, scenes
    return producer


def _start_scene_prefetch(project: Project, next_source_idx: int | None,
                          thresholds: Thresholds, workers: dict,
                          progress: PipelineProgress) -> str | None:
    """Begin scanning the next episode's scenes while this one uses the GPU (None = not started)."""
    if next_source_idx is None or overlap_disabled_by_env():
        return None
    if overlap_limit(thresholds.perf.overlap_episodes) < 2 or workers["scene"] < 2:
        return None
    if not 0 <= next_source_idx < len(project.sources):
        return None
    if memory_is_low():
        console.print("[yellow]memory is low; scene prefetch for the next episode skipped[/yellow]")
        note(progress, scene_prefetch_next="skipped_low_memory")
        return None
    tag = _scene_tag(project, next_source_idx)
    started = scene_prefetcher.submit(tag, _prefetch_producer(project, next_source_idx))
    note(progress, scene_prefetch_next="started" if started else "busy")
    return tag if started else None


def _run_extract_inner(
    *, project: Project, source_idx: int, progress: PipelineProgress,
    release_models: bool, next_source_idx: int | None = None,
) -> None:
    prefetch_tag: str | None = None
    completed = False
    try:
        from neme_anima._winenv import ensure_onnxruntime
        ensure_onnxruntime()  # fail early with a real diagnosis, not an imgutils pip-install spiral
        if memory_is_low():
            console.print(
                f"[yellow]memory is low before this episode ({memory_report()}); "
                "releasing cached models first[/yellow]")
            _release_pipeline_models()
        progress.stage_start("setup", "Setup", message="Loading video and references")
        thresholds = _resolve_thresholds(project)
        workers = resolve_workers(thresholds.perf)
        console.print(f"workers: {workers}")
        source = project.sources[source_idx]
        video_path = Path(source.path)
        video_stem = project.video_stem(source_idx)
        note(progress, video_stem=video_stem, workers=workers)
        refs_by_slug = _refs_by_character(project, source_idx)
        if not any(refs_by_slug.values()):
            _announce_no_references(project)

        writer = OutputWriter(project=project, video_stem=video_stem)
        # Scoped wipe: clear only frames belonging to characters that are
        # active in THIS run (those with at least one effective ref). Frames
        # whose owning character has all refs opted-out for this source are
        # preserved — the user's curation on those characters survives.
        # Rejected samples always wipe regardless. The legacy "wipe
        # everything" behaviour is recoverable by clearing per-character
        # refs OR by deleting the files manually.
        preserve_slugs = _preserve_set_from_refs_by_slug(project, refs_by_slug)
        mark_run_started(project, video_stem)
        wipe_report = _wipe_outputs_for_stem(
            project, video_stem, preserve_owned_by=preserve_slugs,
        )
        console.rule(f"[bold]neme-anima[/bold] :: {video_path.name}")
        total_refs = sum(len(v) for v in refs_by_slug.values())
        active_chars = sum(1 for v in refs_by_slug.values() if v)
        if wipe_report["preserved"]:
            console.print(
                f"preserved: {wipe_report['preserved']} frame"
                f"{'s' if wipe_report['preserved'] != 1 else ''} from "
                f"non-active character"
                f"{'s' if len(preserve_slugs) != 1 else ''} "
                f"({', '.join(sorted(preserve_slugs)) or 'none'})"
            )
        console.print(
            f"refs: {total_refs} effective across {active_chars} "
            f"character{'s' if active_chars != 1 else ''}"
        )

        vid = Video(video_path)
        console.print(f"video: {vid.num_frames} frames @ {vid.fps:.2f} fps "
                      f"({vid.duration_seconds:.1f} s)")
        note(progress, video_frames=vid.num_frames, video_fps=round(vid.fps, 3),
             video_seconds=round(vid.duration_seconds, 1), refs=total_refs, characters=active_chars)
        progress.stage_done(
            "setup",
            message=(
                f"{vid.num_frames:,} frames @ {vid.fps:.1f} fps · "
                f"{total_refs} ref{'s' if total_refs != 1 else ''} "
                f"× {active_chars} char{'s' if active_chars != 1 else ''}"
            ),
        )

        progress.raise_if_cancelled()
        progress.stage_start("scenes", "Scene detection", message="Analysing shots")
        # When the user has restricted this source to a set of time segments,
        # hand the frame ranges to detect_scenes so PySceneDetect only scans
        # those windows. ContentDetector is a purely local frame-to-frame
        # algorithm, so per-window scans produce the same cuts as a whole-
        # video scan clipped to the same windows — at a fraction of the
        # wall-clock cost on a long source. ``None`` (no segments configured)
        # keeps the legacy whole-video path byte-identical.
        allowed_ranges, skey = _scene_request(source, video_path, thresholds, workers, vid.fps)
        scenes = None
        outcome = scene_prefetcher.take(
            _scene_tag(project, source_idx), skey, cancel_check=progress.raise_if_cancelled)
        if outcome.status == "hit":
            scenes = outcome.scenes
            note(progress, scene_prefetch="hit",
                 scene_prefetch_compute_s=round(outcome.compute_s, 1),
                 scene_prefetch_wait_s=round(outcome.wait_s, 1),
                 scene_overlap_s=round(outcome.overlap_s, 1))
            # Report what happened, not a benefit: the scan ran beside the previous episode's
            # detect/identify and slowed detect by ~30 % at the PC target (Fase 5.1), so the
            # time "hidden" is not time saved. Compare wall totals with NEME_OVERLAP_EPISODES=1.
            console.print(f"scenes: prefetched (background scan {outcome.compute_s:.1f} s, "
                          f"waited {outcome.wait_s:.1f} s before detect)")
        else:
            note(progress, scene_prefetch=outcome.status)
            if outcome.status in ("failed", "stale"):
                console.print(f"[yellow]scene prefetch {outcome.status}; detecting scenes now"
                              f"{': ' + outcome.error if outcome.error else ''}[/yellow]")
            scenes = detect_scenes(
                video_path,
                content_threshold=thresholds.scene.threshold,
                min_scene_len_frames=thresholds.scene.min_scene_len_frames,
                time_ranges=allowed_ranges,
                workers=workers["scene"],
                on_progress=lambda d, n: progress.stage_message(
                    "scenes", f"Analysing shots · {d}/{n} chunks"),
            )
        if allowed_ranges is not None:
            console.print(
                f"segments: {len(source.segments)} time range(s) → "
                f"{len(scenes)} scene(s)"
            )
            if not scenes:
                raise ValueError(
                    "configured segments do not overlap the video — every range "
                    "falls outside the video (or past its duration of "
                    f"{vid.duration_seconds:.1f}s)"
                )
        console.print(f"scenes: {len(scenes)}")
        writer.write_scenes(scenes)
        progress.stage_done("scenes", message=f"{len(scenes)} scene{'s' if len(scenes)!=1 else ''}")
        prefetch_tag = _start_scene_prefetch(
            project, next_source_idx, thresholds, workers, progress)

        progress.raise_if_cancelled()
        with phase(progress, "ref_init"):
            router = MultiCharacterRouter(refs_by_slug=refs_by_slug, cfg=thresholds.identify)
        _gpu_warnings(progress)
        detector = Detector(
            person_score_min=thresholds.detect.person_score_min,
            face_score_min=thresholds.detect.face_score_min,
        )

        stride = max(1, thresholds.detect.frame_stride)
        total_frames = sum(len(range(s.start_frame, s.end_frame, stride)) for s in scenes)
        note(progress, scenes=len(scenes), stride=stride, frames_scanned=total_frames,
             detect_faces=bool(thresholds.detect.detect_faces))

        progress.stage_start(
            "detect", "Person detection",
            total=total_frames,
            message=f"0 / {total_frames:,} frames",
        )
        detect_report: dict = {}
        per_scene = _detect_parallel(
            video_path=video_path, scenes=scenes, stride=stride, detector=detector,
            with_faces=thresholds.detect.detect_faces, workers=workers["detect"],
            chunk=max(4, thresholds.perf.detect_chunk_frames), progress=progress,
            total_frames=total_frames, report=detect_report,
        )
        detect_decoder = detect_report.get("decoder", "unknown")
        note(progress, detect_decoder=detect_decoder)
        progress.stage_done("detect", message=f"{total_frames:,} frames scanned")

        progress.stage_start("track", "Tracking", message="Building tracklets")
        tracklets: list[Tracklet] = []
        track_cfg = thresholds.track
        track_cfg = type(track_cfg)(
            track_thresh=track_cfg.track_thresh, match_thresh=track_cfg.match_thresh,
            frame_rate=effective_track_fps(vid.fps, stride),
            track_buffer=track_cfg.track_buffer, min_tracklet_len=track_cfg.min_tracklet_len,
        )
        for scene in scenes:
            scene_dets = per_scene.get(scene.index, [])
            if scene_dets:
                tracklets.extend(track_scene(scene.index, scene_dets, track_cfg))
        console.print(f"tracklets: {len(tracklets)}")
        note(progress, tracklets=len(tracklets), track_fps=round(track_cfg.frame_rate, 3),
             track_max_lost_steps=max(1, int(track_cfg.frame_rate / 30.0 * track_cfg.track_buffer)))
        writer.write_tracklets(tracklets)
        # Stamp the cache freshness snapshot AFTER the parquet writes so the
        # state on disk is internally consistent — extraction_meta.json is
        # written if and only if both scenes.parquet and tracklets.parquet
        # are present and reflect the current scene/detect/track thresholds.
        stamp_meta(project, video_stem, thresholds, decoder=detect_decoder)
        progress.stage_done("track", message=f"{len(tracklets)} tracklet{'s' if len(tracklets)!=1 else ''}")

        progress.stage_start(
            "identify", "Identify · select · save",
            total=len(tracklets),
            message=f"0 / {len(tracklets)} tracklets",
        )
        kept, rejected, skipped_collisions = _identify_parallel(
            tracklets=tracklets, router=router, video_path=video_path,
            writer=writer, project=project, thresholds=thresholds,
            video_stem=video_stem, workers=workers["identify"], progress=progress,
        )

        summary_msg = f"kept {kept} · rejected {rejected}"
        if skipped_collisions:
            summary_msg += f" · {skipped_collisions} preserved-owner collision(s) skipped"
        progress.stage_done("identify", message=summary_msg)

        dedup_report = dedup_kept_for_video(
            project=project, video_stem=video_stem,
            cfg=thresholds.dedup, progress=progress,
        )

        _run_tag_stage(
            project=project, video_stem=video_stem, thresholds=thresholds,
            progress=progress, pause=project.pause_before_tag,
            preserve_owned_by=preserve_slugs,
        )

        _maybe_delete_rejected_for_stem(project, video_stem)
        _index_episode(project, video_stem)
        mark_run_complete(project, video_stem)

        progress.finish({
            "kept": kept - dedup_report.removed,
            "rejected": rejected + dedup_report.removed,
            "deduped": dedup_report.removed,
        })

        console.rule("[bold green]done[/bold green]")
        console.print(
            f"kept: {kept - dedup_report.removed}  rejected: {rejected + dedup_report.removed}"
            f"  (dedup removed {dedup_report.removed})  output: {project.kept_dir}"
        )
        completed = True
    finally:
        if prefetch_tag is not None and not completed:
            scene_prefetcher.cancel(prefetch_tag)
        if release_models:
            _release_pipeline_models()
        else:
            import gc

            gc.collect()


def _detect_parallel(
    *, video_path: Path, scenes, stride: int, detector: Detector, with_faces: bool,
    workers: int, chunk: int, progress: PipelineProgress, total_frames: int,
    report: dict | None = None,
) -> dict[int, list[FrameDetections]]:
    """Decode + detect many chunks concurrently.

    Each thread owns a decord reader (decode runs outside the GIL) and calls the
    shared, thread-safe ONNX session, so CPU decode/pre-processing of one chunk
    overlaps GPU inference of another. Results are re-sorted by frame so the
    output is identical to the old sequential loop. At most ``2 * workers`` chunks
    are queued at any time and a failure cancels everything still queued. A
    :class:`ReaderMemoryGovernor` recycles the decoders whenever the process grows
    past its decode budget, so native decoder memory cannot accumulate over a
    whole episode.
    """
    readers = VideoReaders(video_path, workers=workers)
    governor = _make_governor(readers, progress)
    tasks: list[tuple[int, int, int]] = []
    for sc in scenes:
        step = chunk * stride
        for s0 in range(sc.start_frame, sc.end_frame, step):
            tasks.append((sc.index, s0, min(s0 + step, sc.end_frame)))

    def run(task: tuple[int, int, int]):
        scene_idx, s0, e0 = task
        progress.raise_if_cancelled()
        vid = readers.get()
        items = list(vid.iter_frames(start=s0, end=e0, stride=stride, batch_size=chunk))
        dets = detector.detect_frames(items, with_faces=with_faces)
        return [(scene_idx, fd) for fd in dets]

    per_scene: dict[int, list[FrameDetections]] = defaultdict(list)
    done = 0

    def absorb(res) -> None:
        nonlocal done
        progress.raise_if_cancelled()
        for scene_idx, fd in res:
            per_scene[scene_idx].append(fd)
        done += len(res)
        progress.stage_advance("detect", n=len(res))
        progress.stage_message("detect", f"{done:,} / {total_frames:,} frames")
        if governor is not None:
            governor.tick(done)

    try:
        if governor is not None:
            governor.start()
        with _make_progress() as p:
            ptask = p.add_task("detect", total=total_frames)
            if not tasks:
                return per_scene
            res0 = run(tasks[0])
            absorb(res0)
            p.advance(ptask, len(res0))
            queue = iter(tasks[1:])
            window = max(2, workers * 2)
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="detect") as pool:
                inflight: set = set()
                try:
                    while True:
                        while len(inflight) < window:
                            nxt = next(queue, None)
                            if nxt is None:
                                break
                            inflight.add(pool.submit(run, nxt))
                        if not inflight:
                            break
                        finished, inflight = wait(inflight, return_when=FIRST_COMPLETED)
                        for fut in finished:
                            res = fut.result()
                            absorb(res)
                            p.advance(ptask, len(res))
                except BaseException:
                    pool.shutdown(wait=True, cancel_futures=True)
                    raise
    finally:
        if governor is not None:
            governor.stop()
        if report is not None:
            names = set(getattr(readers, "decoders", lambda: set())())
            if governor is not None and governor.downgraded:
                names.add(requested_decoder())
            report["decoder"] = decoder_label(names)
        readers.close()
    for lst in per_scene.values():
        lst.sort(key=lambda fd: fd.frame_idx)
    return per_scene


def _make_governor(readers, progress) -> ReaderMemoryGovernor | None:
    """Decoder memory governor for a parallel decode stage (None = disabled/unsupported)."""
    if not callable(getattr(readers, "recycle", None)):
        return None
    mem = system_memory()
    budget = detect_memory_budget_mb(mem["total_mb"] if mem else 0.0)
    if budget <= 0:
        return None
    policy = decoder_policy()
    switch_to = policy.fallback if policy.primary == "decord" else None
    return ReaderMemoryGovernor(
        readers, budget_mb=budget, guard=getattr(progress, "memory_guard", None),
        fallback_backend=switch_to)


def _identify_parallel(
    *, tracklets: list[Tracklet], router: MultiCharacterRouter, video_path: Path,
    writer: OutputWriter, project: Project, thresholds: Thresholds, video_stem: str,
    workers: int, progress: PipelineProgress,
) -> tuple[int, int, int]:
    """Identify / select / crop / save every tracklet on a thread pool.

    Workers do the heavy part (decode, CCIP on GPU, crop, PNG encode, file
    write). Metadata-log appends and progress happen on the calling thread in
    tracklet order, so the log is identical to the sequential implementation.
    """
    readers = VideoReaders(video_path, workers=workers)
    qcfg = thresholds.quality
    ff_mode = thresholds.output.full_frames
    if ff_mode not in ("off", "kept", "selected"):
        raise ValueError(f"output.full_frames must be off|kept|selected, got {ff_mode!r}")

    def work(tracklet: Tracklet):
        progress.raise_if_cancelled()
        try:
            return _work(tracklet), None
        except (PipelineCancelled, MemoryError):
            raise
        except Exception as exc:  # noqa: BLE001 - isolated + reported, see _report_failure
            return ([], [], 0, None), (tracklet, exc)

    def _work(tracklet: Tracklet):
        vid = CachedVideo(readers.get())
        if tracklet.items:
            wanted = {tracklet.items[i].frame_idx for i in sample_positions(
                tracklet, thresholds.identify.sample_frames_per_tracklet)}
            wanted.add(tracklet.items[len(tracklet.items) // 2].frame_idx)
            vid.prefetch(sorted(wanted))
        routed = router.route_tracklet(tracklet, vid)
        feature_entry = _feature_entry(tracklet, getattr(routed, "features", None))
        if routed.character_slug is None:
            mid = tracklet.items[len(tracklet.items) // 2]
            bbox = (mid.detection.x1, mid.detection.y1, mid.detection.x2, mid.detection.y2)
            frame = vid.get(mid.frame_idx)
            verdict = assess_crop(frame, bbox, qcfg) if qcfg.enabled else None
            low_quality = verdict is not None and not verdict.passed
            cropped = crop_frame(frame, bbox, thresholds.crop, compute_mask=False)
            rec = FrameRecord(
                filename=OutputWriter.filename_for(
                    video_stem=video_stem, scene_idx=tracklet.scene_idx,
                    tracklet_id=tracklet.tracklet_id, frame_idx=mid.frame_idx),
                kept=False, scene_idx=tracklet.scene_idx, tracklet_id=tracklet.tracklet_id,
                frame_idx=mid.frame_idx,
                timestamp_seconds=mid.frame_idx / vid.fps if vid.fps else 0.0,
                bbox=bbox,
                ccip_distance=(routed.score.median_distance
                               if math.isfinite(routed.score.median_distance) else 0.0),
                sharpness=0.0, visibility=0.0, aspect=0.0, score=0.0, video_stem=video_stem,
                status="low_quality" if low_quality else "unmatched",
                edge_sharpness=verdict.edge_sharpness if verdict else 0.0,
                quality=",".join(verdict.reasons) if verdict else "",
            )
            if low_quality:
                writer.save_low_quality_image(rec, cropped.image_rgb)
            else:
                writer.save_rejected_image(rec, cropped.image_rgb)
            if ff_mode == "selected":
                writer.save_full_frame(mid.frame_idx, frame)
            return [], [rec], 0, feature_entry
        ref_features = router.reference_features(routed.character_slug)
        picks = select_frames(tracklet, vid, ref_features, thresholds.frame_select)
        kept_recs, collisions = [], 0
        for pick in picks:
            name = OutputWriter.filename_for(
                video_stem=video_stem, scene_idx=pick.scene_idx,
                tracklet_id=pick.tracklet_id, frame_idx=pick.frame_idx)
            if (project.kept_dir / f"{name}.png").exists():
                collisions += 1  # belongs to a preserved (non-active) character
                continue
            frame = vid.get(pick.frame_idx)
            cropped = crop_frame(frame, pick.detection_bbox, thresholds.crop, compute_mask=False)
            # matched crops are measured, never gated (golden TP must not move)
            edge = (assess_crop(frame, pick.detection_bbox, qcfg).edge_sharpness
                    if qcfg.enabled else 0.0)
            rec = FrameRecord(
                filename=name, kept=True, scene_idx=pick.scene_idx,
                tracklet_id=pick.tracklet_id, frame_idx=pick.frame_idx,
                timestamp_seconds=pick.frame_idx / vid.fps if vid.fps else 0.0,
                bbox=pick.detection_bbox, ccip_distance=pick.ccip_distance,
                sharpness=pick.sharpness, visibility=pick.visibility, aspect=pick.aspect,
                score=pick.score, video_stem=video_stem,
                character_slug=routed.character_slug,
                status="matched", edge_sharpness=edge,
            )
            writer.save_kept_image(rec, cropped.image_rgb)
            if ff_mode in ("kept", "selected"):
                writer.save_full_frame(pick.frame_idx, frame)
            kept_recs.append(rec)
        return kept_recs, [], collisions, feature_entry

    kept = rejected = skipped = failed = 0
    total = len(tracklets)
    feature_entries: list[TrackletFeatureEntry] = []
    identify_decoder = "unknown"
    try:
        with _make_progress() as p:
            task = p.add_task("identify+save", total=total)
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="identify") as pool:
                try:
                    # submission order -> deterministic metadata log; bounded window
                    for (k_recs, r_recs, coll, f_entry), err in iter_bounded(
                            pool, work, tracklets, window=max(2, workers * 2)):
                        if err is not None:
                            tr, exc = err
                            failed += 1
                            _report_failure(
                                project, "identify",
                                f"tracklet scene={tr.scene_idx} id={tr.tracklet_id}", exc)
                        for rec in (*k_recs, *r_recs):
                            writer.append_record(rec)
                        if f_entry is not None:
                            feature_entries.append(f_entry)
                        kept += len(k_recs)
                        rejected += len(r_recs)
                        skipped += coll
                        p.advance(task)
                        progress.stage_advance("identify")
                        progress.stage_message(
                            "identify",
                            f"{kept + rejected + failed} / {total} · kept {kept}"
                            f" · rejected {rejected}"
                            + (f" · FAILED {failed}" if failed else ""),
                        )
                except BaseException:
                    pool.shutdown(wait=True, cancel_futures=True)
                    raise
    finally:
        identify_decoder = decoder_label(getattr(readers, "decoders", lambda: set())())
        readers.close()
    _persist_features(
        project, video_stem, feature_entries, decoder=identify_decoder,
        sample_frames=thresholds.identify.sample_frames_per_tracklet)
    if failed:
        if failed == total:
            raise RuntimeError(
                f"all {total} tracklets failed during identify; first cause is in "
                f"{project.root / 'output' / 'errors.log'}"
            )
        console.print(
            f"[bold red]{failed} of {total} tracklets FAILED[/bold red] "
            f"(details: {project.root / 'output' / 'errors.log'})"
        )
        progress.stage_message("identify", f"{failed} tracklet(s) failed — see output/errors.log")
    return kept, rejected, skipped


def _feature_entry(tracklet: Tracklet, tf) -> TrackletFeatureEntry | None:
    if tf is None or tf.features is None or not len(tf.features):
        return None
    sample_frames = tuple(f for f, ok in zip(tf.sampled_frame_idxs, tf.valid, strict=True) if ok)
    return TrackletFeatureEntry(
        scene_idx=tracklet.scene_idx, tracklet_id=tracklet.tracklet_id,
        frames=tuple(it.frame_idx for it in tracklet.items),
        sample_frames=sample_frames, vectors=np.asarray(tf.features, dtype=np.float32),
    )


def _ccip_model_name() -> str:
    try:
        from imgutils.metrics.ccip import _DEFAULT_MODEL_NAMES
        return str(_DEFAULT_MODEL_NAMES)
    except Exception:  # noqa: BLE001
        return "unknown"


def _persist_features(
    project: Project, video_stem: str, entries: list[TrackletFeatureEntry], *,
    decoder: str, sample_frames: int,
) -> None:
    try:
        write_episode_features(
            project, video_stem, entries, decoder=decoder,
            ccip_model=_ccip_model_name(), sample_frames_per_tracklet=sample_frames)
    except (PipelineCancelled, MemoryError):
        raise
    except Exception as exc:  # noqa: BLE001
        logger.warning("CCIP features for %s were not saved: %s: %s",
                       video_stem, type(exc).__name__, exc)
        console.print(f"[yellow]CCIP features for {video_stem} were not saved: {exc}[/yellow]")


def _tag_parallel(
    *, pending: list[Path], tagger: Tagger, project: Project, llm_active: bool,
    flush_every: int, workers: int, progress: PipelineProgress,
) -> int:
    """WD14 (and optional LLM caption) over a thread pool.

    Each task takes a chunk of frames: PNG decode, ONE batched WD14 forward pass
    for the chunk, then sidecar writes. With LLM captions active the chunk size is
    1, so the network-bound LLM calls of different frames still overlap as in v4.
    """
    from neme_anima.storage.project import CROP_SUFFIX
    from neme_anima.tag import tag_batch_size

    batch = 1 if llm_active else tag_batch_size()
    chunks = [pending[i:i + batch] for i in range(0, len(pending), batch)]

    def work(chunk: list[Path]) -> list[BaseException | None]:
        progress.raise_if_cancelled()
        results: dict[Path, BaseException | None] = {}
        loaded: list[tuple[Path, Path, np.ndarray]] = []
        for png in chunk:
            try:
                crop_png = png.with_name(f"{png.stem}{CROP_SUFFIX}.png")
                image_src = crop_png if crop_png.is_file() else png
                with Image.open(image_src) as im:
                    loaded.append((png, image_src, np.array(im.convert("RGB"))))
            except (PipelineCancelled, MemoryError):
                raise
            except Exception as exc:  # noqa: BLE001 - isolated + reported
                _report_failure(project, "tag", png.name, exc)
                results[png] = exc
        tag_results = None
        if len(loaded) > 1 and hasattr(tagger, "tag_batch"):
            try:
                tag_results = tagger.tag_batch([arr for _, _, arr in loaded])
            except (PipelineCancelled, MemoryError):
                raise
            except Exception as exc:  # noqa: BLE001 - fall back to one image per call
                logger.warning("tag_batch failed (%s: %s); tagging one by one",
                               type(exc).__name__, exc)
        for i, (png, image_src, arr) in enumerate(loaded):
            try:
                progress.raise_if_cancelled()
                tag_res = tag_results[i] if tag_results is not None else tagger.tag(arr)
                description = (
                    _safe_describe(image_src, project, tag_res.text) if llm_active else "")
                png.with_suffix(".txt").write_text(
                    join_sidecar(tag_res.text, description), encoding="utf-8", newline="\n")
                results[png] = None
            except (PipelineCancelled, MemoryError):
                raise
            except Exception as exc:  # noqa: BLE001 - isolated + reported
                _report_failure(project, "tag", png.name, exc)
                results[png] = exc
        return [results[p] for p in chunk]

    tagged = failed = 0
    with _make_progress() as p:
        task = p.add_task("tag", total=len(pending))
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="tag") as pool:
            try:
                for chunk_errs in iter_bounded(
                        pool, work, chunks, window=max(2, workers * 2), ordered=False):
                    for err in chunk_errs:
                        before = tagged
                        if err is not None:
                            failed += 1
                        else:
                            tagged += 1
                        p.advance(task)
                        progress.stage_advance("tag")
                        if flush_every and tagged > before and tagged % flush_every == 0:
                            _flush_cuda_cache()
                    progress.stage_message(
                        "tag", f"{tagged} / {len(pending)} frames"
                        + (f" · FAILED {failed}" if failed else ""))
            except BaseException:
                pool.shutdown(wait=True, cancel_futures=True)
                raise
    if failed:
        if tagged == 0:
            raise RuntimeError(
                f"tagging failed for all {failed} frames; see "
                f"{project.root / 'output' / 'errors.log'}"
            )
        console.print(f"[bold red]{failed} frame(s) could not be tagged[/bold red] "
                      f"(see {project.root / 'output' / 'errors.log'})")
    return tagged


def _run_tag_stage(
    *, project: Project, video_stem: str, thresholds: Thresholds,
    progress: PipelineProgress, pause: bool,
    preserve_owned_by: set[str] | None = None,
) -> None:
    """Tag every kept frame currently on disk for ``video_stem``.

    Splitting tagging out of the identify loop lets the UI pause here so the
    user can delete unwanted frames before they get tagged. Files the user
    deleted between identify and resume simply aren't picked up by this scan.

    ``preserve_owned_by`` mirrors the scoped-wipe contract: frames whose
    owning character (per metadata last-write-wins) is in the set are
    SKIPPED — they belong to characters that aren't active in this run,
    and overwriting their auto-tags or hand-curated sidecars would
    silently destroy the work the user explicitly chose to keep by
    opting their character out.
    """
    if pause:
        progress.wait_for_resume(
            message="Review kept frames, then resume to tag remaining",
        )

    from neme_anima.storage.project import CROP_SUFFIX

    prefix = f"{video_stem}__"
    if not project.kept_dir.exists():
        progress.stage_start("tag", "Tagging", total=0, message="no kept frames")
        progress.stage_done("tag", message="0 frames")
        return

    # Sweep any stray ``<frame>_crop.txt`` sidecars left by an older
    # build of this stage (which mis-tagged crop derivatives as standalone
    # samples). They're inert at training time but confusing on disk —
    # nuking them on every fresh tag run keeps the layout invariant
    # (one .txt per *original*, never per derivative).
    swept_crop_sidecars = 0
    for stale in project.kept_dir.iterdir():
        if not stale.is_file():
            continue
        if not stale.name.startswith(prefix):
            continue
        if stale.suffix == ".txt" and stale.stem.endswith(CROP_SUFFIX):
            try:
                safe_unlink(stale)
                swept_crop_sidecars += 1
            except OSError:
                pass

    # Iterate originals only. Crop derivatives are an internal "use this
    # image instead, but the original's sidecar is the source of truth"
    # substitution — tagging them as separate samples doubled the sidecar
    # count and produced phantom training pairs the staging step had to
    # silently filter out.
    pending = [
        p for p in project.kept_dir.iterdir()
        if p.is_file()
        and p.suffix == ".png"
        and p.name.startswith(prefix)
        and not p.stem.endswith(CROP_SUFFIX)
    ]

    # Skip frames owned by characters that aren't active in this run —
    # their tag sidecars are user-curated work that the scoped wipe just
    # explicitly preserved. Re-tagging would silently overwrite that
    # work with auto-WD14 output. Files with no metadata fall through
    # the filter (we can't attribute them, and conservative-tag is
    # safer than conservative-skip — a brand-new frame should get tags).
    skipped_preserved = 0
    if preserve_owned_by:
        owners = _kept_frame_owners(project, video_stem)
        kept_pending: list[Path] = []
        for png in pending:
            owner = owners.get(png.stem)
            if owner is not None and owner in preserve_owned_by:
                skipped_preserved += 1
                continue
            kept_pending.append(png)
        pending = kept_pending
    pending.sort()
    progress.stage_start(
        "tag", "Tagging", total=len(pending),
        message=f"0 / {len(pending)} frames",
    )
    if not pending:
        msg = "0 frames"
        if swept_crop_sidecars:
            msg += f" · cleaned {swept_crop_sidecars} stray crop sidecar(s)"
        if skipped_preserved:
            msg += f" · skipped {skipped_preserved} preserved frame(s)"
        progress.stage_done("tag", message=msg)
        return

    tagger = Tagger(thresholds.tag)
    llm_active = bool(project.llm.enabled and project.llm.model)
    flush_every = thresholds.tag.vram_flush_every

    # Prior pipeline stages (detect/identify/dedup) leave PyTorch's CUDA
    # allocator holding a large pool of freed-but-unclaimed VRAM. ONNX
    # Runtime's CUDAExecutionProvider cannot claim that memory when it
    # grows its workspace arena for EVA02_Large, so a pre-emptive flush
    # here gives the WD14 session the headroom it needs.
    _flush_cuda_cache()

    tagged = _tag_parallel(
        pending=pending, tagger=tagger, project=project, llm_active=llm_active,
        flush_every=flush_every, workers=resolve_workers(thresholds.perf)["tag"],
        progress=progress,
    )
    done_msg = f"{tagged} frame{'s' if tagged != 1 else ''} tagged"
    if swept_crop_sidecars:
        done_msg += f" · cleaned {swept_crop_sidecars} stray crop sidecar(s)"
    if skipped_preserved:
        done_msg += f" · skipped {skipped_preserved} preserved frame(s)"
    progress.stage_done("tag", message=done_msg)


def _safe_describe(png: Path, project, danbooru_tags: str) -> str:
    """Run the LLM description without taking down the whole pipeline on a
    transient endpoint hiccup — log and skip instead. The user can re-trigger
    LLM tagging from the frames toolbar after fixing the endpoint.
    """
    from neme_anima.llm import DEFAULT_PROMPT, LLMUnavailable, describe_image

    try:
        return describe_image(
            endpoint=project.llm.endpoint,
            model=project.llm.model,
            image_path=png,
            prompt=project.llm.prompt or DEFAULT_PROMPT,
            danbooru_tags=danbooru_tags,
            api_key=project.llm.api_key or None,
            disable_thinking=project.llm.disable_thinking,
        )
    except LLMUnavailable as exc:
        console.print(f"[yellow]llm describe failed for {png.name}: {exc}[/yellow]")
        return ""
    except Exception as exc:  # noqa: BLE001
        console.print(f"[yellow]llm describe error for {png.name}: {exc}[/yellow]")
        return ""


def _save_one_rejected_sample(
    writer: OutputWriter, vid: Video, tracklet: Tracklet,
    distance: float, thresholds: Thresholds, video_stem: str,
) -> None:
    """Write a midpoint sample of a rejected tracklet to ``rejected/``.

    Rejected frames belong to no character — they're surfaced to the user
    purely so they can audit "why was this rejected?". We tag them with
    the default character slug so per-character listings still see them
    when filtering by the default character (which is where the only
    surviving filter, in mono-character projects, lives).
    """
    mid = tracklet.items[len(tracklet.items) // 2]
    bbox = (mid.detection.x1, mid.detection.y1, mid.detection.x2, mid.detection.y2)
    frame = vid.get(mid.frame_idx)
    cropped = crop_frame(frame, bbox, thresholds.crop, compute_mask=False)
    rec = FrameRecord(
        filename=OutputWriter.filename_for(
            video_stem=video_stem, scene_idx=tracklet.scene_idx,
            tracklet_id=tracklet.tracklet_id, frame_idx=mid.frame_idx,
        ),
        kept=False,
        scene_idx=tracklet.scene_idx, tracklet_id=tracklet.tracklet_id,
        frame_idx=mid.frame_idx,
        timestamp_seconds=mid.frame_idx / vid.fps if vid.fps else 0.0,
        bbox=bbox, ccip_distance=distance,
        sharpness=0.0, visibility=0.0, aspect=0.0, score=0.0,
        video_stem=video_stem,
    )
    writer.write_rejected(rec, cropped.image_rgb)


def _refs_by_character(project: Project, source_idx: int) -> dict[str, list[Path]]:
    """Build the ``{character_slug: [ref Path, ...]}`` map the router needs.

    Each character's per-source opt-outs are honoured. Characters with zero
    refs (after opt-outs) are still present in the returned map with an
    empty list — the router skips empty lists internally, but keeping them
    makes the diagnostic table in :class:`RoutedTrackletScore.per_character`
    easier to render in the UI.
    """
    out: dict[str, list[Path]] = {}
    for c in project.characters:
        eff = project.effective_refs_for(source_idx, character_slug=c.slug)
        out[c.slug] = [Path(p) for p in eff]
    return out


def _kept_frame_owners(project: Project, video_stem: str) -> dict[str, str]:
    """Return ``{filename_stem: character_slug}`` for kept frames of this video.

    Tracks the latest ``kept=True`` row per filename and IGNORES
    ``kept=False`` rows entirely. Two reasons:

    1. Rejected-sample diagnostics (:func:`_save_one_rejected_sample`)
       append ``kept=False`` rows under the SAME filename stem as a
       previously-kept frame whenever a tracklet's midpoint coincides
       with a kept frame's selected index — but the diagnostic file
       lives in ``rejected/``, not ``kept/``. Last-write-wins across
       both kinds silently invalidated ownership for the curated frame
       still on disk and let the tag stage retag it.
    2. Dedup demotions move the file to ``rejected/``; once a file is
       no longer in ``kept_dir``, the wipe and tag stages never see it
       anyway. So filtering kept=False out costs nothing here.

    A "move to a different character" still works: that path appends a
    new ``kept=True`` row with the new slug, and last-kept-wins picks
    the new owner up.
    """
    from neme_anima.storage.metadata import MetadataLog

    log = MetadataLog(project.metadata_path)
    latest_kept: dict[str, str] = {}
    for rec in log.iter_records(video_stem=video_stem):
        if rec.kept:
            latest_kept[rec.filename] = rec.character_slug
    return latest_kept


def _maybe_delete_rejected_for_stem(project: Project, video_stem: str) -> int:
    """If ``project.auto_delete_rejected`` is on, delete every file in
    ``project.rejected_dir`` whose name starts with ``<video_stem>__``.

    Returns the number of files deleted (0 when the flag is off, the dir
    is missing, or nothing matched). Errors on individual unlinks are
    silently swallowed — the toggle is a convenience, not a guarantee,
    and we'd rather leave a stray file than fail the run.
    """
    if not getattr(project, "auto_delete_rejected", False):
        return 0
    prefix = f"{video_stem}__"
    deleted = 0
    # low_quality/ is quarantine for rejected crops: the user's explicit
    # "auto delete rejected" switch covers it too.
    for folder in (project.rejected_dir, project.low_quality_dir):
        if not folder.exists():
            continue
        for f in folder.iterdir():
            if not f.is_file() or not f.name.startswith(prefix):
                continue
            try:
                safe_unlink(f)
                deleted += 1
            except OSError:
                pass
    return deleted


def _wipe_full_frames(project: Project, video_stem: str) -> None:
    """Drop this video's exported full frames. Only called when no kept crop is
    preserved: preserved crops still reference their full frame."""
    d = project.full_frames_dir / video_stem
    if d.is_dir():
        for f in d.iterdir():
            if f.is_file():
                safe_unlink(f)


def _index_episode(project: Project, video_stem: str) -> None:
    """Refresh the SQLite index for one episode. A failure here must never fail
    the extraction (the index is derived; ``project db-rebuild`` repairs it)."""
    try:
        counts = rebuild_episode(project, video_stem)
        console.print(f"index: {counts}")
    except MemoryError:
        raise
    except Exception as exc:  # noqa: BLE001 - derived index, see docstring
        logger.warning("SQLite index for %s not updated: %s", video_stem, exc)
        console.print(f"[yellow]index not updated ({exc}); "
                      "run `neme-anima project db-rebuild`[/yellow]")


def _wipe_outputs_for_stem(
    project: Project, video_stem: str,
    *, preserve_owned_by: set[str] | None = None,
) -> dict:
    """Delete kept/rejected files belonging to one video.

    By default (``preserve_owned_by=None``) wipes every file matching the
    ``<video_stem>__`` prefix — the historical behaviour the test suite
    pins. When ``preserve_owned_by`` is provided, KEPT files whose
    owning character (per metadata last-write-wins) is in the set are
    LEFT IN PLACE; the user's curation on those frames survives the run.

    Rejected files always wipe regardless of preservation. They're
    diagnostic samples written for review, not curated training data —
    keeping stale ones around just clutters the rejected drawer.

    Files with no metadata row (drag-dropped uploads, manually placed
    files) are also preserved when ``preserve_owned_by`` is set —
    we have no way to attribute them to a character, and silently
    deleting unattributed user data would be the worst possible default.

    Returns a small report ``{wiped: N, preserved: M, by_character: {…}}``
    so the caller can both report it (UI summary) and make the wipe
    preview accurate.
    """
    prefix = f"{video_stem}__"
    owners = _kept_frame_owners(project, video_stem) if preserve_owned_by is not None else {}
    wiped = 0
    preserved = 0
    preserved_by_char: dict[str, int] = {}
    wiped_by_char: dict[str, int] = {}

    # Wipe rejected unconditionally — diagnostic samples, not curation.
    for d in (project.rejected_dir, project.low_quality_dir):
        if d.exists():
            for f in d.iterdir():
                if f.name.startswith(prefix):
                    safe_unlink(f)

    if not project.kept_dir.exists():
        _wipe_full_frames(project, video_stem)
        return {
            "wiped": wiped, "preserved": preserved,
            "preserved_by_character": preserved_by_char,
            "wiped_by_character": wiped_by_char,
        }

    for f in project.kept_dir.iterdir():
        if not f.name.startswith(prefix):
            continue
        if preserve_owned_by is None:
            safe_unlink(f)
            wiped += 1
            continue
        # Preservation mode. Owner lookup is by stem — same key the
        # metadata log uses. Crop derivatives ride with their parent's
        # ownership: the `_crop` suffix is stripped before the lookup so
        # both the original PNG and its `_crop.png` derivative share the
        # same fate (preserve both or wipe both).
        from neme_anima.storage.project import CROP_SUFFIX
        stem = f.stem
        # Strip the .crop.json kind too — the spec sidecar's stem ends in
        # ".crop" before the json suffix.
        if stem.endswith(".crop"):
            stem = stem[: -len(".crop")]
        if stem.endswith(CROP_SUFFIX):
            stem = stem[: -len(CROP_SUFFIX)]
        owner = owners.get(stem)
        if owner is None:
            # No metadata → conservative preserve.
            preserved += 1
            preserved_by_char["__untracked__"] = (
                preserved_by_char.get("__untracked__", 0) + 1
            )
            continue
        if owner in preserve_owned_by:
            preserved += 1
            preserved_by_char[owner] = preserved_by_char.get(owner, 0) + 1
            continue
        safe_unlink(f)
        wiped += 1
        wiped_by_char[owner] = wiped_by_char.get(owner, 0) + 1

    if not preserved:
        _wipe_full_frames(project, video_stem)
    return {
        "wiped": wiped, "preserved": preserved,
        "preserved_by_character": preserved_by_char,
        "wiped_by_character": wiped_by_char,
    }


def _preserve_set_from_refs_by_slug(
    project: Project, refs_by_slug: dict[str, list[Path]],
) -> set[str]:
    """The "non-active" characters for this run — those whose effective
    ref list is empty — plus any project characters not in the map at all.

    These are the slugs whose previously-extracted frames the scoped wipe
    leaves alone. A character is "active" if it has at least one effective
    ref for the source; everything else is preserved.
    """
    inactive: set[str] = set()
    for c in project.characters:
        refs = refs_by_slug.get(c.slug, [])
        if not refs:
            inactive.add(c.slug)
    return inactive


def run_rerun(
    *, project: Project, video_stem: str,
    progress: PipelineProgress | None = None,
    release_models: bool = True,
) -> None:
    with profile_run(
        project=project, kind="rerun", progress=progress or NULL_PROGRESS,
        release_models=release_models, video_stem=video_stem,
    ) as progress:
        try:
            _run_rerun_inner(
                project=project, video_stem=video_stem, progress=progress,
                release_models=release_models,
            )
        except PipelineCancelled:
            raise
        except MemoryError as exc:
            detail = f"out of memory ({memory_report()})"
            progress.stage_fail("setup", detail)
            raise MemoryPressureError(detail) from exc
        except Exception as exc:
            progress.stage_fail("setup", f"{type(exc).__name__}: {exc}")
            raise


def _run_rerun_inner(
    *, project: Project, video_stem: str, progress: PipelineProgress,
    release_models: bool,
) -> None:
    try:
        from neme_anima._winenv import ensure_onnxruntime
        ensure_onnxruntime()  # fail early with a real diagnosis, not an imgutils pip-install spiral
        progress.stage_start("setup", "Setup", message="Loading cached tracklets")
        thresholds = _resolve_thresholds(project)
        workers = resolve_workers(thresholds.perf)
        # Find the source matching this video_stem.
        source_idx = next(
            (i for i, s in enumerate(project.sources) if Path(s.path).stem == video_stem),
            None,
        )
        if source_idx is None:
            raise ValueError(f"no source matches video_stem={video_stem!r}")
        refs_by_slug = _refs_by_character(project, source_idx)
        if not any(refs_by_slug.values()):
            _announce_no_references(project)

        writer = OutputWriter(project=project, video_stem=video_stem)
        tracklets = writer.read_tracklets()
        console.print(f"cached tracklets: {len(tracklets)}")
        note(progress, workers=workers, tracklets=len(tracklets))

        video_path = Path(project.sources[source_idx].path)
        with phase(progress, "ref_init"):
            router = MultiCharacterRouter(refs_by_slug=refs_by_slug, cfg=thresholds.identify)

        # Same scoped-wipe semantics as Extract: preserve frames belonging
        # to non-active characters. Re-process is the iteration loop, so the
        # preservation matters even more — a user typing in a new ref for
        # one character shouldn't risk obliterating a sibling character's
        # curated work.
        preserve_slugs = _preserve_set_from_refs_by_slug(project, refs_by_slug)
        mark_run_started(project, video_stem)
        wipe_report = _wipe_outputs_for_stem(
            project, video_stem, preserve_owned_by=preserve_slugs,
        )
        if wipe_report["preserved"]:
            console.print(
                f"preserved: {wipe_report['preserved']} frame"
                f"{'s' if wipe_report['preserved'] != 1 else ''} from "
                f"non-active character"
                f"{'s' if len(preserve_slugs) != 1 else ''} "
                f"({', '.join(sorted(preserve_slugs)) or 'none'})"
            )
        progress.stage_done(
            "setup",
            message=f"{len(tracklets)} cached tracklet{'s' if len(tracklets)!=1 else ''}",
        )

        progress.stage_start(
            "identify", "Identify · select · save",
            total=len(tracklets),
            message=f"0 / {len(tracklets)} tracklets",
        )
        kept, rejected, skipped_collisions = _identify_parallel(
            tracklets=tracklets, router=router, video_path=video_path,
            writer=writer, project=project, thresholds=thresholds,
            video_stem=video_stem, workers=workers["identify"], progress=progress,
        )

        summary_msg = f"kept {kept} · rejected {rejected}"
        if skipped_collisions:
            summary_msg += f" · {skipped_collisions} preserved-owner collision(s) skipped"
        progress.stage_done("identify", message=summary_msg)

        dedup_report = dedup_kept_for_video(
            project=project, video_stem=video_stem,
            cfg=thresholds.dedup, progress=progress,
        )

        _run_tag_stage(
            project=project, video_stem=video_stem, thresholds=thresholds,
            progress=progress, pause=project.pause_before_tag,
            preserve_owned_by=preserve_slugs,
        )

        _maybe_delete_rejected_for_stem(project, video_stem)
        _index_episode(project, video_stem)
        mark_run_complete(project, video_stem)

        progress.finish({
            "kept": kept - dedup_report.removed,
            "rejected": rejected + dedup_report.removed,
            "deduped": dedup_report.removed,
        })
        console.rule("[bold green]rerun done[/bold green]")
    finally:
        if release_models:
            _release_pipeline_models()

"""Video I/O and scene detection.

Frame reads go through one of two decoders (opencv by default, decord optional; see
:func:`decoder_policy`) and shot boundaries come from scenedetect.
"""

from __future__ import annotations

import logging
import os
import threading
import traceback
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scenedetect import ContentDetector, FrameTimecode, SceneManager, open_video

logger = logging.getLogger(__name__)


class VideoDecodeError(RuntimeError):
    """A frame could not be decoded; the message names file, frame and backend."""


class SceneScanCancelled(Exception):
    """A background scene scan was asked to stop (never a failure; never falls back)."""


class _DecordBackend:
    name = "decord"

    def __init__(self, path: Path, decode_threads: int):
        from decord import VideoReader, cpu  # lazy: a broken DLL must not break import

        self._vr = VideoReader(str(path), ctx=cpu(0), num_threads=decode_threads)
        self.fps = float(self._vr.get_avg_fps())
        self.num_frames = len(self._vr)

    def get(self, idx: int) -> np.ndarray:
        return self._vr[idx].asnumpy()

    def get_batch(self, indices: list[int]) -> np.ndarray:
        return self._vr.get_batch(indices).asnumpy()

    def close(self) -> None:
        self._vr = None


_frame_counts: dict[tuple[str, int, int], int] = {}
_frame_counts_lock = threading.Lock()


def _last_decodable_count(cv2, path: Path, reported: int) -> int:
    """Number of frames that really decode, never more than ``reported``.

    Costs one seek when ``reported`` is right. Returns ``reported`` unchanged when
    no frame decodes at all, so the normal read path reports that failure.
    """
    cap = cv2.VideoCapture(str(path))

    def decodes(idx: int) -> bool:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        return bool(ok) and frame is not None

    try:
        bad = reported - 1
        if decodes(bad):
            return reported
        step = 1
        while True:
            good = max(0, reported - 1 - step)
            if decodes(good):
                break
            if good == 0:
                return reported
            bad, step = good, step * 2
        while bad - good > 1:
            mid = (good + bad) // 2
            if decodes(mid):
                good = mid
            else:
                bad = mid
        return good + 1
    finally:
        cap.release()


def _verified_frame_count(cv2, path: Path, reported: int, fps: float) -> int:
    """:func:`_last_decodable_count`, probed once per file version, logged when it differs."""
    try:
        st = os.stat(path)
        key = (str(path), st.st_size, st.st_mtime_ns)
    except OSError:
        key = None
    with _frame_counts_lock:
        if key in _frame_counts:
            return _frame_counts[key]
        actual = _last_decodable_count(cv2, path, reported)
        if actual < reported:
            seconds = (reported - actual) / fps if fps > 0 else 0.0
            logger.warning(
                "%s: container reports %d frames but only %d decode (%d frames, %.1f s short); "
                "using %d. Usually audio or subtitles run longer than the video; if the "
                "episode looks cut off, the file is truncated or damaged.",
                path.name, reported, actual, reported - actual, seconds, actual,
            )
        if key is not None:
            _frame_counts[key] = actual
        return actual


class _OpenCVBackend:
    """Slower, but ships with opencv-python and is thoroughly maintained.

    Sequential reads are cheap; a random seek decodes from the previous
    keyframe, so ``get_batch`` sorts indices and only seeks across gaps.
    """

    name = "opencv"

    def __init__(self, path: Path, decode_threads: int):
        import cv2

        self._cv2 = cv2
        self._cap = cv2.VideoCapture(str(path))
        if not self._cap.isOpened():
            raise VideoDecodeError(f"OpenCV cannot open {path}")
        self.fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.num_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self._pos = 0
        self._path = path
        if self.num_frames <= 0:
            raise VideoDecodeError(f"OpenCV reports no frames for {path}")
        self.num_frames = _verified_frame_count(cv2, Path(path), self.num_frames, self.fps)

    def _read_at(self, idx: int) -> np.ndarray:
        cv2 = self._cv2
        if idx != self._pos:
            if 0 < idx - self._pos <= 30:  # cheaper to just decode forward
                for _ in range(idx - self._pos):
                    self._cap.grab()
            else:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            self._pos = idx
        ok, bgr = self._cap.read()
        if not ok or bgr is None:
            self._pos = -1  # force a real seek next time
            raise VideoDecodeError(f"OpenCV failed to decode frame {idx} of {self._path}")
        self._pos = idx + 1
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def get(self, idx: int) -> np.ndarray:
        return self._read_at(idx)

    def get_batch(self, indices: list[int]) -> np.ndarray:
        order = sorted(set(indices))
        frames = {i: self._read_at(i) for i in order}
        return np.stack([frames[i] for i in indices])

    def close(self) -> None:
        cap, self._cap = self._cap, None
        if cap is not None:
            cap.release()


DECODER_CHOICES = ("opencv", "decord")
DEFAULT_DECODER = "opencv"
_OFF_VALUES = {"0", "false", "no", "off"}
_warned_values: set[str] = set()


@dataclass(frozen=True)
class DecoderPolicy:
    """Which decoder to use first and which one takes over when it fails.

    ``primary`` comes from the explicit ``backend`` argument, else ``NEME_DECODER``
    (``opencv`` | ``decord`` | ``auto``; unset, empty and ``auto`` mean the default,
    opencv). ``fallback`` is the other decoder, or ``None`` when
    ``NEME_DECODER_FALLBACK=0`` asks for strict behaviour. ``invalid`` holds an
    unrecognised value so callers (``doctor``) can report it instead of guessing.
    """

    primary: str
    fallback: str | None
    invalid: str | None = None


def _other_decoder(name: str) -> str:
    return "decord" if name == "opencv" else "opencv"


def decoder_policy(backend: str | None = None) -> DecoderPolicy:
    raw = (backend if backend is not None else os.environ.get("NEME_DECODER", ""))
    raw = raw.strip().lower()
    invalid: str | None = None
    if raw in ("", "auto"):
        primary = DEFAULT_DECODER
    elif raw in DECODER_CHOICES:
        primary = raw
    else:
        invalid, primary = raw, DEFAULT_DECODER
        if raw not in _warned_values:
            _warned_values.add(raw)
            logger.warning(
                "unknown decoder %r (NEME_DECODER); valid values are %s or auto. "
                "Using the default decoder %s.",
                raw, ", ".join(DECODER_CHOICES), DEFAULT_DECODER,
            )
    fallback_off = os.environ.get("NEME_DECODER_FALLBACK", "1").strip().lower() in _OFF_VALUES
    return DecoderPolicy(
        primary=primary,
        fallback=None if fallback_off else _other_decoder(primary),
        invalid=invalid,
    )


def _build_backend(name: str, path: Path, decode_threads: int):
    if name == "opencv":
        return _OpenCVBackend(path, decode_threads)
    return _DecordBackend(path, decode_threads)


def _describe(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def _make_backend(path: Path, decode_threads: int, backend: str | None = None):
    """Open ``path`` with the policy's primary decoder, else its fallback.

    An explicit ``backend`` (the memory governor uses it to leave a decoder that
    keeps growing) wins over ``NEME_DECODER``. When the primary cannot open the
    file the fallback is tried and the switch is logged as a WARNING with the full
    traceback of the first failure. Both failing raises one ``VideoDecodeError``
    naming both causes. ``MemoryError`` is never turned into a fallback.
    """
    policy = decoder_policy(backend)
    try:
        return _build_backend(policy.primary, path, decode_threads)
    except MemoryError:
        raise
    except Exception as first:  # noqa: BLE001
        if policy.fallback is None:
            raise VideoDecodeError(
                f"{policy.primary} failed to open {path} ({_describe(first)}); "
                "fallback is disabled (NEME_DECODER_FALLBACK=0)"
            ) from first
        logger.warning(
            "%s could not open %s (%s); falling back to %s. Pick one explicitly with "
            "NEME_DECODER=%s|%s; NEME_DECODER_FALLBACK=0 disables this fallback.",
            policy.primary, path, _describe(first), policy.fallback,
            *DECODER_CHOICES, exc_info=first,
        )
        try:
            return _build_backend(policy.fallback, path, decode_threads)
        except MemoryError:
            raise
        except Exception as second:  # noqa: BLE001
            logger.error("%s fallback could not open %s either", policy.fallback, path,
                         exc_info=second)
            raise VideoDecodeError(
                f"no decoder could open {path}: {policy.primary}: {_describe(first)}; "
                f"{policy.fallback}: {_describe(second)}"
            ) from second


def timecode_frames(tc) -> int:
    """Frame number of a PySceneDetect ``FrameTimecode`` on every 0.6.x release.

    ``get_frames()`` is deprecated (it warns on each call, thousands of times per
    run); ``frame_num`` replaced it but older 0.6.x releases only have the method.
    """
    n = getattr(tc, "frame_num", None)
    return int(n if n is not None else tc.get_frames())


@dataclass(frozen=True)
class Scene:
    """A continuous shot in the video, half-open frame range [start_frame, end_frame)."""
    index: int
    start_frame: int
    end_frame: int

    @property
    def num_frames(self) -> int:
        return self.end_frame - self.start_frame

    def duration_seconds(self, fps: float) -> float:
        return self.num_frames / fps


def requested_decoder() -> str:
    return decoder_policy().primary


def decoder_label(names) -> str:
    cleaned = sorted({str(n) for n in names if n})
    return "+".join(cleaned) if cleaned else "unknown"


def selftest_decoders(frames: int = 48, size: tuple[int, int] = (640, 360)) -> list[dict]:
    """Decode a small synthetic clip with every decoder (used by ``doctor``).

    Returns one dict per decoder: ``name``, ``ok``, ``ms_per_frame`` and ``detail``
    (the full traceback when it failed). A failing decoder never raises here, so
    ``doctor`` can show both results side by side.
    """
    import tempfile

    import cv2

    results: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="neme-decoder-selftest-") as tmp:
        clip = Path(tmp) / "selftest.mp4"
        w, h = size
        writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (w, h))
        if not writer.isOpened():
            return [{"name": "*", "ok": False, "ms_per_frame": None,
                     "detail": "cv2.VideoWriter could not create the synthetic test clip"}]
        try:
            rng = np.random.default_rng(0)
            for i in range(frames):
                img = np.full((h, w, 3), (i * 5) % 255, dtype=np.uint8)
                img[:, : w // 2] = rng.integers(0, 255, (h, w // 2, 3), dtype=np.uint8)
                writer.write(img)
        finally:
            writer.release()
        import time

        wanted = list(range(0, frames, 4))
        for name in DECODER_CHOICES:
            t0 = time.perf_counter()
            try:
                be = _build_backend(name, clip, 2)
                try:
                    out = be.get_batch(wanted)
                finally:
                    be.close()
                if out.shape[0] != len(wanted) or out.shape[-1] != 3:
                    raise VideoDecodeError(f"unexpected batch shape {out.shape}")
                results.append({
                    "name": name, "ok": True, "detail": "",
                    "ms_per_frame": round((time.perf_counter() - t0) * 1000 / len(wanted), 2),
                })
            except MemoryError:
                raise
            except Exception:  # noqa: BLE001
                results.append({"name": name, "ok": False, "ms_per_frame": None,
                                "detail": traceback.format_exc()})
    return results


class Video:
    """Lazy random-access video reader returning RGB uint8 ndarrays.

    A reader is NOT thread-safe; each worker thread owns its own (see
    ``perf.VideoReaders``). A lock still guards each instance so an accidental
    share degrades to serial decoding instead of a native crash.

    The decoder is opened lazily and can be dropped with :meth:`recycle` from
    ANY thread (it waits for an in-flight read, then the next read reopens it).
    Memory a native decoder has accumulated goes back to the OS when its reader
    is closed, so recycling bounds it (see CHANGELOG, Fase 1.2).
    """

    def __init__(self, path: Path, decode_threads: int = 0, backend: str | None = None):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._decode_threads = decode_threads
        self._backend_choice = backend
        self._closed = False
        self._fallback_done = False
        self.opens = 0
        self.fallbacks: list[dict] = []
        self._be = self._open_backend()
        self.fps = float(self._be.fps)
        self.num_frames = int(self._be.num_frames)

    def _open_backend(self):
        be = _make_backend(self.path, self._decode_threads, self._backend_choice)
        self.opens += 1
        return be

    def _backend(self):
        """Current backend, reopening after a recycle. Caller holds ``self._lock``."""
        if self._closed:
            raise VideoDecodeError(f"{self.path.name} was closed")
        if self._be is None:
            self._be = self._open_backend()
        return self._be

    @property
    def backend(self) -> str:
        be = self._be
        return be.name if be is not None else (self._backend_choice or decoder_policy().primary)

    @property
    def duration_seconds(self) -> float:
        return self.num_frames / self.fps if self.fps > 0 else 0.0

    def __len__(self) -> int:
        return self.num_frames

    def close(self) -> None:
        with self._lock:
            self._closed = True
            be, self._be = self._be, None
        if be is not None:
            be.close()

    def recycle(self, backend: str | None = None) -> None:
        """Drop the native decoder now; the next read reopens it (optionally another one)."""
        with self._lock:
            if self._closed:
                return
            if backend is not None:
                self._backend_choice = backend
            be, self._be = self._be, None
        if be is not None:
            be.close()

    def _check(self, idx: int) -> None:
        if idx < 0 or idx >= self.num_frames:
            raise VideoDecodeError(
                f"frame {idx} is outside 0..{self.num_frames - 1} of {self.path.name}"
            )

    def _guarded(self, desc: str, call):
        """Run ``call(backend)``; on failure switch this reader to the other decoder once.

        The first failure is logged as a WARNING with its full traceback, the reader
        reopens with the fallback decoder (sticky: no ping-pong, ``recycle`` keeps it)
        and the same read is retried. A second failure raises one ``VideoDecodeError``
        naming both causes. ``MemoryError`` always propagates untouched. With
        ``NEME_DECODER_FALLBACK=0`` (or after the one switch) the failure is raised as is.
        """
        with self._lock:
            be = self._backend()
            try:
                return call(be)
            except MemoryError:
                raise
            except Exception as first:  # noqa: BLE001
                failed, err = be.name, first
            alt = None if self._fallback_done else decoder_policy(failed).fallback
            if alt is None or alt == failed:
                if isinstance(err, VideoDecodeError):
                    raise err
                raise VideoDecodeError(
                    f"{failed} failed on {desc} of {self.path.name}: {_describe(err)}"
                ) from err
            logger.warning(
                "%s failed on %s of %s (%s); switching this reader to %s and retrying. "
                "NEME_DECODER_FALLBACK=0 disables the switch.",
                failed, desc, self.path.name, _describe(err), alt, exc_info=err,
            )
            self._fallback_done = True
            self._backend_choice = alt
            self.fallbacks.append({"from": failed, "to": alt, "what": desc,
                                   "error": _describe(err)})
            old, self._be = self._be, None
            if old is not None:
                try:
                    old.close()
                except Exception:  # noqa: BLE001
                    logger.debug("closing the %s reader failed", failed, exc_info=True)
            try:
                be2 = self._open_backend()
            except MemoryError:
                raise
            except Exception as open_exc:  # noqa: BLE001
                raise VideoDecodeError(
                    f"{failed} failed on {desc} of {self.path.name} ({_describe(err)}) and "
                    f"the {alt} fallback could not open it: {_describe(open_exc)}"
                ) from open_exc
            self._be = be2
            try:
                return call(be2)
            except MemoryError:
                raise
            except Exception as second:  # noqa: BLE001
                logger.error("%s fallback failed on %s of %s as well", alt, desc,
                             self.path.name, exc_info=second)
                raise VideoDecodeError(
                    f"{desc} of {self.path.name} failed on both decoders: "
                    f"{failed}: {_describe(err)}; {alt}: {_describe(second)}"
                ) from second

    def get(self, idx: int) -> np.ndarray:
        """Return a single frame as HxWx3 uint8 RGB."""
        self._check(idx)
        return self._guarded(f"frame {idx}", lambda be: be.get(idx))

    def get_batch(self, indices: list[int]) -> np.ndarray:
        """Return frames as NxHxWx3 uint8 RGB."""
        if not indices:
            return np.empty((0, 0, 0, 3), dtype=np.uint8)
        for i in indices:
            self._check(i)
        idxs = list(indices)
        return self._guarded(f"frames {idxs[0]}..{idxs[-1]}", lambda be: be.get_batch(idxs))

    def iter_frames(
        self,
        start: int = 0,
        end: int | None = None,
        stride: int = 1,
        batch_size: int = 32,
    ) -> Iterator[tuple[int, np.ndarray]]:
        """Yield (frame_idx, frame_rgb) for frame_idx in range(start, end, stride),
        reading in batches of ``batch_size`` for throughput.
        """
        if end is None:
            end = self.num_frames
        end = min(end, self.num_frames)
        if stride < 1:
            raise ValueError("stride must be >= 1")
        idxs = list(range(start, end, stride))
        for batch_start in range(0, len(idxs), batch_size):
            batch_idxs = idxs[batch_start: batch_start + batch_size]
            frames = self.get_batch(batch_idxs)
            for fi, frame in zip(batch_idxs, frames):
                yield fi, frame


def detect_scenes(
    video_path: Path,
    *,
    content_threshold: float = 27.0,
    min_scene_len_frames: int = 8,
    time_ranges: list[tuple[int, int]] | None = None,
    workers: int = 1,
    on_progress=None,
    cancel_check=None,
) -> list[Scene]:
    """Detect shot boundaries with PySceneDetect's ContentDetector.

    Returns scenes as half-open frame ranges. Always returns at least one
    scene spanning the requested area, even if no cuts are detected.

    ``time_ranges`` (half-open ``[start_frame, end_frame)`` per entry, in
    absolute video frames) restricts detection to those windows: each
    range is scanned independently via seek + duration. Indices are
    assigned sequentially in start-frame order. ``None`` runs the full
    video — byte-identical to the legacy path.

    Quality: ContentDetector is a purely local HSV-delta-between-
    consecutive-frames algorithm, so per-window scans match a whole-video
    scan clipped to the same windows, modulo cuts within
    ``min_scene_len_frames`` of a window start (the per-window cold start
    suppresses an immediate cut that the whole-video pass would emit).
    The user-chosen window boundary is already a scene boundary in the
    output regardless, so the tradeoff is invisible downstream.
    """
    if workers > 1:
        try:
            return _detect_scenes_parallel(
                video_path,
                content_threshold=content_threshold,
                min_scene_len_frames=min_scene_len_frames,
                time_ranges=time_ranges,
                workers=workers,
                on_progress=on_progress,
                cancel_check=cancel_check,
            )
        except SceneScanCancelled:
            raise
        except MemoryError:
            raise
        except Exception as exc:  # noqa: BLE001 - never lose the run over a pool failure
            # Fall back to the (slower) single-process scan, but SAY so.
            logger.warning(
                "parallel scene detection failed (%s: %s); falling back to a "
                "single-process scan, which is slower.", type(exc).__name__, exc,
                exc_info=exc,
            )
            if on_progress:
                try:
                    on_progress(0, 1)
                except Exception:  # noqa: BLE001
                    pass
    if time_ranges is None:
        return _detect_scenes_full(
            video_path,
            content_threshold=content_threshold,
            min_scene_len_frames=min_scene_len_frames,
        )
    out: list[Scene] = []
    next_idx = 0
    for rs, re_ in sorted(time_ranges):
        if re_ <= rs:
            continue
        out.extend(
            _detect_scenes_window(
                video_path,
                start_frame=rs,
                end_frame=re_,
                content_threshold=content_threshold,
                min_scene_len_frames=min_scene_len_frames,
                start_index=next_idx,
            )
        )
        next_idx = len(out)
    return out


def _detect_scenes_full(
    video_path: Path,
    *,
    content_threshold: float,
    min_scene_len_frames: int,
) -> list[Scene]:
    pys_video = open_video(str(video_path))
    sm = SceneManager()
    sm.add_detector(
        ContentDetector(threshold=content_threshold, min_scene_len=min_scene_len_frames)
    )
    sm.detect_scenes(pys_video, show_progress=False)
    raw = sm.get_scene_list()
    scenes: list[Scene] = []
    if not raw:
        # No cuts found — entire video is one scene.
        v = Video(video_path)
        scenes.append(Scene(index=0, start_frame=0, end_frame=v.num_frames))
        return scenes
    for i, (start_tc, end_tc) in enumerate(raw):
        scenes.append(
            Scene(
                index=i,
                start_frame=timecode_frames(start_tc),
                end_frame=timecode_frames(end_tc),
            )
        )
    return scenes


def _detect_scenes_window(
    video_path: Path,
    *,
    start_frame: int,
    end_frame: int,
    content_threshold: float,
    min_scene_len_frames: int,
    start_index: int,
) -> list[Scene]:
    """Scan a single ``[start_frame, end_frame)`` window for cuts.

    A fresh ``VideoStream`` + ``SceneManager`` per window keeps state
    isolated (detector deltas across window gaps would be meaningless).
    Falls back to a single scene covering the window when seek fails or
    scenedetect finds no cuts — never returns an empty list for a non-
    empty input range so the caller can rely on coverage being total.
    """
    pys_video = open_video(str(video_path))
    fps = pys_video.frame_rate
    try:
        pys_video.seek(FrameTimecode(start_frame, fps))
    except Exception:
        # Out-of-range seek: synthesize the window as a single scene so
        # the caller's coverage stays total. Downstream stages will read
        # back nothing if the range is truly past the video end, but the
        # pipeline raises a clearer error on empty results elsewhere.
        return [Scene(index=start_index, start_frame=start_frame, end_frame=end_frame)]
    sm = SceneManager()
    sm.add_detector(
        ContentDetector(threshold=content_threshold, min_scene_len=min_scene_len_frames)
    )
    sm.detect_scenes(
        pys_video,
        duration=FrameTimecode(end_frame - start_frame, fps),
        show_progress=False,
    )
    raw = sm.get_scene_list()
    if not raw:
        return [Scene(index=start_index, start_frame=start_frame, end_frame=end_frame)]
    out: list[Scene] = []
    idx = start_index
    for s_tc, e_tc in raw:
        # Clamp to the requested window — scenedetect's duration ceiling
        # can land a frame past end_frame on rounding, and a seek that
        # landed early on a non-keyframe can put start before start_frame.
        s_f = max(timecode_frames(s_tc), start_frame)
        e_f = min(timecode_frames(e_tc), end_frame)
        if e_f > s_f:
            out.append(Scene(index=idx, start_frame=s_f, end_frame=e_f))
            idx += 1
    if not out:
        return [Scene(index=start_index, start_frame=start_frame, end_frame=end_frame)]
    return out


# --------------------------------------------------------------------------
# Parallel scene detection
# --------------------------------------------------------------------------

_MIN_CHUNK_FRAMES = 600


def _scan_chunk(args: tuple) -> list[int]:
    """Worker process: return absolute frame numbers of cuts found in
    ``[scan_start, end)`` (scan_start is ``start - overlap`` so the detector is
    warmed up and the first real frame's delta is computed)."""
    path, scan_start, end, threshold, min_len = args
    pys = open_video(path)
    fps = pys.frame_rate
    if scan_start > 0:
        pys.seek(FrameTimecode(scan_start, fps))
    sm = SceneManager()
    sm.add_detector(ContentDetector(threshold=threshold, min_scene_len=min_len))
    sm.detect_scenes(pys, duration=FrameTimecode(end - scan_start, fps), show_progress=False)
    raw = sm.get_scene_list()
    return [timecode_frames(s) for s, _ in raw[1:]]


def _detect_scenes_parallel(
    video_path: Path,
    *,
    content_threshold: float,
    min_scene_len_frames: int,
    time_ranges: list[tuple[int, int]] | None,
    workers: int,
    on_progress,
    cancel_check=None,
) -> list[Scene]:
    """Split the video into chunks, scan them in separate processes (OpenCV
    decoding is single-threaded per capture, so processes are what scale), then
    merge the cut lists. Equivalent to the sequential scan except for cuts
    closer than ``min_scene_len_frames`` to a chunk edge (handled by overlap)."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed

    probe = Video(video_path)
    try:
        total = probe.num_frames
    finally:
        probe.close()
    ranges = sorted(time_ranges) if time_ranges is not None else [(0, total)]
    ranges = [(max(0, a), min(b, total)) for a, b in ranges if min(b, total) > max(0, a)]
    if not ranges:
        raise ValueError("no frame range to scan")
    span = sum(b - a for a, b in ranges)
    chunk = max(_MIN_CHUNK_FRAMES, -(-span // (workers * 3)))
    overlap = max(min_scene_len_frames, 12)

    jobs: list[tuple[int, int, int]] = []  # (range_idx, start, end)
    for ri, (a, b) in enumerate(ranges):
        for s in range(a, b, chunk):
            jobs.append((ri, s, min(s + chunk, b)))

    cuts_by_job: dict[int, list[int]] = {}
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=ctx) as pool:
        try:
            futs = {}
            for ji, (ri, s, e) in enumerate(jobs):
                scan_start = max(ranges[ri][0], s - overlap)
                futs[pool.submit(
                    _scan_chunk,
                    (str(video_path), scan_start, e, content_threshold, min_scene_len_frames),
                )] = (ji, s, e)
            done = 0
            for fut in as_completed(futs):
                if cancel_check is not None and cancel_check():
                    raise SceneScanCancelled(f"scene scan of {video_path.name} cancelled")
                ji, s, e = futs[fut]
                cuts_by_job[ji] = [c for c in fut.result() if s < c < e]
                done += 1
                if on_progress:
                    on_progress(done, len(jobs))
        except BaseException:
            pool.shutdown(wait=True, cancel_futures=True)
            raise

    scenes: list[Scene] = []
    idx = 0
    for ri, (a, b) in enumerate(ranges):
        cuts = sorted({c for ji, (r, _, _) in enumerate(jobs) if r == ri for c in cuts_by_job[ji]})
        kept: list[int] = []
        last = a
        for c in cuts:  # global min_scene_len filter across chunk seams
            if c - last >= min_scene_len_frames and b - c >= 1:
                kept.append(c)
                last = c
        bounds = [a, *kept, b]
        for s, e in zip(bounds[:-1], bounds[1:]):
            scenes.append(Scene(index=idx, start_frame=s, end_frame=e))
            idx += 1
    return scenes


class CachedVideo:
    """Per-task frame cache over a ``Video``.

    One tracklet needs the same frames several times (CCIP samples, frame-select
    candidates, the final picks, once per character). Every uncached decord
    ``get_batch`` is a seek + decode from a keyframe, which is the dominant cost
    of the identify stage; this makes each frame decode at most once per task.
    Not thread-safe by design: create one per worker task.
    """

    def __init__(self, inner: Video):
        self._inner = inner
        self._cache: dict[int, np.ndarray] = {}
        self.fps = inner.fps
        self.num_frames = inner.num_frames

    def prefetch(self, indices: list[int]) -> None:
        self.get_batch(indices)

    def get_batch(self, indices: list[int]) -> np.ndarray:
        if not indices:
            return np.empty((0, 0, 0, 3), dtype=np.uint8)
        missing = sorted({i for i in indices if i not in self._cache})
        if missing:
            for i, f in zip(missing, self._inner.get_batch(missing)):
                self._cache[i] = f
        return np.stack([self._cache[i] for i in indices])

    def get(self, idx: int) -> np.ndarray:
        if idx not in self._cache:
            self._cache[idx] = self._inner.get(idx)
        return self._cache[idx]

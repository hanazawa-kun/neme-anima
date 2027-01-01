"""Fase 5: bounded overlap of CPU scene detection with the GPU stages of the previous episode."""

from __future__ import annotations

import logging
import os
import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

MAX_ACTIVE_EPISODES = 2
_OFF = {"0", "false", "no", "off"}
_warned: set[str] = set()


@dataclass(frozen=True)
class SceneKey:
    """Everything that decides the scene list; a prefetched result is used only on an exact match."""

    path: str
    size: int
    mtime_ns: int
    threshold: float
    min_len: int
    ranges: tuple | None
    workers: int


def scene_key(
    video_path: Path, *, threshold: float, min_len: int, ranges, workers: int,
) -> SceneKey:
    st = Path(video_path).stat()
    norm = None if ranges is None else tuple((int(a), int(b)) for a, b in ranges)
    return SceneKey(str(Path(video_path).resolve()), st.st_size, st.st_mtime_ns,
                    float(threshold), int(min_len), norm, int(workers))


def overlap_limit(configured: int = 0) -> int:
    """Active episodes allowed at once: ``NEME_OVERLAP_EPISODES`` > config > 2; 1 = off; max 2."""
    raw = os.environ.get("NEME_OVERLAP_EPISODES", "").strip()
    value = configured
    if raw:
        try:
            value = int(raw)
        except ValueError:
            if raw not in _warned:
                _warned.add(raw)
                logger.warning("NEME_OVERLAP_EPISODES=%r is not an integer; using the default", raw)
    if value <= 0:
        value = MAX_ACTIVE_EPISODES
    if value > MAX_ACTIVE_EPISODES:
        if str(value) not in _warned:
            _warned.add(str(value))
            logger.warning("overlap of %d episodes requested; capped at %d (Master Plan "
                           "Bagian 3 butir 1)", value, MAX_ACTIVE_EPISODES)
        value = MAX_ACTIVE_EPISODES
    return value


def overlap_disabled_by_env() -> bool:
    return os.environ.get("NEME_OVERLAP_EPISODES", "").strip().lower() in _OFF


@dataclass
class PrefetchOutcome:
    status: str            # hit | none | stale | failed
    scenes: list | None = None
    compute_s: float = 0.0
    wait_s: float = 0.0
    error: str = ""

    @property
    def overlap_s(self) -> float:
        return max(0.0, self.compute_s - self.wait_s) if self.status == "hit" else 0.0


class _Slot:
    def __init__(self, tag: str):
        self.tag = tag
        self.cancel = threading.Event()
        self.done = threading.Event()
        self.key: SceneKey | None = None
        self.scenes: list | None = None
        self.error: str = ""
        self.compute_s = 0.0


class ScenePrefetcher:
    """One background scene scan at a time (bounded: at most two active episodes)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._slot: _Slot | None = None

    def busy(self) -> bool:
        with self._lock:
            return self._slot is not None and not self._slot.done.is_set()

    def submit(self, tag: str, producer: Callable[[Callable[[], bool]], tuple[SceneKey, list]]) -> bool:
        """Start ``producer(should_cancel) -> (key, scenes)`` in a daemon thread.

        Returns False (nothing started) while another scan is still running. A finished
        result for another episode is dropped, so results never accumulate.
        """
        with self._lock:
            cur = self._slot
            if cur is not None and not cur.done.is_set():
                return cur.tag == tag
            slot = _Slot(tag)
            self._slot = slot

        def run() -> None:
            t0 = time.perf_counter()
            try:
                slot.key, slot.scenes = producer(slot.cancel.is_set)
            except BaseException as exc:  # noqa: BLE001 - reported, never lost
                slot.error = f"{type(exc).__name__}: {exc}"
                if slot.cancel.is_set():
                    logger.info("scene prefetch for %s cancelled", tag)
                else:
                    logger.error("scene prefetch for %s failed; the episode will detect its "
                                 "scenes itself\n%s", tag, traceback.format_exc())
            finally:
                slot.compute_s = time.perf_counter() - t0
                slot.done.set()

        threading.Thread(target=run, name="scene-prefetch", daemon=True).start()
        return True

    def take(
        self, tag: str, key: SceneKey, *, cancel_check: Callable[[], None] | None = None,
        poll_s: float = 0.2,
    ) -> PrefetchOutcome:
        """Wait for the prefetch of ``tag`` (polling ``cancel_check``) and return its outcome."""
        with self._lock:
            slot = self._slot
            if slot is None or slot.tag != tag:
                return PrefetchOutcome("none")
        t0 = time.perf_counter()
        try:
            while not slot.done.wait(poll_s):
                if cancel_check is not None:
                    cancel_check()
        except BaseException:
            slot.cancel.set()
            raise
        wait = time.perf_counter() - t0
        with self._lock:
            if self._slot is slot:
                self._slot = None
        if slot.error:
            return PrefetchOutcome("failed", compute_s=slot.compute_s, wait_s=wait,
                                   error=slot.error)
        if slot.key != key:
            logger.warning("prefetched scenes for %s were made with other parameters "
                           "(%s vs %s); discarded", tag, slot.key, key)
            return PrefetchOutcome("stale", compute_s=slot.compute_s, wait_s=wait)
        return PrefetchOutcome("hit", scenes=slot.scenes, compute_s=slot.compute_s, wait_s=wait)

    def cancel(self, tag: str | None = None) -> None:
        """Ask the running scan (of ``tag``, or any) to stop at its next chunk."""
        with self._lock:
            slot = self._slot
            if slot is not None and (tag is None or slot.tag == tag):
                slot.cancel.set()

    def shutdown(self, timeout_s: float = 60.0) -> None:
        with self._lock:
            slot = self._slot
        if slot is None:
            return
        slot.cancel.set()
        slot.done.wait(timeout_s)
        with self._lock:
            if self._slot is slot:
                self._slot = None


scene_prefetcher = ScenePrefetcher()

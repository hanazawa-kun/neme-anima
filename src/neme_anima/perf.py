"""Worker sizing, thread-local video readers, run profiling and golden-set benchmark."""

from __future__ import annotations

import ctypes
import json
import logging
import os
import shutil
import statistics
import subprocess
import sys
import threading
import time
import uuid
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from datetime import UTC, datetime
from pathlib import Path

from neme_anima.config import PerfConfig
from neme_anima.pipeline_progress import PipelineCancelled, PipelineProgress
from neme_anima.storage.metadata import FrameRecord, MetadataLog

logger = logging.getLogger(__name__)

SESSION_ID = uuid.uuid4().hex[:8]
PERF_LOG_NAME = "perf_runs.jsonl"
GPU_IDLE_PCT = 10.0


def _clamp(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, v))


def cpu_threads() -> int:
    return os.cpu_count() or 4


def _env_int(name: str) -> int:
    try:
        return int(os.environ.get(name, "0"))
    except ValueError:
        return 0


def resolve_workers(cfg: PerfConfig) -> dict[str, int]:
    """Concrete worker counts. Explicit config / NEME_*_WORKERS env wins; else
    auto-size conservatively (20 threads -> scene 6, detect 4, identify 6, tag 3).

    Why not "as many as possible": the GPU serialises kernels anyway
    (inference concurrency is capped separately, see ``_winenv.gpu_concurrency``)
    while every extra worker adds a decoder, its frame buffers and CUDA
    workspace. Past ~4-6 workers extra threads only add memory and driver
    pressure. ``NEME_SAFE_MODE=1`` forces everything to a single worker.
    """
    if os.environ.get("NEME_SAFE_MODE", "").strip().lower() in {"1", "true", "yes", "on"}:
        return {"scene": 1, "detect": 1, "identify": 1, "tag": 1}
    n = cpu_threads()
    auto = {
        "scene": _clamp(n // 3, 2, 8),
        "detect": _clamp(n // 5, 2, 4),
        "identify": _clamp(n // 3, 2, 8),
        "tag": _clamp(n // 6, 2, 3),
    }
    out = {}
    for key in auto:
        explicit = getattr(cfg, f"{key}_workers", 0) or _env_int(f"NEME_{key.upper()}_WORKERS")
        out[key] = max(1, explicit) if explicit else auto[key]
    return out


class VideoReaders:
    """One decoder ``Video`` per thread (a reader is not thread-safe).

    ``decode_threads`` caps ffmpeg's internal threads per reader so N readers
    do not each grab every core. :meth:`recycle` drops every reader's native
    decoder from any thread (each reopens on its next read); :meth:`set_backend`
    does the same and makes readers open a different decoder from then on.
    """

    def __init__(self, path: Path, *, workers: int, backend: str | None = None):
        self.path = Path(path)
        self.decode_threads = max(1, cpu_threads() // max(1, workers))
        self.backend = backend
        self.recycles = 0
        self._local = threading.local()
        self._all: list = []
        self._all_lock = threading.Lock()

    def get(self):
        from neme_anima.video import Video

        v = getattr(self._local, "video", None)
        if v is None:
            extra = {"backend": self.backend} if self.backend else {}
            v = Video(self.path, decode_threads=self.decode_threads, **extra)
            self._local.video = v
            with self._all_lock:
                self._all.append(v)
        return v

    def _snapshot(self) -> list:
        with self._all_lock:
            return list(self._all)

    def recycle(self) -> int:
        """Close every reader's native decoder now. Returns how many readers exist."""
        videos = self._snapshot()
        for v in videos:
            try:
                v.recycle(self.backend)
            except Exception as exc:  # noqa: BLE001
                logger.warning("recycling a video reader failed: %s: %s", type(exc).__name__, exc)
        self.recycles += 1
        return len(videos)

    def decoders(self) -> set[str]:
        names = {v.backend for v in self._snapshot()}
        if self.backend:
            names.add(self.backend)
        return names

    def set_backend(self, name: str) -> None:
        self.backend = name
        self.recycle()

    def close(self) -> None:
        with self._all_lock:
            videos, self._all = self._all, []
        self._local = threading.local()
        for v in videos:
            try:
                v.close()
            except Exception as exc:  # noqa: BLE001
                logger.warning("closing a video reader failed: %s: %s", type(exc).__name__, exc)


def profiling_enabled() -> bool:
    return os.environ.get("NEME_PROFILE", "1").strip().lower() not in {"0", "false", "no", "off"}


def _sample_interval() -> float:
    try:
        return max(0.2, float(os.environ.get("NEME_PROFILE_INTERVAL", "1.0")))
    except ValueError:
        return 1.0


class _MemCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


class _FileTime(ctypes.Structure):
    _fields_ = [("lo", ctypes.c_uint32), ("hi", ctypes.c_uint32)]

    def value(self) -> int:
        return (self.hi << 32) | self.lo


def _proc_mem_mb() -> tuple[float, float]:
    try:
        if sys.platform == "win32":
            from ctypes import wintypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE, ctypes.POINTER(_MemCounters), wintypes.DWORD]
            counters = _MemCounters()
            counters.cb = ctypes.sizeof(counters)
            if psapi.GetProcessMemoryInfo(
                    kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
                return counters.WorkingSetSize / 1048576, counters.PagefileUsage / 1048576
            return 0.0, 0.0
        with open("/proc/self/statm", encoding="ascii") as f:
            parts = f.read().split()
        page = os.sysconf("SC_PAGE_SIZE") / 1048576
        return int(parts[1]) * page, int(parts[0]) * page
    except (OSError, ValueError, IndexError, AttributeError):
        return 0.0, 0.0


def _descendants(pairs: list[tuple[int, int]], root: int) -> set[int]:
    """PIDs below ``root`` given ``(pid, parent_pid)`` pairs (pure; tested)."""
    kids: dict[int, list[int]] = {}
    for pid, ppid in pairs:
        kids.setdefault(ppid, []).append(pid)
    out: set[int] = set()
    todo = [root]
    while todo:
        for child in kids.get(todo.pop(), ()):
            if child not in out and child != root:
                out.add(child)
                todo.append(child)
    return out


class _ProcEntry32(ctypes.Structure):
    _fields_ = [
        ("dwSize", ctypes.c_uint32), ("cntUsage", ctypes.c_uint32),
        ("th32ProcessID", ctypes.c_uint32), ("th32DefaultHeapID", ctypes.c_size_t),
        ("th32ModuleID", ctypes.c_uint32), ("cntThreads", ctypes.c_uint32),
        ("th32ParentProcessID", ctypes.c_uint32), ("pcPriClassBase", ctypes.c_long),
        ("dwFlags", ctypes.c_uint32), ("szExeFile", ctypes.c_wchar * 260),
    ]


def children_mem_mb() -> tuple[int, float]:
    """``(child process count, summed working set in MB)`` of every descendant of this
    process. The scene scanner is a spawned process pool, invisible to ``_proc_mem_mb``
    (Fase 5.1: RSS read 337 MB while 6 scanners were using the CPU). ``(0, 0.0)`` when it
    cannot be read; never raises. The Windows branch is untested outside Windows."""
    try:
        me = os.getpid()
        if sys.platform == "win32":
            from ctypes import wintypes

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
            k32.OpenProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE, ctypes.POINTER(_MemCounters), wintypes.DWORD]
            snap = k32.CreateToolhelp32Snapshot(0x2, 0)  # TH32CS_SNAPPROCESS
            if snap in (None, wintypes.HANDLE(-1).value):
                return 0, 0.0
            pairs: list[tuple[int, int]] = []
            try:
                entry = _ProcEntry32()
                entry.dwSize = ctypes.sizeof(entry)
                ok = k32.Process32FirstW(snap, ctypes.byref(entry))
                while ok:
                    pairs.append((entry.th32ProcessID, entry.th32ParentProcessID))
                    ok = k32.Process32NextW(snap, ctypes.byref(entry))
            finally:
                k32.CloseHandle(snap)
            total = 0.0
            kids = _descendants(pairs, me)
            for pid in kids:
                h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
                if not h:
                    continue
                try:
                    c = _MemCounters()
                    c.cb = ctypes.sizeof(c)
                    if psapi.GetProcessMemoryInfo(h, ctypes.byref(c), c.cb):
                        total += c.WorkingSetSize / 1048576
                finally:
                    k32.CloseHandle(h)
            return len(kids), total
        page = os.sysconf("SC_PAGE_SIZE") / 1048576
        pairs, rss = [], {}
        for name in os.listdir("/proc"):
            if not name.isdigit():
                continue
            try:
                with open(f"/proc/{name}/stat", encoding="ascii", errors="replace") as f:
                    stat = f.read()
                ppid = int(stat.rsplit(")", 1)[1].split()[1])
                with open(f"/proc/{name}/statm", encoding="ascii") as f:
                    rss[int(name)] = int(f.read().split()[1]) * page
            except (OSError, ValueError, IndexError):
                continue  # the process ended while we looked
            pairs.append((int(name), ppid))
        kids = _descendants(pairs, me)
        return len(kids), sum(rss.get(k, 0.0) for k in kids)
    except Exception:  # noqa: BLE001 - telemetry must never take the run down
        return 0, 0.0


def _rss_mb() -> float:
    return _proc_mem_mb()[0]


class MemoryPressureError(RuntimeError):
    pass


class _MemStatus(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def system_memory() -> dict | None:
    try:
        if sys.platform == "win32":
            st = _MemStatus()
            st.dwLength = ctypes.sizeof(st)
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            if not kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return None
            mb = 1048576
            return {
                "total_mb": st.ullTotalPhys / mb,
                "avail_mb": st.ullAvailPhys / mb,
                "commit_total_mb": st.ullTotalPageFile / mb,
                "commit_avail_mb": st.ullAvailPageFile / mb,
            }
        info: dict[str, float] = {}
        with open("/proc/meminfo", encoding="ascii") as f:
            for line in f:
                key, _, rest = line.partition(":")
                info[key] = int(rest.split()[0]) / 1024
        return {
            "total_mb": info["MemTotal"],
            "avail_mb": info["MemAvailable"],
            "commit_total_mb": None,
            "commit_avail_mb": None,
        }
    except (OSError, ValueError, KeyError, IndexError, AttributeError):
        return None


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def memory_thresholds_mb(total_mb: float) -> tuple[float, float]:
    hard_default = min(4.0, max(2.0, 0.04 * total_mb / 1024))
    hard = _env_float("NEME_MEM_HARD_GB", hard_default) * 1024
    soft = _env_float("NEME_MEM_SOFT_GB", hard / 1024 * 2.5) * 1024
    return hard, max(soft, hard)


def detect_memory_budget_mb(total_mb: float) -> float:
    """How far the process may grow above its stage-start commit while decoding.

    ``NEME_DETECT_MEM_GB`` overrides; ``0`` disables the governor. Default is 8 % of
    system RAM clamped to 3..10 GiB (about 7.6 GiB on a 96 GB machine).
    """
    default = min(10.0, max(3.0, 0.08 * total_mb / 1024)) if total_mb else 6.0
    return max(0.0, _env_float("NEME_DETECT_MEM_GB", default)) * 1024


def memory_level(mem: dict, hard_mb: float, soft_mb: float) -> str:
    free = [mem["avail_mb"]]
    if mem.get("commit_avail_mb") is not None:
        free.append(mem["commit_avail_mb"])
    low = min(free)
    if low < hard_mb:
        return "hard"
    if low < soft_mb:
        return "soft"
    return "ok"


def memory_is_low() -> bool:
    mem = system_memory()
    if mem is None:
        return False
    hard, soft = memory_thresholds_mb(mem["total_mb"])
    return memory_level(mem, hard, soft) != "ok"


def memory_report(mem: dict | None = None) -> str:
    mem = mem or system_memory()
    rss, commit = _proc_mem_mb()
    parts = []
    if mem:
        parts.append(f"RAM free {mem['avail_mb'] / 1024:.1f} of {mem['total_mb'] / 1024:.1f} GiB")
        if mem.get("commit_avail_mb") is not None:
            parts.append(
                f"commit free {mem['commit_avail_mb'] / 1024:.1f} of "
                f"{mem['commit_total_mb'] / 1024:.1f} GiB")
    parts.append(f"this process RSS {rss / 1024:.1f} GiB, commit {commit / 1024:.1f} GiB")
    return "; ".join(parts)


def _system_cpu_times() -> tuple[int, int] | None:
    try:
        if sys.platform == "win32":
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            idle, kernel, user = _FileTime(), _FileTime(), _FileTime()
            if not kernel32.GetSystemTimes(
                    ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
                return None
            total = kernel.value() + user.value()
            return total - idle.value(), total
        with open("/proc/stat", encoding="ascii") as f:
            parts = [int(x) for x in f.readline().split()[1:]]
        idle = parts[3] + (parts[4] if len(parts) > 4 else 0)
        total = sum(parts)
        return total - idle, total
    except (OSError, ValueError, IndexError, AttributeError):
        return None


def _nvidia_smi(fields: str) -> list[str] | None:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        out = subprocess.run(
            [exe, f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0 or not out.stdout.strip():
        return None
    return [x.strip() for x in out.stdout.strip().splitlines()[0].split(",")]


def _gpu_sample() -> tuple[float, float] | None:
    row = _nvidia_smi("utilization.gpu,memory.used")
    if row is None:
        return None
    try:
        return float(row[0]), float(row[1])
    except (ValueError, IndexError):
        return None


_GPU_INFO: dict | None = None


def gpu_info() -> dict:
    global _GPU_INFO
    if _GPU_INFO is None:
        row = _nvidia_smi("name,driver_version,memory.total")
        _GPU_INFO = {}
        if row and len(row) >= 3:
            try:
                _GPU_INFO = {"name": row[0], "driver": row[1], "vram_total_mb": float(row[2])}
            except ValueError:
                _GPU_INFO = {}
    return _GPU_INFO


class ResourceSampler:
    def __init__(self, interval: float):
        self.interval = interval
        self.samples: list[dict] = []
        self._stage = "-"
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="perf-sampler", daemon=True)
        self._t0 = time.perf_counter()
        self._gpu_ok = shutil.which("nvidia-smi") is not None

    def start(self) -> None:
        self._t0 = time.perf_counter()
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=self.interval + 6)

    def set_stage(self, name: str) -> None:
        self._stage = name

    def _loop(self) -> None:
        cores = cpu_threads()
        prev_sys = _system_cpu_times()
        prev_proc = time.process_time()
        prev_t = time.perf_counter()
        while not self._stop.wait(self.interval):
            now = time.perf_counter()
            proc = time.process_time()
            cur_sys = _system_cpu_times()
            dt = max(1e-6, now - prev_t)
            sample = {
                "t": round(now - self._t0, 2),
                "stage": self._stage,
                "cpu_proc_cores": round((proc - prev_proc) / dt, 2),
                "rss_mb": round(_proc_mem_mb()[0], 1),
                "cores": cores,
            }
            commit = _proc_mem_mb()[1]
            if commit:
                sample["commit_mb"] = round(commit, 1)
            sysmem = system_memory()
            if sysmem:
                sample["avail_mb"] = round(sysmem["avail_mb"], 1)
            if prev_sys and cur_sys and cur_sys[1] > prev_sys[1]:
                sample["cpu_sys"] = round(
                    100.0 * (cur_sys[0] - prev_sys[0]) / (cur_sys[1] - prev_sys[1]), 1)
            if self._gpu_ok:
                gpu = _gpu_sample()
                if gpu is None:
                    self._gpu_ok = False
                else:
                    sample["gpu_util"], sample["vram_mb"] = gpu
            self.samples.append(sample)
            prev_sys, prev_proc, prev_t = cur_sys, proc, now


class MemoryGuard:
    def __init__(self, *, interval: float | None = None, trace_interval: float = 5.0):
        mem = system_memory()
        self.total_mb = mem["total_mb"] if mem else 0.0
        self.hard_mb, self.soft_mb = memory_thresholds_mb(self.total_mb)
        self.enabled = (
            mem is not None
            and os.environ.get("NEME_MEM_GUARD", "1").strip().lower()
            not in {"0", "false", "no", "off"}
        )
        self.interval = interval if interval is not None else max(
            0.2, _env_float("NEME_MEM_GUARD_INTERVAL", 0.5))
        self.soft_wait_s = max(0.0, _env_float("NEME_MEM_SOFT_WAIT_S", 30.0))
        self.trace_interval = trace_interval
        self.trace_path: Path | None = None
        self.min_avail_mb: float | None = None
        self.min_commit_avail_mb: float | None = None
        self.peak_commit_mb = 0.0
        self.tripped: str | None = None
        self._soft = threading.Event()
        self._gave_up = False
        self._stage = "-"
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._trace = None
        self._last_trace = 0.0
        self._t0 = time.perf_counter()
        self._relief: list = []
        self._relief_lock = threading.Lock()
        self._last_relief = 0.0
        self._extra: dict = {}
        self.relief_interval_s = 2.0

    def add_relief(self, fn) -> None:
        """Register ``fn()`` to run (on the guard thread, so keep it tiny) when memory is tight."""
        with self._relief_lock:
            if fn not in self._relief:
                self._relief.append(fn)

    def remove_relief(self, fn) -> None:
        with self._relief_lock:
            if fn in self._relief:
                self._relief.remove(fn)

    def note(self, **fields) -> None:
        """Extra fields (frames done, reader recycles ...) merged into every trace row."""
        self._extra.update(fields)

    def event(self, name: str, **fields) -> None:
        """Write a named trace row now (fsynced), with ``fields`` merged in."""
        row = self._snapshot(system_memory())
        row.update(fields)
        row["event"] = name
        self._write(row)

    def _fire_relief(self) -> None:
        with self._relief_lock:
            fns = list(self._relief)
        for fn in fns:
            try:
                fn()
            except Exception as exc:  # noqa: BLE001 - relief must never kill the guard
                logger.warning("memory relief callback failed: %s: %s", type(exc).__name__, exc)

    def set_stage(self, name: str) -> None:
        self._stage = name

    def start(self) -> None:
        if not self.enabled or self._thread is not None:
            return
        self._t0 = time.perf_counter()
        self._open_trace()
        self._event("start", system_memory())
        self._thread = threading.Thread(target=self._loop, name="memory-guard", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        thread, self._thread = self._thread, None
        if thread is not None and thread.is_alive():
            thread.join(timeout=self.interval + 3)
        if self._trace is not None:
            self._event("stop", system_memory())
            try:
                self._trace.close()
            except OSError:
                pass
            self._trace = None

    def summary(self) -> dict:
        return {
            "enabled": self.enabled,
            "hard_mb": round(self.hard_mb),
            "soft_mb": round(self.soft_mb),
            "tripped": self.tripped,
            "ram_free_min_mb": self.min_avail_mb,
            "commit_free_min_mb": self.min_commit_avail_mb,
            "process_commit_peak_mb": round(self.peak_commit_mb, 1),
            "trace": str(self.trace_path) if self.trace_path else None,
        }

    def check(self) -> None:
        if self.tripped is not None:
            raise MemoryPressureError(self.tripped)
        if not self._soft.is_set() or self._gave_up:
            return
        deadline = time.monotonic() + self.soft_wait_s
        while self._soft.is_set() and self.tripped is None and time.monotonic() < deadline:
            time.sleep(0.25)
        if self.tripped is not None:
            raise MemoryPressureError(self.tripped)
        if self._soft.is_set():
            self._gave_up = True
            self._event("backpressure_expired", system_memory())

    def _open_trace(self) -> None:
        try:
            from neme_anima._winenv import log_dir

            d = log_dir()
            old = sorted(d.glob("memory_trace_*.log"), key=lambda q: q.stat().st_mtime)
            for q in old[:-7]:
                try:
                    q.unlink()
                except OSError:
                    pass
            self.trace_path = d / f"memory_trace_{SESSION_ID}.log"
            self._trace = open(self.trace_path, "a", encoding="utf-8", newline="\n")
        except OSError as exc:
            logger.warning("memory trace unavailable: %s", exc)
            self._trace = None

    def _write(self, record: dict) -> None:
        if self._trace is None:
            return
        try:
            self._trace.write(json.dumps(record) + "\n")
            self._trace.flush()
            os.fsync(self._trace.fileno())
        except (OSError, ValueError):
            pass

    def _snapshot(self, mem: dict | None) -> dict:
        rss, commit = _proc_mem_mb()
        row = {
            "t": round(time.perf_counter() - self._t0, 1),
            "stage": self._stage,
            "rss_mb": round(rss),
            "commit_mb": round(commit),
        }
        row.update(self._extra)
        n_children, child_rss = children_mem_mb()
        row["child_count"] = n_children
        row["child_rss_mb"] = round(child_rss)
        if mem:
            row["ram_free_mb"] = round(mem["avail_mb"])
            if mem.get("commit_avail_mb") is not None:
                row["commit_free_mb"] = round(mem["commit_avail_mb"])
        gpu = _gpu_sample() if shutil.which("nvidia-smi") else None
        if gpu:
            row["vram_mb"] = gpu[1]
        return row

    def _event(self, name: str, mem: dict | None) -> None:
        row = self._snapshot(mem)
        row["event"] = name
        self._write(row)

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            mem = system_memory()
            if mem is None:
                continue
            commit = _proc_mem_mb()[1]
            self.peak_commit_mb = max(self.peak_commit_mb, commit)
            self.min_avail_mb = (
                mem["avail_mb"] if self.min_avail_mb is None
                else min(self.min_avail_mb, mem["avail_mb"]))
            if mem.get("commit_avail_mb") is not None:
                self.min_commit_avail_mb = (
                    mem["commit_avail_mb"] if self.min_commit_avail_mb is None
                    else min(self.min_commit_avail_mb, mem["commit_avail_mb"]))
            level = memory_level(mem, self.hard_mb, self.soft_mb)
            now = time.perf_counter()
            if level == "hard":
                self._trip(mem)
                continue
            if level == "soft" and not self._soft.is_set():
                self._soft.set()
                self._event("soft", mem)
            if level == "soft" and now - self._last_relief >= self.relief_interval_s:
                self._last_relief = now
                self._fire_relief()
            if level == "ok" and self._soft.is_set():
                self._soft.clear()
                self._gave_up = False
                self._event("recovered", mem)
            if now - self._last_trace >= self.trace_interval:
                self._last_trace = now
                self._write(self._snapshot(mem))

    def _trip(self, mem: dict) -> None:
        if self.tripped is not None:
            return
        self.tripped = (
            f"memory guard stopped the run before the system started thrashing "
            f"(stage {self._stage}): {memory_report(mem)}. Lower NEME_DETECT_MEM_GB / "
            f"NEME_DETECT_BATCH / the worker counts, set NEME_DECODER=opencv, or close "
            f"other programs. "
            f"Trace: {self.trace_path}"
        )
        self._event("TRIPPED", mem)
        try:
            print(f"[neme-anima] MEMORY GUARD: {self.tripped}", file=sys.stderr, flush=True)
        except Exception:  # noqa: BLE001
            pass


class ReaderMemoryGovernor:
    """Keeps decoder memory bounded during a long parallel decode stage.

    The consumer thread calls :meth:`tick` after every finished task. When the
    process has grown more than ``budget_mb`` above where the stage started, or the
    memory guard asked for relief, every reader's native decoder is closed (memory
    goes back to the OS) and reopens on its next read. If recycling twice in a row
    frees almost nothing the growth is not tied to the readers: decoding then
    switches to OpenCV, and the guard's hard stop remains the last line of defence.
    """

    JUDGE_AFTER_S = 1.5
    MIN_FREED_FRACTION = 0.3

    def __init__(
        self, readers, *, budget_mb: float, guard: MemoryGuard | None = None,
        min_interval_s: float = 2.0, clock=time.monotonic, mem_fn=None,
        fallback_backend: str | None = "opencv",
    ):
        self.readers = readers
        self.budget_mb = budget_mb
        self.guard = guard
        self.min_interval_s = min_interval_s
        self.fallback_backend = fallback_backend
        self._clock = clock
        self._mem = mem_fn or (lambda: _proc_mem_mb()[1])
        self.base_mb = 0.0
        self.recycles = 0
        self.ineffective = 0
        self.downgraded = False
        self._pending: tuple[float, float] | None = None
        self._last = float("-inf")
        self._relief = threading.Event()
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return self.budget_mb > 0

    def start(self) -> None:
        self.base_mb = self._mem()
        if self.guard is not None and self.enabled:
            self.guard.add_relief(self.request_relief)

    def stop(self) -> None:
        if self.guard is not None:
            self.guard.remove_relief(self.request_relief)

    def request_relief(self) -> None:
        self._relief.set()

    def _event(self, name: str, **fields) -> None:
        if self.guard is not None:
            self.guard.event(name, **fields)

    def _decoder_label(self) -> str:
        """The decoder in effect for the trace: the governor's explicit override
        (after a downgrade), else what ``NEME_DECODER`` asks for. It used to be
        "auto" even when the user forced opencv, which made A/B traces ambiguous."""
        from neme_anima.video import decoder_policy

        return self.readers.backend or decoder_policy().primary

    def tick(self, frames_done: int = 0) -> bool:
        """Returns True when the readers were recycled by this call."""
        if not self.enabled:
            return False
        with self._lock:
            now, cur = self._clock(), self._mem()
            if self.guard is not None:
                self.guard.note(frames_done=frames_done, reader_recycles=self.recycles,
                                decoder=self._decoder_label())
            self._judge(now, cur)
            over = cur - self.base_mb > self.budget_mb
            if not (over or self._relief.is_set()) or now - self._last < self.min_interval_s:
                return False
            self._relief.clear()
            self._last = now
            self.recycles += 1
            import gc

            gc.collect()
            self.readers.recycle()
            self._pending = (now, cur)
            if self.ineffective >= 2 and not self.downgraded and self.fallback_backend is None:
                self._give_up("recycling the video readers freed nothing and there is no "
                              "other decoder to switch to")
            elif self.ineffective >= 2 and not self.downgraded:
                self.downgraded = True
                logger.warning(
                    "recycling the video readers did not release memory (process +%.1f GiB); "
                    "switching decoding to %s", (cur - self.base_mb) / 1024, self.fallback_backend)
                self.readers.set_backend(self.fallback_backend)
                self._event("decoder_downgrade", to=self.fallback_backend)
            else:
                self._event("reader_recycle", before_mb=round(cur), recycles=self.recycles)
            return True

    def _give_up(self, why: str) -> None:
        self.budget_mb = 0.0
        self.stop()
        logger.warning("%s; memory growth is not decoder-bound, governor disabled "
                       "(the memory guard's hard stop is still active)", why)
        self._event("governor_gave_up", reason=why)

    def _judge(self, now: float, cur: float) -> None:
        if self._pending is None or now - self._pending[0] < self.JUDGE_AFTER_S:
            return
        before = self._pending[1]
        self._pending = None
        excess = before - self.base_mb
        if excess <= 0:
            return
        freed = before - cur
        if freed < self.MIN_FREED_FRACTION * excess:
            self.ineffective += 1
            self._event("recycle_ineffective", before_mb=round(before), after_mb=round(cur))
            if self.downgraded and self.ineffective >= 4:
                # Not the decoder at all: stop churning readers; the guard's hard stop
                # and the trace now decide.
                self._give_up(f"decoder recycling and the {self.fallback_backend} fallback "
                              "freed nothing")
        else:
            self.ineffective = 0
            self._event("recycle_effective", before_mb=round(before), after_mb=round(cur))


def _avg(values: list[float]) -> float | None:
    return round(statistics.fmean(values), 2) if values else None


def _peak(values: list[float]) -> float | None:
    return round(max(values), 2) if values else None


def _resource_stats(samples: list[dict]) -> dict:
    def col(key: str) -> list[float]:
        return [s[key] for s in samples if key in s]

    gpu = col("gpu_util")
    return {
        "samples": len(samples),
        "cpu_sys_avg": _avg(col("cpu_sys")),
        "cpu_sys_peak": _peak(col("cpu_sys")),
        "cpu_proc_cores_avg": _avg(col("cpu_proc_cores")),
        "cpu_proc_cores_peak": _peak(col("cpu_proc_cores")),
        "gpu_util_avg": _avg(gpu),
        "gpu_util_peak": _peak(gpu),
        "gpu_idle_frac": (
            round(sum(1 for g in gpu if g < GPU_IDLE_PCT) / len(gpu), 3) if gpu else None),
        "vram_peak_mb": _peak(col("vram_mb")),
        "rss_peak_mb": _peak(col("rss_mb")),
        "commit_peak_mb": _peak(col("commit_mb")),
        "ram_free_min_mb": (round(min(col("avail_mb")), 1) if col("avail_mb") else None),
    }


class RunProfiler:
    def __init__(self, *, kind: str, project_root: Path, video_stem: str | None,
                 release_models: bool):
        self.kind = kind
        self.project_root = Path(project_root)
        self.video_stem = video_stem
        self.release_models = release_models
        self.info: dict = {}
        self.paused_s = 0.0
        self.phase_s: dict[str, float] = defaultdict(float)
        self.phase_outside_s = 0.0
        self._stages: dict[str, dict] = {}
        self._active: str | None = None
        self._lock = threading.Lock()
        self._sampler = ResourceSampler(_sample_interval())
        self._t0 = time.perf_counter()
        self._started_at = datetime.now(UTC).isoformat(timespec="seconds")

    def start(self) -> None:
        self._t0 = time.perf_counter()
        self._sampler.start()

    def note(self, **kv) -> None:
        with self._lock:
            if "video_stem" in kv:
                self.video_stem = kv.pop("video_stem")
            self.info.update(kv)

    def stage_start(self, key: str, total: int) -> None:
        with self._lock:
            now = time.perf_counter()
            self._stages[key] = {"t0": now, "t1": None, "total": total, "advanced": 0,
                                 "first_advance": None, "status": "running"}
            self._active = key
        self._sampler.set_stage(key)

    def stage_advance(self, key: str, n: int) -> None:
        with self._lock:
            st = self._stages.get(key)
            if st is None:
                return
            if st["first_advance"] is None:
                st["first_advance"] = time.perf_counter() - st["t0"]
            st["advanced"] += n

    def stage_end(self, key: str, status: str) -> None:
        with self._lock:
            st = self._stages.get(key)
            if st is not None and st["t1"] is None:
                st["t1"] = time.perf_counter()
                st["status"] = status
            if self._active == key:
                self._active = None
        self._sampler.set_stage("-")

    def add_pause(self, seconds: float) -> None:
        with self._lock:
            self.paused_s += seconds

    @contextmanager
    def phase(self, key: str) -> Iterator[None]:
        with self._lock:
            outside = self._active is None
            previous = self._active or "-"
        self._sampler.set_stage(key)
        t = time.perf_counter()
        try:
            yield
        finally:
            dt = time.perf_counter() - t
            with self._lock:
                self.phase_s[key] += dt
                if outside:
                    self.phase_outside_s += dt
            self._sampler.set_stage(previous)

    def finish(self, status: str) -> dict:
        self._sampler.stop()
        wall = time.perf_counter() - self._t0
        samples = self._sampler.samples
        now = time.perf_counter()
        stages: dict[str, dict] = {}
        for key, st in self._stages.items():
            end = st["t1"] if st["t1"] is not None else now
            sec = end - st["t0"]
            entry = {
                "sec": round(sec, 2),
                "status": st["status"],
                "items": st["advanced"],
                "items_total": st["total"],
                "items_per_s": (
                    round(st["advanced"] / sec, 2) if st["advanced"] and sec > 0 else None),
                "first_advance_s": (round(st["first_advance"], 2)
                                    if st["first_advance"] is not None else None),
            }
            entry.update(_resource_stats([s for s in samples if s["stage"] == key]))
            stages[key] = entry
        phases = {}
        for key, sec in self.phase_s.items():
            entry = {"sec": round(sec, 2)}
            entry.update(_resource_stats([s for s in samples if s["stage"] == key]))
            phases[key] = entry
        stage_sum = sum(v["sec"] for v in stages.values())
        gpu_vram = [s["vram_mb"] for s in samples if "vram_mb" in s]
        record = {
            "session": SESSION_ID,
            "started_at": self._started_at,
            "kind": self.kind,
            "video_stem": self.video_stem,
            "status": status,
            "release_models": self.release_models,
            "wall_s": round(wall, 2),
            "paused_s": round(self.paused_s, 2),
            "untracked_s": round(
                max(0.0, wall - stage_sum - self.paused_s - self.phase_outside_s), 2),
            "stages": stages,
            "phases": phases,
            "vram_start_mb": gpu_vram[0] if gpu_vram else None,
            "vram_end_mb": gpu_vram[-1] if gpu_vram else None,
            "total": _resource_stats(samples),
            "info": dict(self.info),
            "env": {k: v for k, v in sorted(os.environ.items()) if k.startswith("NEME_")},
            "gpu": gpu_info(),
            "cpu_threads": cpu_threads(),
            "sample_interval_s": self._sampler.interval,
        }
        path = self.project_root / "output" / PERF_LOG_NAME
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(record) + "\n")
        except OSError as exc:
            logger.warning("could not write %s: %s", path, exc)
        return record


class ProfilingProgress(PipelineProgress):
    def __init__(self, inner: PipelineProgress, profiler: RunProfiler):
        self._inner = inner
        self.profiler = profiler

    def __getattr__(self, name: str):
        return getattr(self._inner, name)

    def raise_if_cancelled(self) -> None:
        self._inner.raise_if_cancelled()

    def stage_start(self, key: str, label: str, *, total: int = 0, message: str = "") -> None:
        self.profiler.stage_start(key, total)
        self._inner.stage_start(key, label, total=total, message=message)

    def stage_advance(self, key: str, n: int = 1) -> None:
        self.profiler.stage_advance(key, n)
        self._inner.stage_advance(key, n)

    def stage_message(self, key: str, message: str) -> None:
        self._inner.stage_message(key, message)

    def stage_done(self, key: str, *, message: str = "") -> None:
        self.profiler.stage_end(key, "done")
        self._inner.stage_done(key, message=message)

    def stage_fail(self, key: str, error: str) -> None:
        self.profiler.stage_end(key, "failed")
        self._inner.stage_fail(key, error)

    def finish(self, summary: dict | None = None) -> None:
        if summary:
            self.profiler.note(**{k: v for k, v in summary.items() if isinstance(v, (int, float))})
        self._inner.finish(summary)

    def wait_for_resume(self, *, message: str = "") -> None:
        t = time.perf_counter()
        try:
            self._inner.wait_for_resume(message=message)
        finally:
            self.profiler.add_pause(time.perf_counter() - t)


class GuardedProgress(PipelineProgress):
    def __init__(self, inner: PipelineProgress, guard: MemoryGuard):
        self._inner = inner
        self._guard = guard

    def __getattr__(self, name: str):
        return getattr(self._inner, name)

    @property
    def memory_guard(self) -> MemoryGuard:
        return self._guard

    def raise_if_cancelled(self) -> None:
        self._inner.raise_if_cancelled()
        self._guard.check()

    def stage_start(self, key: str, label: str, *, total: int = 0, message: str = "") -> None:
        self._guard.set_stage(key)
        self._inner.stage_start(key, label, total=total, message=message)

    def stage_advance(self, key: str, n: int = 1) -> None:
        self._inner.stage_advance(key, n)

    def stage_message(self, key: str, message: str) -> None:
        self._inner.stage_message(key, message)

    def stage_done(self, key: str, *, message: str = "") -> None:
        self._inner.stage_done(key, message=message)

    def stage_fail(self, key: str, error: str) -> None:
        self._inner.stage_fail(key, error)

    def finish(self, summary: dict | None = None) -> None:
        self._inner.finish(summary)

    def wait_for_resume(self, *, message: str = "") -> None:
        self._inner.wait_for_resume(message=message)


@contextmanager
def profile_run(
    *, project, kind: str, progress: PipelineProgress,
    release_models: bool, video_stem: str | None = None,
) -> Iterator[PipelineProgress]:
    guard = MemoryGuard()
    guard.start()
    try:
        if not profiling_enabled():
            yield GuardedProgress(progress, guard)
            return
        profiler = RunProfiler(kind=kind, project_root=project.root, video_stem=video_stem,
                               release_models=release_models)
        profiler.start()
        status = "ok"
        try:
            yield GuardedProgress(ProfilingProgress(progress, profiler), guard)
        except PipelineCancelled:
            status = "cancelled"
            raise
        except BaseException:
            status = "failed"
            raise
        finally:
            try:
                profiler.note(memory_guard=guard.summary())
                profiler.finish(status)
            except Exception as exc:  # noqa: BLE001
                logger.warning("profiling summary failed: %s: %s", type(exc).__name__, exc)
    finally:
        guard.stop()


def phase(progress: PipelineProgress, key: str):
    profiler = getattr(progress, "profiler", None)
    return profiler.phase(key) if isinstance(profiler, RunProfiler) else nullcontext()


def note(progress: PipelineProgress, **kv) -> None:
    profiler = getattr(progress, "profiler", None)
    if isinstance(profiler, RunProfiler):
        profiler.note(**kv)


def load_runs(path: Path) -> list[dict]:
    runs: list[dict] = []
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip().strip("\x00")
                if not line:
                    continue
                try:
                    runs.append(json.loads(line))
                except ValueError:
                    continue
    except FileNotFoundError:
        return []
    return runs


def select_session(runs: list[dict], *, last: int = 0) -> list[dict]:
    if not runs:
        return []
    session = runs[-1].get("session")
    picked = [r for r in runs if r.get("session") == session]
    return picked[-last:] if last > 0 else picked


def _weighted(rows: list[tuple[float, float | None]]) -> float | None:
    rows = [(w, v) for w, v in rows if v is not None]
    if not rows:
        return None
    total = sum(w for w, _ in rows)
    if total <= 0:
        return round(statistics.fmean(v for _, v in rows), 2)
    return round(sum(w * v for w, v in rows) / total, 2)


def session_summary(runs: list[dict]) -> dict:
    keys: list[str] = []
    for r in runs:
        for k in r.get("stages", {}):
            if k not in keys:
                keys.append(k)
    stages: dict[str, dict] = {}
    for k in keys:
        entries = [r["stages"][k] for r in runs if k in r.get("stages", {})]
        sec = sum(e["sec"] for e in entries)
        items = sum(e.get("items") or 0 for e in entries)
        row = {"sec": round(sec, 2), "items": items,
               "items_per_s": round(items / sec, 2) if items and sec > 0 else None}
        for metric in ("gpu_util_avg", "gpu_idle_frac", "cpu_sys_avg", "cpu_proc_cores_avg"):
            row[metric] = _weighted([(e["sec"], e.get(metric)) for e in entries])
        for metric in ("vram_peak_mb", "rss_peak_mb", "gpu_util_peak", "cpu_sys_peak",
                       "cpu_proc_cores_peak"):
            vals = [e[metric] for e in entries if e.get(metric) is not None]
            row[metric] = max(vals) if vals else None
        row["first_advance_s_avg"] = _avg(
            [e["first_advance_s"] for e in entries if e.get("first_advance_s") is not None])
        stages[k] = row
    totals = [r.get("total", {}) for r in runs]

    def peak(metric: str) -> float | None:
        vals = [t[metric] for t in totals if t.get(metric) is not None]
        return max(vals) if vals else None

    return {
        "runs": len(runs),
        "wall_s": round(sum(r.get("wall_s", 0.0) for r in runs), 2),
        "paused_s": round(sum(r.get("paused_s", 0.0) for r in runs), 2),
        "untracked_s": round(sum(r.get("untracked_s", 0.0) for r in runs), 2),
        "ref_init_s": round(sum(r.get("phases", {}).get("ref_init", {}).get("sec", 0.0)
                                for r in runs), 2),
        "models_released_runs": sum(1 for r in runs if r.get("release_models")),
        "vram_peak_mb": peak("vram_peak_mb"),
        "rss_peak_mb": peak("rss_peak_mb"),
        "stages": stages,
    }


def _bbox_iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def collect_predictions(project, video_stem: str) -> tuple[list[FrameRecord], list[FrameRecord]]:
    kept: dict[str, FrameRecord] = {}
    rejected: dict[str, FrameRecord] = {}
    for rec in MetadataLog(project.metadata_path).iter_records(video_stem=video_stem):
        (kept if rec.kept else rejected)[rec.filename] = rec
    kept_recs = [r for n, r in kept.items() if (project.kept_dir / f"{n}.png").is_file()]
    # low_quality crops are rejected predictions too (they only live in another folder)
    rejected_recs = [r for n, r in rejected.items()
                     if n not in kept and ((project.rejected_dir / f"{n}.png").is_file()
                                           or (project.low_quality_dir / f"{n}.png").is_file())]
    return kept_recs, rejected_recs


def export_golden_template(
    video_stem: str, kept: list[FrameRecord], rejected: list[FrameRecord],
    *, tolerance_frames: int = 24, min_iou: float = 0.3,
) -> dict:
    labels = [
        {"frame": r.frame_idx, "bbox": list(r.bbox), "character": r.character_slug,
         "predicted": r.character_slug}
        for r in sorted(kept, key=lambda r: (r.frame_idx, r.bbox))
    ]
    labels += [
        {"frame": r.frame_idx, "bbox": list(r.bbox), "character": None, "predicted": None}
        for r in sorted(rejected, key=lambda r: (r.frame_idx, r.bbox))
    ]
    return {"video_stem": video_stem, "tolerance_frames": tolerance_frames,
            "min_iou": min_iou, "labels": labels}


def evaluate_golden(
    golden: dict, kept: list[FrameRecord], rejected: list[FrameRecord],
) -> dict:
    tol = int(golden.get("tolerance_frames", 24))
    min_iou = float(golden.get("min_iou", 0.3))
    preds = [(r, r.character_slug) for r in kept] + [(r, None) for r in rejected]
    per: dict[str, dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    confusion: dict[str, int] = defaultdict(int)
    matched_preds: set[int] = set()
    counts = {"labels": 0, "correct": 0, "negatives": 0, "negatives_clean": 0}
    for lab in golden.get("labels", []):
        truth = lab.get("character")
        counts["labels"] += 1
        best, best_iou = None, 0.0
        for idx, (rec, _) in enumerate(preds):
            if abs(rec.frame_idx - int(lab["frame"])) > tol:
                continue
            iou = _bbox_iou(rec.bbox, lab["bbox"])
            if iou >= min_iou and iou > best_iou:
                best, best_iou = idx, iou
        pred_slug = None
        if best is not None:
            matched_preds.add(best)
            pred_slug = preds[best][1]
        if truth is None:
            counts["negatives"] += 1
            if pred_slug is None:
                counts["negatives_clean"] += 1
                counts["correct"] += 1
            else:
                per[pred_slug]["fp"] += 1
                confusion[f"none->{pred_slug}"] += 1
        elif pred_slug == truth:
            per[truth]["tp"] += 1
            counts["correct"] += 1
        else:
            per[truth]["fn"] += 1
            if pred_slug is not None:
                per[pred_slug]["fp"] += 1
            confusion[f"{truth}->{pred_slug or 'none'}"] += 1
    characters: dict[str, dict] = {}
    for slug, c in sorted(per.items()):
        p = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else None
        r = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else None
        if p is None or r is None:
            f1 = None
        else:
            f1 = 2 * p * r / (p + r) if p + r > 0 else 0.0
        characters[slug] = {**c, "precision": p, "recall": r, "f1": f1}
    f1s = [v["f1"] for v in characters.values() if v["f1"] is not None]
    return {
        "video_stem": golden.get("video_stem"),
        "labels": counts["labels"],
        "accuracy": round(counts["correct"] / counts["labels"], 4) if counts["labels"] else None,
        "negatives": counts["negatives"],
        "negatives_clean": counts["negatives_clean"],
        "macro_f1": round(statistics.fmean(f1s), 4) if f1s else None,
        "characters": characters,
        "confusion": dict(sorted(confusion.items())),
        "unlabeled_kept": sum(1 for i, (_, slug) in enumerate(preds)
                              if slug is not None and i not in matched_preds),
        # the kept crops no label covers, ready to be labeled (Fase 4.1: 2 of them, 4 tracklets
        # of ep01 were never labeled): look at `filename` in the UI, add a row per entry to
        # the golden file, `character` = the true slug or null
        "unlabeled_files": [
            {"filename": r.filename, "frame": r.frame_idx, "bbox": list(r.bbox),
             "predicted": slug}
            for i, (r, slug) in enumerate(preds)
            if slug is not None and i not in matched_preds],
        "kept": len(kept),
        "rejected": len(rejected),
    }

"""Process-level setup that makes neme-anima behave on native Windows.

Everything here is a no-op (or harmless) on Linux/macOS. Nothing imports the
heavy GPU stack: DLL directories are located with ``importlib.util.find_spec``
so CLI start-up stays fast.
"""

from __future__ import annotations

import faulthandler
import importlib.util
import logging
import mimetypes
import multiprocessing
import os
import sys
import threading
from pathlib import Path

_DONE = False
_log = logging.getLogger("neme_anima.gpu")


def configure_console() -> None:
    """Make stdout/stderr UTF-8 so non-ASCII names/tags can't crash a print.

    The legacy Windows console encoding (cp1252, cp932, ...) raises
    ``UnicodeEncodeError`` for characters such as ``✓`` or Japanese titles.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):
            pass


def _register_mimetypes() -> None:
    """Pin the MIME types the bundled web UI needs.

    Python's ``mimetypes`` consults the Windows registry, where tools such as
    editors or installers sometimes map ``.js`` to ``text/plain``. Browsers
    refuse to run ES-module scripts served with that type, which shows up as
    a blank page. Registering the types explicitly overrides the registry.
    """
    for mime, ext in (
        ("text/javascript", ".js"),
        ("text/javascript", ".mjs"),
        ("text/css", ".css"),
        ("application/json", ".json"),
        ("image/svg+xml", ".svg"),
        ("application/wasm", ".wasm"),
        ("font/woff2", ".woff2"),
        ("font/woff", ".woff"),
    ):
        mimetypes.add_type(mime, ext)


def _site_packages_dirs(package: str, *subdirs: str) -> list[Path]:
    spec = importlib.util.find_spec(package)
    if spec is None or not spec.submodule_search_locations:
        return []
    root = Path(next(iter(spec.submodule_search_locations)))
    return [root / sub for sub in subdirs if (root / sub).is_dir()]


_ARROW_STATE: dict = {"done": False, "error": None}


def ensure_pyarrow() -> Exception | None:
    """Import pyarrow once, early, from the main thread.

    pandas imports pyarrow lazily, the first time a parquet cache is written -
    which happens deep inside a worker thread *after* torch / cv2 / decord /
    onnxruntime have loaded their own copies of the MSVC and OpenMP runtimes.
    On Windows that order makes pyarrow's native module fail to load, and pandas
    reports it as "Unable to find a usable engine; tried using: 'pyarrow',
    'fastparquet'" even though pyarrow is installed. Importing it first (before
    any other native library) avoids the clash. The real exception is kept so
    ``neme-anima doctor`` can show it.
    """
    if _ARROW_STATE["done"]:
        return _ARROW_STATE["error"]
    _ARROW_STATE["done"] = True
    try:
        import pyarrow  # noqa: F401
        import pyarrow.parquet  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        _ARROW_STATE["error"] = exc
        _log.warning("pyarrow could not be imported: %s: %s", type(exc).__name__, exc)
    return _ARROW_STATE["error"]


_ORT_LOCK = threading.Lock()
_ORT_STATE: dict = {"done": False, "error": None, "providers": ()}


class OnnxRuntimeUnavailable(RuntimeError):
    """onnxruntime could not be imported; the message carries a diagnosis."""


def _vc_runtime_info() -> str:
    """Describe the VC++ runtime (registry version + the msvcp140.dll that is
    actually loaded in this process). An *old* msvcp140.dll found earlier in
    the DLL search path than System32 is the classic cause of
    "DLL initialization routine failed" for onnxruntime >= 1.18."""
    if sys.platform != "win32":
        return ""
    out = []
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\X64",
        ) as k:
            out.append(f"VC++ redist (registry): {winreg.QueryValueEx(k, 'Version')[0]}")
    except OSError:
        out.append("VC++ redist (registry): NOT FOUND")
    try:
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetModuleHandleW.restype = wintypes.HMODULE
        k32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
        for name in ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll"):
            h = k32.GetModuleHandleW(name)
            if h:
                buf = ctypes.create_unicode_buffer(1024)
                k32.GetModuleFileNameW(wintypes.HMODULE(h), buf, 1024)
                out.append(f"loaded {name}: {buf.value}")
    except Exception:  # noqa: BLE001
        pass
    return "\n".join(out)


def _onnxruntime_dists() -> list[str]:
    import importlib.metadata as md

    found = []
    for d in md.distributions():
        n = (d.metadata["Name"] or "").lower()
        if n.startswith("onnxruntime"):
            found.append(f"{n}=={d.version}")
    return sorted(set(found))


def _diagnose(exc: BaseException) -> str:
    dists = _onnxruntime_dists()
    lines = [f"onnxruntime failed to import: {type(exc).__name__}: {exc}", ""]
    lines.append("installed onnxruntime packages: " + (", ".join(dists) or "none"))
    gpu = [d for d in dists if d.startswith("onnxruntime-gpu")]
    cpu = [d for d in dists if d.startswith("onnxruntime==")]
    if gpu and cpu:
        lines.append(
            "-> CONFLICT: both 'onnxruntime' and 'onnxruntime-gpu' are installed; they overwrite "
            "each other's DLLs. Fix:  uv pip uninstall onnxruntime onnxruntime-gpu  then  "
            "uv sync --group gpu --reinstall-package onnxruntime-gpu"
        )
    vc = _vc_runtime_info()
    if vc:
        lines.append(vc)
        lines.append(
            "-> If the VC++ redist is older than 14.40 (or msvcp140.dll is loaded from a "
            "torch/python/other app folder), install the latest: "
            "winget install --id Microsoft.VCRedist.2015+.x64 -e   (then reboot)."
        )
    lines.append(
        "-> Run `uv run neme-anima doctor` for a full GPU/ONNX self-test. "
        "Do NOT let imgutils auto-install 'onnxruntime' (CPU) - it breaks the GPU build."
    )
    return "\n".join(lines)


def ensure_onnxruntime(*, raise_on_error: bool = True):
    """Import onnxruntime exactly once, in a safe order, and preload the CUDA DLLs.

    Why this exists: imgutils imports onnxruntime lazily, deep inside a worker
    thread, *after* torch/cv2/decord have loaded their own copies of the MSVC /
    OpenMP runtimes, and (before this change) with ``torch\\lib`` forced to the
    front of the DLL search path. On Windows that combination makes the
    onnxruntime pybind module fail with "DLL initialization routine failed",
    and imgutils then misreads it as "not installed" and tries to pip-install a
    CPU onnxruntime over the GPU one. We import it first, from the main thread,
    use ORT's official ``preload_dlls()`` instead of PATH hacking, and surface a
    real diagnosis if it still fails.
    """
    with _ORT_LOCK:
        if not _ORT_STATE["done"]:
            _ORT_STATE["done"] = True
            # CUDA 13 / cuDNN 9 wheels from pip (if present) must be findable
            # before ORT's provider DLL is loaded. Append-only, harmless if absent.
            _register_cuda_dll_dirs(include_torch=False)
            try:
                import onnxruntime as ort
            except Exception as exc:  # noqa: BLE001
                # One retry with the CUDA/cuDNN dirs appended (never prepended).
                _register_cuda_dll_dirs()
                try:
                    import onnxruntime as ort  # noqa: F811
                except Exception as exc2:  # noqa: BLE001
                    _ORT_STATE["error"] = OnnxRuntimeUnavailable(_diagnose(exc2 or exc))
                    ort = None
            if ort is not None:
                pre = getattr(ort, "preload_dlls", None)
                if callable(pre):
                    try:
                        pre()
                    except Exception:  # noqa: BLE001
                        pass
                try:
                    _ORT_STATE["providers"] = tuple(ort.get_available_providers())
                except Exception:  # noqa: BLE001
                    pass
                harden_onnxruntime()
        err = _ORT_STATE["error"]
    if err is not None and raise_on_error:
        raise err
    return _ORT_STATE["providers"]


# --------------------------------------------------------------------------
# GPU session hardening
# --------------------------------------------------------------------------

_HARDEN_LOCK = threading.Lock()
_HARDENED = False
_GPU_SEM: threading.BoundedSemaphore | None = None
#: Human-readable problems found while opening sessions (CPU fallback ...).
GPU_DEGRADED: list[str] = []


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


DEFAULT_GPU_MEM_GB = 6.0
GPU_SESSIONS_ESTIMATE = 4


def gpu_budget_gib() -> float:
    return GPU_SESSIONS_ESTIMATE * cuda_provider_options()["gpu_mem_limit"] / (1024 ** 3)


def batch_bucket(n: int, cap: int) -> int:
    if n <= 1 or n >= cap:
        return max(1, n)
    return min(cap, 1 << (n - 1).bit_length())


def pad_batch(batch, target: int):
    import numpy as np

    n = batch.shape[0]
    if n >= target:
        return batch
    out = np.zeros((target, *batch.shape[1:]), dtype=batch.dtype)
    out[:n] = batch
    return out


def ort_log_level() -> int:
    """ONNX Runtime log severity for our sessions: 0 verbose .. 3 error (default), 4 fatal."""
    try:
        return max(0, min(int(os.environ.get("NEME_ORT_LOG_LEVEL", "3")), 4))
    except ValueError:
        return 3


def gpu_concurrency() -> int:
    """How many threads may run an ONNX inference at the same moment.

    Many threads hammering one CUDA session buys little (the GPU serialises
    kernels anyway) but multiplies workspace/arena memory and driver pressure.
    ``NEME_GPU_CONCURRENCY`` overrides; ``NEME_SAFE_MODE=1`` forces 1.
    """
    if _env_flag("NEME_SAFE_MODE"):
        return 1
    try:
        v = int(os.environ.get("NEME_GPU_CONCURRENCY", "2"))
    except ValueError:
        v = 2
    return max(1, min(v, 8))


def cuda_provider_options() -> dict:
    """Conservative CUDA EP options (ORT defaults are tuned for throughput,
    not for a desktop that also drives the display).

    * ``arena_extend_strategy=kSameAsRequested``: the default
      ``kNextPowerOfTwo`` doubles allocations and can reserve far more VRAM
      than the model needs.
    * ``cudnn_conv_algo_search=HEURISTIC``: the default ``EXHAUSTIVE`` benchmarks
      every algorithm (with large workspaces) for each new input shape.
    * ``gpu_mem_limit``: hard cap PER SESSION (``NEME_GPU_MEM_GB``, default 6). Sessions
      add up (YOLO, CCIP feature, CCIP metric, WD14), so the sum must stay below VRAM.
    """
    try:
        gb = float(os.environ.get("NEME_GPU_MEM_GB", str(DEFAULT_GPU_MEM_GB)))
    except ValueError:
        gb = DEFAULT_GPU_MEM_GB
    return {
        "arena_extend_strategy": "kSameAsRequested",
        "cudnn_conv_algo_search": "HEURISTIC",
        "cudnn_conv_use_max_workspace": "0",
        "gpu_mem_limit": int(max(1.0, gb) * (1024 ** 3)),
    }


def apply_ort_thread_env(opts) -> None:
    """Optional ONNX Runtime CPU-thread limits for GPU sessions (off unless set).

    ``NEME_ORT_INTRA_THREADS=N`` caps the intra-op pool of every GPU session
    (ORT default: one thread per core, per session). ``NEME_ORT_NO_SPIN=1``
    stops idle pool threads from busy-waiting. Both only change CPU load, never
    results; leave them unset to keep v4 behaviour.
    """
    try:
        n = int(os.environ.get("NEME_ORT_INTRA_THREADS", "0"))
    except ValueError:
        n = 0
    if n > 0:
        opts.intra_op_num_threads = min(n, 64)
    if _env_flag("NEME_ORT_NO_SPIN"):
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")


class _GuardedSession:
    """Thin proxy over ``InferenceSession`` that bounds concurrent ``run`` calls."""

    def __init__(self, inner, sem: threading.BoundedSemaphore):
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_sem", sem)

    def run(self, *a, **kw):
        with self._sem:
            return self._inner.run(*a, **kw)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def _note_degraded(msg: str) -> None:
    GPU_DEGRADED.append(msg)
    _log.error(msg)
    try:  # visible even when no logging handler is configured
        print(f"[neme-anima] WARNING: {msg}", file=sys.stderr, flush=True)
    except Exception:  # noqa: BLE001
        pass


def harden_onnxruntime() -> bool:
    """Replace imgutils' session factory with a safer one (idempotent).

    imgutils opens every model with default CUDA options and silently appends
    the CPU provider, so a broken CUDA setup just makes everything 20x slower
    with no error. The replacement: applies :func:`cuda_provider_options`,
    bounds concurrent inference, and *reports* any CPU fallback
    (``NEME_REQUIRE_GPU=1`` turns it into an exception).
    Returns True if the patch is active.
    """
    global _HARDENED, _GPU_SEM
    with _HARDEN_LOCK:
        if _HARDENED:
            return True
        try:
            import onnxruntime as ort
            from imgutils.utils import onnxruntime as iu
        except Exception as exc:  # noqa: BLE001
            _log.warning("session hardening skipped (imgutils/onnxruntime missing): %s", exc)
            return False
        _GPU_SEM = threading.BoundedSemaphore(gpu_concurrency())
        sem = _GPU_SEM

        def _open(ckpt: str, provider: str, use_cpu: bool = True):
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.enable_mem_pattern = False
            # Batched WD14 prints "Expected shape from model of {1,N} does not match actual
            # {8,N}" (the exported graph declares batch 1) per call and tears the progress
            # bar apart. Results are correct; keep ORT to errors (NEME_ORT_LOG_LEVEL=2 to see warnings).
            opts.log_severity_level = ort_log_level()
            if provider == "CPUExecutionProvider":
                opts.intra_op_num_threads = min(os.cpu_count() or 4, 8)
                providers = [provider]
            else:
                apply_ort_thread_env(opts)
                cfg = cuda_provider_options() if provider == "CUDAExecutionProvider" else {}
                providers = [(provider, cfg)] if cfg else [provider]
                if use_cpu:
                    providers.append("CPUExecutionProvider")
            sess = ort.InferenceSession(ckpt, opts, providers=providers)
            active = sess.get_providers()
            if provider != "CPUExecutionProvider" and (not active or active[0] != provider):
                msg = (
                    f"{provider} was requested for {os.path.basename(str(ckpt))} but the session "
                    f"runs on {active}. Inference is falling back to the CPU (very slow). "
                    "Run `neme-anima doctor`; check the NVIDIA driver, CUDA/cuDNN DLLs and that "
                    "onnxruntime-gpu matches your CUDA version."
                )
                if _env_flag("NEME_REQUIRE_GPU"):
                    raise RuntimeError(msg)
                _note_degraded(msg)
            _log.info("model %s loaded with %s", ckpt, active)
            return _GuardedSession(sess, sem)

        iu._open_onnx_model = _open
        _HARDENED = True
        _log.info("onnx session hardening active (gpu_concurrency=%d)", gpu_concurrency())
        return True


# --------------------------------------------------------------------------
# Crash diagnostics
# --------------------------------------------------------------------------

_FAULT_FILE = None


def log_dir() -> Path:
    base = os.environ.get("NEME_STATE_DIR")
    d = (Path(base) if base else Path.home() / ".neme-anima") / "logs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def enable_crash_diagnostics() -> Path | None:
    """Write a native traceback (all threads) on access violations / aborts.

    A hard crash inside decord / onnxruntime / CUDA normally closes the console
    with nothing left behind. ``faulthandler`` records which Python frame was
    running, which is what is needed to tell a decoder crash from a GPU one.
    Also installs a rotating ``neme-anima.log`` file handler.
    """
    global _FAULT_FILE
    try:
        d = log_dir()
        if _FAULT_FILE is None:
            _FAULT_FILE = open(d / "faulthandler.log", "a", buffering=1, encoding="utf-8")  # noqa: SIM115
            _FAULT_FILE.write(f"\n--- session start pid={os.getpid()} ---\n")
            faulthandler.enable(file=_FAULT_FILE, all_threads=True)
        from logging.handlers import RotatingFileHandler

        root = logging.getLogger()
        if not any(getattr(h, "_neme", False) for h in root.handlers):
            h = RotatingFileHandler(d / "neme-anima.log", maxBytes=5_000_000, backupCount=3,
                                    encoding="utf-8")
            h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
            h._neme = True  # type: ignore[attr-defined]
            root.addHandler(h)
            if root.level in (logging.NOTSET, logging.WARNING):
                root.setLevel(logging.INFO)
        # The file handler above makes Python's "last resort" stderr handler go away, so
        # without this every logger.error()/logger.exception() (a crashed job, a failed
        # tracklet ...) would be written to the log file only and never reach the console.
        if not any(getattr(h, "_neme_console", False) for h in root.handlers):
            ch = logging.StreamHandler(sys.stderr)
            ch.setLevel(logging.WARNING)
            ch.setFormatter(logging.Formatter("%(levelname)s [%(name)s] %(message)s"))
            ch._neme_console = True  # type: ignore[attr-defined]
            root.addHandler(ch)
        return d
    except OSError as exc:
        print(f"[neme-anima] WARNING: crash diagnostics unavailable: {exc}", file=sys.stderr)
        return None


def _nvidia_pip_dll_dirs() -> list[Path]:
    """DLL folders of the ``nvidia-*`` pip wheels, for both layouts:

    * CUDA 12:  ``nvidia/<component>/bin``
    * CUDA 13:  ``nvidia/cu13/bin/x86_64`` (consolidated) + ``nvidia/cudnn/bin``
    """
    out: list[Path] = []
    try:
        nvidia = importlib.util.find_spec("nvidia")
    except (ImportError, ValueError):
        nvidia = None
    if nvidia is None or not nvidia.submodule_search_locations:
        return out
    for base in nvidia.submodule_search_locations:
        b = Path(base)
        for pattern in ("*/bin", "*/bin/x86_64"):
            out.extend(p for p in b.glob(pattern) if p.is_dir())
    return out


def _register_cuda_dll_dirs(*, include_torch: bool = True) -> None:
    """Make torch's / nvidia-pip's CUDA DLL folders loadable.

    Directories are *appended* to PATH (never prepended) so they cannot shadow
    the system VC++ runtime in System32.
    """
    if sys.platform != "win32":
        return
    dirs = _site_packages_dirs("torch", "lib") if include_torch else []
    dirs.extend(_nvidia_pip_dll_dirs())
    for d in dirs:
        try:
            os.add_dll_directory(str(d))
        except (OSError, AttributeError):
            pass
        if str(d) not in os.environ.get("PATH", ""):
            os.environ["PATH"] = os.environ.get("PATH", "") + os.pathsep + str(d)


def _apply_cpu_env() -> None:
    """Sane threading defaults for a 20-thread CPU: our own thread pools do the
    parallel work, so the math libraries must not each spawn 20 threads too."""
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, "4")
    os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def configure_runtime() -> None:
    """Idempotent process setup; called once from ``neme_anima.__init__``."""
    global _DONE
    if _DONE:
        return
    _DONE = True
    _register_mimetypes()
    _apply_cpu_env()
    if sys.platform == "win32":
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        os.environ.setdefault("PYTHONUTF8", "1")
        # Child worker processes (scene detection) must stay light: no ORT.
        if multiprocessing.parent_process() is None:
            ensure_pyarrow()  # must come before any other native library
            ensure_onnxruntime(raise_on_error=False)

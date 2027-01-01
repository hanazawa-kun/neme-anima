"""Filesystem helpers that behave the same on Windows and POSIX.

Windows differs from POSIX in ways that bite a long-running local server:

* A file that any process (or thread) holds open cannot be replaced, renamed
  or deleted — the call raises ``PermissionError`` (WinError 5 / 32) instead
  of succeeding. Antivirus scanners and the Explorer thumbnailer briefly hold
  freshly written files, and our own HTTP handlers hold images while they
  stream them. The helpers below retry for a short while before giving up.
* ``Path.write_text`` without ``encoding`` uses the ANSI code page
  (cp1252, cp932, ...), which corrupts or rejects non-ASCII tags and
  Japanese file names. Everything we write is UTF-8.
* Text mode translates ``"\\n"`` to ``"\\r\\n"``. Sidecar ``.txt`` files are
  written with a plain ``"\\n"`` so a dataset is byte-identical on any OS.
"""

from __future__ import annotations

import os
import shutil
import stat
import sys
import time
from pathlib import Path

IS_WINDOWS = sys.platform == "win32"

# Total worst-case wait is ~1.5 s: 0.01 + 0.02 + 0.04 + ... (capped).
_RETRIES = 9
_FIRST_DELAY = 0.01
_MAX_DELAY = 0.4

# Names Windows refuses as a file/directory name regardless of extension.
_WINDOWS_RESERVED = frozenset(
    {"con", "prn", "aux", "nul"}
    | {f"com{i}" for i in range(1, 10)}
    | {f"lpt{i}" for i in range(1, 10)}
)


def is_windows_reserved_name(name: str) -> bool:
    """True if ``name`` (ignoring any extension) is a reserved DOS device."""
    return name.split(".", 1)[0].strip().lower() in _WINDOWS_RESERVED


_INVALID_FILENAME_CHARS = set('<>:"/\\|?*') | {chr(i) for i in range(32)}


def safe_filename(name: str, *, default: str = "file") -> str:
    """Return a file name that every OS accepts.

    Uploaded names come from the browser and may carry path components,
    characters Windows forbids (``< > : " / \\ | ? *``), trailing dots/spaces
    or a reserved DOS device name (``con``, ``nul``, ``com1`` ...). Writing
    such a name raises a confusing ``OSError`` (or, for ``con.png``, silently
    targets a device) on Windows, so we normalise instead of failing late.
    """
    base = (name or "").replace("\\", "/").rsplit("/", 1)[-1]
    base = "".join("_" if c in _INVALID_FILENAME_CHARS else c for c in base)
    base = base.strip().rstrip(". ")
    if not base or base in {".", ".."}:
        base = default
    if is_windows_reserved_name(base):
        base = f"_{base}"
    # Keep well under the 255-char component limit, preserving the extension.
    if len(base) > 120:
        stem, dot, ext = base.rpartition(".")
        base = (stem[:100] + dot + ext[:10]) if dot else base[:120]
    return base


def _retry(op, *, retries: int = _RETRIES):
    delay = _FIRST_DELAY
    for attempt in range(retries):
        try:
            return op()
        except PermissionError:
            # POSIX only raises this for real permission problems; retrying is
            # harmless there but pointless, so only wait on Windows.
            if not IS_WINDOWS or attempt == retries - 1:
                raise
            time.sleep(delay)
            delay = min(delay * 2, _MAX_DELAY)


def atomic_replace(src: Path | str, dst: Path | str) -> None:
    """``os.replace`` that tolerates a briefly locked destination on Windows."""
    _retry(lambda: os.replace(src, dst))


def write_text_atomic(path: Path, text: str, *, newline: str = "\n") -> None:
    """Write UTF-8 text to ``path`` via a temp file + atomic replace."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline=newline)
    try:
        atomic_replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def safe_unlink(path: Path | str, *, missing_ok: bool = True) -> None:
    """``Path.unlink`` that retries while Windows still has the file open."""
    p = Path(path)
    try:
        _retry(p.unlink)
    except FileNotFoundError:
        if not missing_ok:
            raise


def _clear_readonly_and_retry(func, path, exc_info) -> None:  # noqa: ANN001
    # Windows refuses to delete read-only files (e.g. files copied off a
    # read-only share or Git objects). Clear the bit and try once more.
    try:
        os.chmod(path, stat.S_IWRITE)
        _retry(lambda: func(path))
    except FileNotFoundError:
        pass


def rmtree(path: Path | str, *, ignore_errors: bool = False) -> None:
    """``shutil.rmtree`` that copes with read-only and briefly locked files."""
    if ignore_errors:
        shutil.rmtree(path, ignore_errors=True)
        # ignore_errors silently leaves locked files behind on Windows; one
        # more pass with the retrying handler cleans up what is left.
        if Path(path).exists():
            try:
                _rmtree_onexc(path)
            except OSError:
                pass
        return
    _rmtree_onexc(path)


def _rmtree_onexc(path: Path | str) -> None:
    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=lambda f, p, e: _clear_readonly_and_retry(f, p, e))
    else:  # pragma: no cover - exercised on Python 3.11
        shutil.rmtree(path, onerror=_clear_readonly_and_retry)


def code_root() -> Path | None:
    """The source checkout this program runs from (folder holding ``pyproject.toml`` and
    ``src/neme_anima``), or ``None`` for an installed package."""
    root = Path(__file__).resolve().parents[2]
    if (root / "pyproject.toml").is_file() and (root / "src" / "neme_anima").is_dir():
        return root
    return None


def inside_code_tree(path: Path | str) -> bool:
    """True when ``path`` lies inside the program's own folder.

    A project there is wiped by "download the new version and replace the folder" and
    ends up in the source tree (Fase 4.1 temuan 6). ``NEME_ALLOW_PROJECT_IN_CODE=1`` opts out.
    """
    root = code_root()
    if root is None or os.environ.get("NEME_ALLOW_PROJECT_IN_CODE", "").strip() in {"1", "true"}:
        return False
    try:
        Path(os.path.abspath(path)).resolve().relative_to(root)
    except ValueError:
        return False
    return True


IN_CODE_TREE_HELP = (
    "that folder is inside the program's own folder, so replacing or re-installing the program "
    "can destroy the project. Put projects elsewhere (for example D:\\neme-projects\\<name>), or "
    "set NEME_ALLOW_PROJECT_IN_CODE=1 to allow it"
)

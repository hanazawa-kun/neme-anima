"""Move a project folder and keep ``project.json`` pointing at the right files.

``project.json`` stores absolute paths (sources, reference images, the source folder), so a
plain folder move breaks every video and reference that lived inside the project. The index
(``database/project.sqlite``), caches and features use project-relative paths and survive.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from neme_anima.fsutil import write_text_atomic


class RelocateError(RuntimeError):
    pass


@dataclass(frozen=True)
class MoveResult:
    dest: Path
    copied: bool        # True: different volume, the original folder was left in place
    rewritten: int      # absolute paths in project.json that were re-pointed


def _remap(value: str, old: str, new: str) -> str | None:
    norm = os.path.normpath(value)
    a, o = os.path.normcase(norm), os.path.normcase(os.path.normpath(old))
    if a == o:
        return new
    if a.startswith(o + os.sep):
        return os.path.join(new, norm[len(o) + 1:])
    return None


def rewrite_paths(data: dict, old_root: str, new_root: str) -> int:
    """Re-point every absolute path under ``old_root`` in a parsed project.json (in place)."""
    count = 0

    def fix(holder, key):
        nonlocal count
        v = holder[key]
        if isinstance(v, str):
            m = _remap(v, old_root, new_root)
            if m is not None:
                holder[key] = m
                count += 1

    if data.get("source_root"):
        fix(data, "source_root")
    for src in data.get("sources", []):
        fix(src, "path")
        excluded = src.get("excluded_refs") or {}
        for lst in (excluded.values() if isinstance(excluded, dict) else [excluded]):
            for i in range(len(lst)):
                fix(lst, i)
    for ch in data.get("characters", []):
        for ref in ch.get("refs", []):
            fix(ref, "path")
    for ref in data.get("refs", []):  # legacy single-character shape
        fix(ref, "path")
    return count


def move_project(src: Path, dest: Path) -> MoveResult:
    src, dest = Path(src).resolve(), Path(os.path.abspath(dest))
    if not (src / "project.json").is_file():
        raise RelocateError(f"{src} is not a project folder (no project.json)")
    if dest.exists():
        raise RelocateError(f"{dest} already exists; pick a folder that does not")
    try:
        dest.resolve().relative_to(src)
    except ValueError:
        pass
    else:
        raise RelocateError("the destination is inside the project itself")
    dest.parent.mkdir(parents=True, exist_ok=True)
    copied = False
    try:
        os.rename(src, dest)  # same volume: instant, keeps hardlinks (discovered/)
    except PermissionError as exc:
        raise RelocateError(
            f"Windows refused to move {src} ({exc}); close the UI, Explorer windows and "
            "anything else using the folder, then retry") from exc
    except OSError:
        copied = True  # another volume: copy, never delete the original automatically
        try:
            shutil.copytree(src, dest, symlinks=True)
        except BaseException:
            shutil.rmtree(dest, ignore_errors=True)
            raise
    pj = dest / "project.json"
    data = json.loads(pj.read_text(encoding="utf-8"))
    n = rewrite_paths(data, str(src), str(dest))
    write_text_atomic(pj, json.dumps(data, indent=2))
    return MoveResult(dest=dest, copied=copied, rewritten=n)

"""Run a multi-video CLI extraction in a child process and survive hard crashes.

A native crash (decoder, ONNX Runtime, CUDA driver) kills the process without any
Python traceback. The parent here notices, says which video and which exit code,
retries that video once with one GPU inference at a time, then skips it.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Callable
from pathlib import Path

CTRL_C_CODES = {130, -2, 0xC000013A, -1073741510}
MAX_ATTEMPTS = 2


def enabled() -> bool:
    return os.environ.get("NEME_SUPERVISE", "1").strip().lower() not in {"0", "false", "no", "off"}


def write_state(path: Path, **state) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state), encoding="utf-8")
    os.replace(tmp, path)


def _read_state(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _spawn(cmd: list[str], env: dict) -> int:
    proc = subprocess.Popen(cmd, env=env)
    try:
        return proc.wait()
    except KeyboardInterrupt:
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        return 130


def describe_exit(code: int) -> str:
    return f"{code} (0x{code & 0xFFFFFFFF:08X})"


def run_supervised(
    command: list[str], indices: list[int], names: dict[int, str], say: Callable[[str], None],
    *, spawn: Callable[[list[str], dict], int] = _spawn,
) -> int:
    """``command`` is completed with ``--indices`` and ``--state``. Returns the exit code."""
    remaining = list(indices)
    attempts: Counter = Counter()
    skipped: list[int] = []
    env = dict(os.environ)
    with tempfile.TemporaryDirectory(prefix="neme-run-") as tmp:
        state_path = Path(tmp) / "state.json"
        while remaining:
            state_path.unlink(missing_ok=True)
            code = spawn(
                [*command, "--indices", ",".join(map(str, remaining)),
                 "--state", str(state_path)], env)
            state = _read_state(state_path)
            if code in CTRL_C_CODES:
                return 130
            if state.get("clean"):
                if code == 0:
                    break
                return code
            done = set(state.get("done", []))
            current = state.get("current")
            remaining = [i for i in remaining if i not in done]
            say(f"CRASH: the extraction process died without a Python error, "
                f"exit code {describe_exit(code)}")
            if current is None:
                if not done:
                    say("it died before starting any video; not retrying")
                    return code or 1
                continue
            attempts[current] += 1
            name = names.get(current, str(current))
            if attempts[current] < MAX_ATTEMPTS:
                say(f"retrying {name} once with NEME_GPU_CONCURRENCY=1")
                env["NEME_GPU_CONCURRENCY"] = "1"
            else:
                say(f"{name} crashed {MAX_ATTEMPTS} times; skipping it")
                skipped.append(current)
                remaining.remove(current)
    if skipped:
        say("NOT extracted: " + ", ".join(names.get(i, str(i)) for i in skipped))
        return 4
    return 0


def child_command(*args: str) -> list[str]:
    return [sys.executable, "-m", "neme_anima.cli", *args]

"""Windows-compatibility behaviour, exercised on any OS.

Real Windows quirks (locked files, reserved names, ANSI code pages) are
simulated by patching, so these run in the normal Linux CI as well as on
a native Windows runner.
"""

from __future__ import annotations

import mimetypes
import os
from pathlib import Path

import pytest

from neme_anima import _winenv, fsutil
from neme_anima.server import video_ops
from neme_anima.server.paths import normalize_input_path
from neme_anima.storage.project import Project, _slugify_character_name

# ---- fsutil ---------------------------------------------------------------

def test_atomic_replace_retries_while_destination_is_locked(tmp_path: Path, monkeypatch):
    src, dst = tmp_path / "a.tmp", tmp_path / "a.json"
    src.write_text("new", encoding="utf-8")
    dst.write_text("old", encoding="utf-8")

    real_replace = os.replace
    calls = {"n": 0}

    def flaky(a, b):
        calls["n"] += 1
        if calls["n"] < 3:
            raise PermissionError(32, "The process cannot access the file")
        return real_replace(a, b)

    monkeypatch.setattr(fsutil, "IS_WINDOWS", True)
    monkeypatch.setattr(fsutil.time, "sleep", lambda s: None)
    monkeypatch.setattr(fsutil.os, "replace", flaky)

    fsutil.atomic_replace(src, dst)

    assert calls["n"] == 3
    assert dst.read_text(encoding="utf-8") == "new"


def test_atomic_replace_gives_up_after_retries(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(fsutil, "IS_WINDOWS", True)
    monkeypatch.setattr(fsutil.time, "sleep", lambda s: None)
    monkeypatch.setattr(
        fsutil.os, "replace",
        lambda a, b: (_ for _ in ()).throw(PermissionError("locked")),
    )
    with pytest.raises(PermissionError):
        fsutil.atomic_replace(tmp_path / "x", tmp_path / "y")


def test_permission_error_is_not_retried_off_windows(tmp_path: Path, monkeypatch):
    calls = {"n": 0}

    def denied(a, b):
        calls["n"] += 1
        raise PermissionError("really denied")

    monkeypatch.setattr(fsutil, "IS_WINDOWS", False)
    monkeypatch.setattr(fsutil.os, "replace", denied)
    with pytest.raises(PermissionError):
        fsutil.atomic_replace(tmp_path / "x", tmp_path / "y")
    assert calls["n"] == 1


def test_safe_unlink_tolerates_missing_and_retries_locked(tmp_path: Path, monkeypatch):
    fsutil.safe_unlink(tmp_path / "nope.png")  # missing_ok by default

    target = tmp_path / "frame.png"
    target.write_bytes(b"x")
    real_unlink = Path.unlink
    calls = {"n": 0}

    def flaky(self, *a, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise PermissionError(32, "in use")
        return real_unlink(self, *a, **kw)

    monkeypatch.setattr(fsutil, "IS_WINDOWS", True)
    monkeypatch.setattr(fsutil.time, "sleep", lambda s: None)
    monkeypatch.setattr(Path, "unlink", flaky)
    fsutil.safe_unlink(target)
    assert not target.exists()


def test_rmtree_removes_readonly_files(tmp_path: Path):
    d = tmp_path / "proj"
    d.mkdir()
    f = d / "ro.txt"
    f.write_text("x", encoding="utf-8")
    f.chmod(0o444)
    fsutil.rmtree(d)
    assert not d.exists()


def test_write_text_atomic_is_utf8_and_lf_only(tmp_path: Path):
    p = tmp_path / "project.json"
    fsutil.write_text_atomic(p, "名前\nline2\n")
    raw = p.read_bytes()
    assert raw == "名前\nline2\n".encode()
    assert b"\r" not in raw
    assert not (tmp_path / "project.json.tmp").exists()


@pytest.mark.parametrize("name", ["con", "CON", "nul", "com1", "LPT9", "aux.txt"])
def test_reserved_names_detected(name):
    assert fsutil.is_windows_reserved_name(name)


@pytest.mark.parametrize("name", ["console", "mio", "com10", "default", ""])
def test_ordinary_names_not_reserved(name):
    assert not fsutil.is_windows_reserved_name(name)


def test_reserved_character_slug_is_made_safe():
    assert _slugify_character_name("CON") == "con-character"
    assert _slugify_character_name("Nul") == "nul-character"
    assert _slugify_character_name("Mio") == "mio"


# ---- sidecar newline / encoding ------------------------------------------

def test_sidecar_written_with_lf_and_utf8(tmp_path: Path):
    from neme_anima.storage.sidecar import update_sidecar

    txt = tmp_path / "ep01__a.txt"
    txt.write_text("1girl\n", encoding="utf-8")
    update_sidecar(txt, tags="1girl, 日本語")
    raw = txt.read_bytes()
    assert b"\r" not in raw
    assert "日本語".encode() in raw


def test_project_json_round_trips_non_ascii_name(tmp_path: Path):
    p = Project.create(tmp_path / "p", name="めぐみん")
    reloaded = Project.load(p.root)
    assert reloaded.name == "めぐみん"
    assert b"\r" not in (p.root / "project.json").read_bytes()


def test_legacy_training_block_is_ignored_and_dropped(tmp_path: Path):
    p = Project.create(tmp_path / "p", name="x")
    data = (p.root / "project.json").read_text(encoding="utf-8")
    import json

    obj = json.loads(data)
    obj["training"] = {"rank": 64}
    obj["characters"][0]["training"] = {"rank": 64}
    obj["characters"][0]["multiply"] = 2.0
    (p.root / "project.json").write_text(json.dumps(obj), encoding="utf-8")

    loaded = Project.load(p.root)
    loaded.save()
    saved = json.loads((p.root / "project.json").read_text(encoding="utf-8"))
    assert "training" not in saved
    assert "training" not in saved["characters"][0]
    assert "multiply" not in saved["characters"][0]


# ---- paths ----------------------------------------------------------------

def test_normalize_strips_quotes_and_handles_drive_letters():
    p = normalize_input_path('"C:\\Users\\me\\ep 01.mkv"')
    assert p.name == "ep 01.mkv"
    assert str(p).startswith(("C:", "/mnt/c"))


def test_normalize_file_uri_with_drive():
    p = normalize_input_path("file:///D:/anime/ep%2001.mkv")
    assert p.name == "ep 01.mkv"


def test_normalize_unc_path_on_windows(monkeypatch):
    monkeypatch.setattr("neme_anima.server.paths.sys.platform", "win32")
    p = normalize_input_path("\\\\nas\\anime\\ep01.mkv")
    assert str(p) == "\\\\nas\\anime\\ep01.mkv"


# ---- ffmpeg discovery -----------------------------------------------------

def test_ffmpeg_exe_honours_override_dir(tmp_path: Path, monkeypatch):
    exe_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    exe = tmp_path / exe_name
    exe.write_text("#!/bin/sh\n", encoding="utf-8")
    exe.chmod(0o755)
    monkeypatch.setenv("NEME_FFMPEG_DIR", str(tmp_path))
    assert video_ops.ffmpeg_exe("ffmpeg") == str(exe)


def test_ffmpeg_exe_returns_none_when_absent(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("NEME_FFMPEG_DIR", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(video_ops, "_IS_WINDOWS", False)
    assert video_ops.ffmpeg_exe("ffmpeg") is None


def test_ffmpeg_missing_message_mentions_winget():
    assert "winget install Gyan.FFmpeg" in video_ops.FFMPEG_MISSING_HELP


# ---- runtime bootstrap ----------------------------------------------------

def test_js_mime_type_is_pinned_over_registry(monkeypatch):
    # Simulate a Windows registry that maps .js to text/plain.
    mimetypes.add_type("text/plain", ".js")
    _winenv._register_mimetypes()
    assert mimetypes.guess_type("index-abc.js")[0] == "text/javascript"


def test_configure_console_survives_streams_without_reconfigure(monkeypatch):
    class Dumb:
        pass

    monkeypatch.setattr(_winenv.sys, "stdout", Dumb())
    monkeypatch.setattr(_winenv.sys, "stderr", Dumb())
    _winenv.configure_console()  # must not raise

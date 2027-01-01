import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "install_and_run.ps1"


def _code_lines():
    text = SCRIPT.read_text(encoding="ascii")
    text = re.sub(r"<#.*?#>", "", text, flags=re.S)
    return [ln for ln in text.splitlines() if not ln.lstrip().startswith("#")]


def _function(name):
    match = re.search(rf"^function {name}\b.*?^}}", SCRIPT.read_text(encoding="ascii"),
                      flags=re.S | re.M)
    assert match, f"{name} is missing"
    return match.group(0)


def test_stderr_is_only_redirected_inside_invoke_quiet():
    outside = "\n".join(_code_lines()).replace(
        "\n".join(ln for ln in _function("Invoke-Quiet").splitlines()), "")
    assert re.findall(r"^.*(?:2>|\*>).*$", outside, flags=re.M) == []


def test_every_uv_pip_command_names_the_project_python():
    calls = [ln for ln in _code_lines()
             if re.search(r"&\s*uv pip\b|'pip',\s*'(list|install|uninstall)'", ln)]
    assert calls
    assert [ln for ln in calls if "$VenvPython" not in ln] == []


@pytest.mark.skipif(os.name != "nt" or shutil.which("powershell") is None,
                    reason="needs Windows PowerShell")
@pytest.mark.parametrize("has_venv", [False, True])
def test_package_listing_survives_stderr_output(tmp_path, has_venv):
    (tmp_path / "uv.cmd").write_text(
        "@echo off\necho Using Python 3.12.9 environment at: x 1>&2\necho onnxruntime-gpu==1.0\n")
    python = tmp_path / "python.exe"
    if has_venv:
        python.write_text("")
    harness = tmp_path / "harness.ps1"
    harness.write_text("\n".join([
        "$ErrorActionPreference = 'Stop'",
        "Set-StrictMode -Version 2.0",
        f"$VenvPython = '{python}'",
        _function("Invoke-Quiet"),
        _function("Get-VenvPackages"),
        'Write-Output "[$(Get-VenvPackages)]"',
    ]), encoding="utf-8-sig")
    env = {**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}"}
    res = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(harness)],
        capture_output=True, text=True, env=env, timeout=60)
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == ("[onnxruntime-gpu==1.0]" if has_venv else "[]")

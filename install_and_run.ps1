<#
.SYNOPSIS
  Neme-Anima one-click installer for native Windows 11 (64-bit). No WSL needed.

.DESCRIPTION
  1. checks the OS / GPU driver / long-path setting
  2. installs missing tools with winget: Visual C++ runtime, uv, Node.js LTS, ffmpeg
  3. installs the Python dependencies (uv sync --group gpu)
  4. builds the web UI
  5. downloads the danbooru tag list (tag autocomplete)
  6. starts the server

  Safe to re-run: anything already in place is skipped. Re-run it after
  "git pull" to update dependencies and rebuild the UI.

.PARAMETER NoLaunch
  Install everything but do not start the UI at the end.

.PARAMETER SkipTags
  Skip the danbooru tag-list download.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File .\install_and_run.ps1
#>
[CmdletBinding()]
param(
    [switch]$NoLaunch,
    [switch]$SkipTags
)

# NOTE: keep this file ASCII-only. Windows PowerShell 5.1 reads a BOM-less file
# as the ANSI code page, so any non-ASCII character can break parsing.

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version 2.0

# Child processes (uv, python, npm) and our own console output speak UTF-8.
$env:PYTHONUTF8 = '1'
try {
    [Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
    $OutputEncoding = [System.Text.UTF8Encoding]::new($false)
} catch { }

# ----- output helpers -------------------------------------------------------

function Write-Step([string]$Text) { Write-Host ""; Write-Host "==> $Text" -ForegroundColor Cyan }
function Write-Info([string]$Text) { Write-Host "    $Text" }
function Write-Ok([string]$Text)   { Write-Host "    [OK] $Text" -ForegroundColor Green }
function Write-Warn2([string]$Text){ Write-Host "    [!]  $Text" -ForegroundColor Yellow }
function Stop-Install([string]$Text) {
    Write-Host ""
    Write-Host "Error: $Text" -ForegroundColor Red
    exit 1
}

function Test-Command([string]$Name) {
    return [bool](Get-Command $Name -ErrorAction SilentlyContinue)
}

# Re-read PATH from the registry so tools installed a moment ago by winget
# are visible without opening a new terminal.
function Update-SessionPath {
    $machine = [Environment]::GetEnvironmentVariable('Path', 'Machine')
    $user    = [Environment]::GetEnvironmentVariable('Path', 'User')
    $extra   = @(
        (Join-Path $HOME '.local\bin'),
        (Join-Path $HOME '.cargo\bin')
    ) -join ';'
    $env:Path = "$machine;$user;$extra"
}

# Run a native command and fail loudly on a non-zero exit code.
function Invoke-Native([string]$Exe, [string[]]$Arguments) {
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "'$Exe $($Arguments -join ' ')' failed with exit code $LASTEXITCODE"
    }
}

# NOTE: never redirect a native command's stderr (2>$null, 2>&1) outside this function. With
# $ErrorActionPreference='Stop', Windows PowerShell 5.1 turns the first redirected stderr line
# into a terminating NativeCommandError, even when the command succeeds.
function Invoke-Quiet([string]$Exe, [string[]]$Arguments) {
    $ErrorActionPreference = 'Continue'
    & $Exe @Arguments 2>$null
}

# Packages of the project's .venv, one 'name==version' per line; empty before the first sync.
# Always pass --python: without a .venv, uv would list some other Python on this PC.
function Get-VenvPackages {
    if (-not (Test-Path $VenvPython)) { return '' }
    return (Invoke-Quiet 'uv' @('pip', 'list', '--format', 'freeze', '--python', $VenvPython)) -join "`n"
}

# winget exit codes that mean "nothing to do" rather than failure.
$WingetOkCodes = @(0, -1978335189, -1978335135)

function Install-WithWinget([string]$Id, [string]$Label) {
    if (-not (Test-Command 'winget')) {
        Stop-Install ("winget was not found, so $Label cannot be installed automatically.`n" +
            "   Update 'App Installer' from the Microsoft Store (it provides winget) and re-run,`n" +
            "   or install $Label manually.")
    }
    Write-Info "installing $Label via winget (a UAC prompt may appear)..."
    & winget install --id $Id -e --silent --accept-package-agreements --accept-source-agreements
    if ($WingetOkCodes -notcontains $LASTEXITCODE) {
        Stop-Install "winget failed to install $Label (exit code $LASTEXITCODE)."
    }
    Update-SessionPath
}

# ----- preconditions --------------------------------------------------------

$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot
$VenvPython = Join-Path $RepoRoot '.venv\Scripts\python.exe'

if (-not (Test-Path 'pyproject.toml') -or -not (Select-String -Path 'pyproject.toml' -Pattern '^name = "neme-anima"' -Quiet)) {
    Stop-Install 'this script must live at the root of the neme-anima repo.'
}

Write-Host "Neme-Anima installer (Windows)" -ForegroundColor Cyan
Write-Info "repo: $RepoRoot"

Write-Step '1/7  Checking Windows and hardware'

if (-not [Environment]::Is64BitOperatingSystem) {
    Stop-Install 'a 64-bit version of Windows is required.'
}
if ($env:OS -ne 'Windows_NT') {
    Stop-Install 'this installer is for native Windows. On Linux/macOS use: uv sync --group gpu'
}
$build = [Environment]::OSVersion.Version.Build
Write-Ok "Windows build $build, 64-bit"

if ($RepoRoot.Length -gt 80) {
    Write-Warn2 "the repo path is long ($($RepoRoot.Length) characters). Python packages such as torch have deep folders;"
    Write-Warn2 'consider moving the repo to something short like C:\neme-anima if installation fails with path errors.'
}
try {
    $longPaths = (Get-ItemProperty -Path 'HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem' -Name LongPathsEnabled -ErrorAction Stop).LongPathsEnabled
    if ($longPaths -ne 1) {
        Write-Warn2 'Windows long-path support is off. If "uv sync" fails with "path too long", enable it (admin PowerShell):'
        Write-Warn2 "  New-ItemProperty -Path 'HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem' -Name LongPathsEnabled -Value 1 -PropertyType DWORD -Force"
    }
} catch { }

# NVIDIA driver: the pinned PyTorch / ONNX Runtime builds use CUDA 13, which
# needs driver 580 or newer (RTX 50-series / Blackwell such as the RTX 5090 is
# fully supported).
if (Test-Command 'nvidia-smi') {
    try {
        $gpuLine = (& nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | Select-Object -First 1)
        Write-Ok "GPU: $gpuLine"
        $parts = $gpuLine -split ','
        if ($parts.Count -ge 2) {
            $driver = [version]($parts[1].Trim())
            $minDriver = [version]'580.0'
            if ($driver -lt $minDriver) {
                Write-Warn2 "NVIDIA driver $driver is older than $minDriver (needed for CUDA 13 / RTX 50-series). Update it from nvidia.com/drivers."
            }
        }
    } catch {
        Write-Warn2 'could not read the GPU / driver version from nvidia-smi (continuing).'
    }
} else {
    Write-Warn2 'nvidia-smi not found: no NVIDIA driver detected. Extraction needs an NVIDIA GPU for reasonable speed.'
}

# ----- 2. Visual C++ runtime -----------------------------------------------

Write-Step '2/7  Checking the Visual C++ runtime (needed by PyTorch / ONNX Runtime)'
$vcKey = 'HKLM:\SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64'
$hasVc = $false
try {
    $vc = Get-ItemProperty -Path $vcKey -ErrorAction Stop
    # onnxruntime 1.2x needs a recent runtime; an old msvcp140.dll gives
    # "DLL initialization routine failed". Require 14.40+.
    $hasVc = ($vc.Installed -eq 1) -and ($vc.Major -gt 14 -or ($vc.Major -eq 14 -and $vc.Minor -ge 40))
    if (-not $hasVc) { Write-Warn2 "VC++ runtime $($vc.Version) is too old for onnxruntime - updating" }
} catch { }
if ($hasVc) {
    Write-Ok 'Visual C++ 2015-2022 x64 runtime present and recent'
} else {
    Install-WithWinget 'Microsoft.VCRedist.2015+.x64' 'Visual C++ Redistributable (x64)'
    Write-Ok 'Visual C++ runtime installed/updated (reboot if onnxruntime still fails to load)'
}

# ----- 3. uv ----------------------------------------------------------------

Write-Step '3/7  Checking for uv (Python package manager)'
Update-SessionPath
if (-not (Test-Command 'uv')) {
    Write-Info 'installing uv...'
    if (Test-Command 'winget') {
        & winget install --id astral-sh.uv -e --silent --accept-package-agreements --accept-source-agreements
        Update-SessionPath
    }
    if (-not (Test-Command 'uv')) {
        Write-Info 'falling back to the official installer script...'
        Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression
        Update-SessionPath
    }
}
if (-not (Test-Command 'uv')) {
    Stop-Install 'uv install failed. See https://docs.astral.sh/uv/getting-started/installation/'
}
Write-Ok ("uv " + ((& uv --version) -replace '^uv\s+', ''))

# ----- 4. ffmpeg + Node.js --------------------------------------------------

Write-Step '4/7  Checking for ffmpeg and Node.js'

if ((Test-Command 'ffmpeg') -and (Test-Command 'ffprobe')) {
    Write-Ok 'ffmpeg / ffprobe present'
} else {
    Install-WithWinget 'Gyan.FFmpeg' 'ffmpeg'
    if ((Test-Command 'ffmpeg') -and (Test-Command 'ffprobe')) {
        Write-Ok 'ffmpeg installed'
    } else {
        # Not fatal: neme-anima also looks in the winget install folders itself.
        Write-Warn2 'ffmpeg was installed but is not on PATH in this window yet; neme-anima will still find it.'
    }
}

$needNode = $true
if ((Test-Command 'node') -and (Test-Command 'npm')) {
    $nodeMajor = [int](((& node -v) -replace '^v', '') -split '\.')[0]
    if ($nodeMajor -ge 18) { $needNode = $false } else { Write-Warn2 "found node $(& node -v) - too old; need v18 or newer" }
}
if ($needNode) {
    Install-WithWinget 'OpenJS.NodeJS.LTS' 'Node.js LTS'
}
if (-not (Test-Command 'node') -or -not (Test-Command 'npm')) {
    Stop-Install 'Node.js is not available. Install Node 20+ from https://nodejs.org, open a new terminal and re-run.'
}
Write-Ok "node $(& node -v) / npm $(& npm.cmd -v)"

# ----- 5. python deps -------------------------------------------------------

Write-Step '5/7  Installing Python dependencies (uv sync --group gpu)'
Write-Info 'this downloads PyTorch with CUDA 13 wheels - the first run can take several minutes...'
# Hardlinks across drives are unsupported on Windows; copy quietly instead of warning.
$env:UV_LINK_MODE = 'copy'

# 'uv sync' is exact: it removes packages that are not in the selected groups. Remember
# whether the CUDA runtime wheels (group cuda-libs) were needed so a re-run keeps them.
$CudaMarker = Join-Path $RepoRoot '.venv\cuda-libs.marker'
function Sync-Deps([bool]$WithCudaLibs) {
    $args2 = @('sync', '--group', 'gpu')
    if ($WithCudaLibs) { $args2 += @('--group', 'cuda-libs') }
    Invoke-Native 'uv' $args2
}
# An install made before Fase 6 has both opencv-python and opencv-contrib-python. When uv sync
# removes the plain wheel it deletes files of the shared 'cv2' package too, so remember it and
# re-install the contrib wheel afterwards (step below).
$preFreeze = Get-VenvPackages
$hadPlainOpenCv = [bool]($preFreeze -match '(?m)^opencv-(python|python-headless)==')
Sync-Deps (Test-Path $CudaMarker)
Write-Ok 'Python dependencies installed'

# imgutils pip-installs the CPU 'onnxruntime' when it thinks ORT is missing; the
# CPU and GPU builds overwrite each other's DLLs. Remove the CPU one if present.
$ortList = Get-VenvPackages
if (($ortList -match '(?m)^onnxruntime==') -and ($ortList -match '(?m)^onnxruntime-gpu==')) {
    Write-Warn2 'both onnxruntime and onnxruntime-gpu found - reinstalling the GPU build only'
    & uv pip uninstall --python $VenvPython onnxruntime onnxruntime-gpu
    $g = @('--group', 'gpu')
    if (Test-Path $CudaMarker) { $g += @('--group', 'cuda-libs') }
    Invoke-Native 'uv' (@('sync') + $g + @('--reinstall-package', 'onnxruntime-gpu'))
}

# opencv-python and opencv-contrib-python are both pulled in by dependencies and both
# own the 'cv2' package; whichever installs last wins. Re-install the contrib build
# (a superset of the plain one) last so cv2 is always one consistent copy.
$freeze = Get-VenvPackages
if ((($freeze -match '(?m)^opencv-(python|python-headless)==') -or $hadPlainOpenCv) -and ($freeze -match '(?m)^opencv-contrib-python==([^\s]+)')) {
    $cvVer = $Matches[1]
    Write-Info "making cv2 consistent (opencv-contrib-python $cvVer)..."
    Invoke-Quiet 'uv' @('pip', 'install', '--python', $VenvPython, '--reinstall', '--no-deps', "opencv-contrib-python==$cvVer") | Out-Null
    $cvRc = $LASTEXITCODE
    if ($cvRc -ne 0) { Write-Warn2 'could not re-install opencv-contrib-python (continuing)' }
}

# Self-test. Exit codes of 'neme-anima doctor': 0 ok, 2 core package broken (pyarrow,
# numpy ...), 3 GPU / ONNX Runtime problem. Apply the matching repair and test again.
& uv run --no-sync neme-anima doctor
$doctorRc = $LASTEXITCODE
if ($doctorRc -eq 2) {
    Write-Warn2 'a core package is broken - reinstalling pyarrow and numpy, then re-testing...'
    $groups = @('--group', 'gpu')
    if (Test-Path $CudaMarker) { $groups += @('--group', 'cuda-libs') }
    Invoke-Native 'uv' (@('sync') + $groups + @('--reinstall-package', 'pyarrow', '--reinstall-package', 'numpy'))
    & uv run --no-sync neme-anima doctor
    $doctorRc = $LASTEXITCODE
}
if ($doctorRc -eq 3) {
    Write-Warn2 'GPU / ONNX Runtime problem - installing the CUDA 13 / cuDNN runtime wheels, then re-testing...'
    Invoke-Native 'uv' @('sync', '--group', 'gpu', '--group', 'cuda-libs')
    New-Item -ItemType File -Force -Path $CudaMarker | Out-Null
    & uv run --no-sync neme-anima doctor
    $doctorRc = $LASTEXITCODE
}
if ($doctorRc -eq 0) {
    Write-Ok 'self-test passed'
} else {
    Write-Warn2 "self-test still failing (code $doctorRc) - read the diagnosis above. Common causes: NVIDIA driver older"
    Write-Warn2 'than 580, or an old Visual C++ runtime (reboot after the update). The UI will still start.'
}

# ----- 6. frontend ----------------------------------------------------------

Write-Step '6/7  Building the web UI'
Push-Location (Join-Path $RepoRoot 'frontend')
try {
    # npm.cmd (not npm.ps1) so a restrictive PowerShell execution policy can't block it.
    $nodeModules = Join-Path (Get-Location) 'node_modules'
    $needInstall = (-not (Test-Path $nodeModules)) -or `
        ((Get-Item 'package.json').LastWriteTime -gt (Get-Item $nodeModules).LastWriteTime) -or `
        ((Get-Item 'package-lock.json').LastWriteTime -gt (Get-Item $nodeModules).LastWriteTime)
    if ($needInstall) {
        Write-Info 'running npm ci...'
        Invoke-Native 'npm.cmd' @('ci', '--no-audit', '--no-fund')
    } else {
        Write-Info 'node_modules up to date'
    }
    Write-Info 'running npm run build...'
    Invoke-Native 'npm.cmd' @('run', 'build')
} finally {
    Pop-Location
}
Write-Ok 'web UI built into src\neme_anima\server\static'

# ----- 7. tag list + launch -------------------------------------------------

Write-Step '7/7  Danbooru tag list (tag autocomplete) and launch'
if ($SkipTags) {
    Write-Warn2 '-SkipTags set - skipping the tag-list download'
} else {
    & uv run --no-sync neme-anima tags fetch
    if ($LASTEXITCODE -eq 0) {
        Write-Ok 'tag list ready'
    } else {
        Write-Warn2 "tag-list download failed - autocomplete stays off until you run 'uv run neme-anima tags fetch'"
    }
}

if ($NoLaunch) {
    Write-Info 'install complete (-NoLaunch). To start later, run start.bat or: uv run --no-sync neme-anima ui'
    exit 0
}
Write-Info 'starting the UI (press Ctrl+C to stop)...'
& uv run --no-sync neme-anima ui
exit $LASTEXITCODE

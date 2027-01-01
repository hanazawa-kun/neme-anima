@echo off
rem Self-test: checks pyarrow/parquet, ONNX Runtime GPU, PyTorch CUDA and a real GPU inference.
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
uv run --no-sync neme-anima doctor
pause

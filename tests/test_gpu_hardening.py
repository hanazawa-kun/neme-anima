"""ONNX session hardening: provider options, bounded concurrency, loud CPU fallback."""

from __future__ import annotations

import sys
import threading
import time
import types

import pytest

from neme_anima import _winenv


class _FakeSession:
    def __init__(self, ckpt, opts, providers):
        self.providers_requested = providers
        self.active = _FakeSession.active_override or [
            p[0] if isinstance(p, tuple) else p for p in providers
        ]
        self.running = 0
        self.peak = 0
        self._lock = threading.Lock()

    active_override = None

    def get_providers(self):
        return self.active

    def run(self, *a, **k):
        with self._lock:
            self.running += 1
            self.peak = max(self.peak, self.running)
        time.sleep(0.02)
        with self._lock:
            self.running -= 1
        return [1]


@pytest.fixture
def fake_ort(monkeypatch):
    ort = types.ModuleType("onnxruntime")
    ort.SessionOptions = lambda: types.SimpleNamespace(graph_optimization_level=None,
                                                       intra_op_num_threads=None)
    ort.GraphOptimizationLevel = types.SimpleNamespace(ORT_ENABLE_ALL=99)
    ort.InferenceSession = _FakeSession
    iu = types.ModuleType("imgutils.utils.onnxruntime")
    iu._open_onnx_model = lambda *a, **k: None
    pkg = types.ModuleType("imgutils"); utils = types.ModuleType("imgutils.utils")
    utils.onnxruntime = iu
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    monkeypatch.setitem(sys.modules, "imgutils", pkg)
    monkeypatch.setitem(sys.modules, "imgutils.utils", utils)
    monkeypatch.setitem(sys.modules, "imgutils.utils.onnxruntime", iu)
    monkeypatch.setattr(_winenv, "_HARDENED", False)
    monkeypatch.setattr(_winenv, "GPU_DEGRADED", [])
    _FakeSession.active_override = None
    return iu


def test_cuda_gets_conservative_options(fake_ort, monkeypatch):
    monkeypatch.setenv("NEME_GPU_MEM_GB", "10")
    assert _winenv.harden_onnxruntime()
    s = fake_ort._open_onnx_model("m.onnx", "CUDAExecutionProvider")
    name, cfg = s._inner.providers_requested[0]
    assert name == "CUDAExecutionProvider"
    assert cfg["arena_extend_strategy"] == "kSameAsRequested"
    assert cfg["cudnn_conv_algo_search"] == "HEURISTIC"
    assert cfg["gpu_mem_limit"] == 10 * 1024 ** 3


def test_inference_concurrency_is_bounded(fake_ort, monkeypatch):
    monkeypatch.setenv("NEME_GPU_CONCURRENCY", "2")
    _winenv.harden_onnxruntime()
    s = fake_ort._open_onnx_model("m.onnx", "CUDAExecutionProvider")
    ts = [threading.Thread(target=s.run, args=(None, {})) for _ in range(12)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert s._inner.peak <= 2


def test_safe_mode_serialises(fake_ort, monkeypatch):
    monkeypatch.setenv("NEME_SAFE_MODE", "1")
    assert _winenv.gpu_concurrency() == 1


def test_cpu_fallback_is_reported_not_silent(fake_ort, capsys):
    _winenv.harden_onnxruntime()
    _FakeSession.active_override = ["CPUExecutionProvider"]
    fake_ort._open_onnx_model("wd14.onnx", "CUDAExecutionProvider")
    assert _winenv.GPU_DEGRADED and "falling back to the CPU" in _winenv.GPU_DEGRADED[0]
    assert "WARNING" in capsys.readouterr().err


def test_require_gpu_raises(fake_ort, monkeypatch):
    monkeypatch.setenv("NEME_REQUIRE_GPU", "1")
    _winenv.harden_onnxruntime()
    _FakeSession.active_override = ["CPUExecutionProvider"]
    with pytest.raises(RuntimeError, match="falling back to the CPU"):
        fake_ort._open_onnx_model("wd14.onnx", "CUDAExecutionProvider")

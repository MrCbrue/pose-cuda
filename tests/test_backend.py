"""Tests for NVIDIA CUDA / TensorRT backend discovery, session config, and diagnostics."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from pose_cuda import backend as bk
from pose_cuda.backend import (
    GpuDevice,
    create_inference_session,
    diagnose_environment,
    is_directml_available,
    list_cuda_devices,
    list_directml_devices,
    preload_cuda_libraries,
    select_best_device,
)


def test_list_cuda_devices_parses_multi_gpu_nvidia_smi() -> None:
    fake_proc = MagicMock()
    fake_proc.returncode = 0
    fake_proc.stdout = (
        "0, NVIDIA GeForce RTX 3060, 12288, 8.6, 566.03\n"
        "1, NVIDIA GeForce RTX 4090, 24564, 8.9, 566.03\n"
    )
    with patch.object(bk, "_find_nvidia_smi", return_value="/usr/bin/nvidia-smi"), patch.object(
        bk.subprocess, "run", return_value=fake_proc
    ):
        gpus = list_cuda_devices()
    assert len(gpus) == 2
    assert gpus[0].name == "NVIDIA GeForce RTX 3060"
    assert gpus[0].vram_mb == 12288
    assert gpus[0].compute_capability == "8.6"
    assert gpus[0].driver_version == "566.03"
    assert "SM 8.6" in gpus[0].display_label

    best = select_best_device(gpus, backend_hint="cuda")
    assert best is not None
    assert best.device_id == 1
    assert best.name == "NVIDIA GeForce RTX 4090"

    explicit = select_best_device(gpus, preferred_id=0, backend_hint="cuda")
    assert explicit is not None
    assert explicit.device_id == 0


def test_list_cuda_devices_handles_missing_nvidia_smi() -> None:
    with patch.object(bk, "_find_nvidia_smi", return_value=None):
        assert list_cuda_devices() == []


def test_select_best_device_skips_software_adapter() -> None:
    mock_devices = [
        GpuDevice(0, "Intel UHD Graphics", "Intel", 128, "directml", is_software=False),
        GpuDevice(1, "NVIDIA GeForce RTX 4070", "NVIDIA", 12288, "cuda", compute_capability="8.9"),
        GpuDevice(2, "Microsoft Basic Render Driver", "Microsoft", 0, "directml", is_software=True),
    ]
    best = select_best_device(mock_devices)
    assert best is not None
    assert best.device_id == 1
    assert not best.is_software


def test_preload_cuda_libraries_safe() -> None:
    preload_cuda_libraries()


def test_create_cuda_session_options_and_provider_order(tmp_path: Path) -> None:
    dummy_model = tmp_path / "dummy.onnx"
    dummy_model.write_bytes(b"fake-onnx")

    captured: dict[str, object] = {}

    class _FakeSession:
        def __init__(self, path: str, sess_options: object, providers: list[object]) -> None:
            captured["path"] = path
            captured["sess_options"] = sess_options
            captured["providers"] = providers

        def get_providers(self) -> list[str]:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]

    mock_gpus = [GpuDevice(0, "NVIDIA GeForce RTX 4070", "NVIDIA", 12288, "cuda", "8.9", "566.03")]
    with patch.object(bk.ort, "get_available_providers", return_value=["CUDAExecutionProvider", "CPUExecutionProvider"]), \
         patch.object(bk, "list_cuda_devices", return_value=mock_gpus), \
         patch.object(bk.ort, "InferenceSession", _FakeSession):
        _sess, info = create_inference_session(
            dummy_model,
            device_id=0,
            cudnn_algo_search="EXHAUSTIVE",
        )

    assert info.using_gpu is True
    assert info.using_cuda is True
    assert info.using_tensorrt is False
    assert info.backend == "cuda"
    assert info.device_name == "NVIDIA GeForce RTX 4070"
    assert info.provider_label == "CUDA: NVIDIA GeForce RTX 4070"
    assert captured["sess_options"].enable_mem_pattern is True  # type: ignore[attr-defined]
    providers = captured["providers"]
    assert isinstance(providers, list)
    assert providers[0][0] == "CUDAExecutionProvider"
    assert providers[0][1]["device_id"] == 0
    assert providers[0][1]["cudnn_conv_algo_search"] == "EXHAUSTIVE"
    assert providers[0][1]["arena_extend_strategy"] == "kSameAsRequested"
    assert providers[-1] == "CPUExecutionProvider"


def test_create_tensorrt_fp16_session_with_cache(tmp_path: Path) -> None:
    dummy_model = tmp_path / "dummy.onnx"
    dummy_model.write_bytes(b"fake-onnx")
    trt_cache = tmp_path / "trt_cache"

    captured: dict[str, object] = {}

    class _FakeSession:
        def __init__(self, path: str, sess_options: object, providers: list[object]) -> None:
            captured["providers"] = providers

        def get_providers(self) -> list[str]:
            return ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]

    mock_gpus = [GpuDevice(0, "Tesla T4", "NVIDIA", 15360, "cuda", "7.5", "550.54")]
    with patch.object(
        bk.ort,
        "get_available_providers",
        return_value=["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
    ), patch.object(bk, "list_cuda_devices", return_value=mock_gpus), patch.object(
        bk.ort, "InferenceSession", _FakeSession
    ):
        _sess, info = create_inference_session(
            dummy_model,
            use_tensorrt=True,
            trt_fp16=True,
            trt_cache_dir=trt_cache,
        )

    assert trt_cache.is_dir()
    assert info.using_tensorrt is True
    assert info.using_cuda is True
    assert info.backend == "tensorrt"
    assert info.provider_label == "TensorRT: Tesla T4"
    providers = captured["providers"]
    assert isinstance(providers, list)
    assert providers[0][0] == "TensorrtExecutionProvider"
    assert providers[0][1]["trt_fp16_enable"] is True
    assert providers[0][1]["trt_engine_cache_enable"] is True
    assert providers[1][0] == "CUDAExecutionProvider"
    assert providers[2] == "CPUExecutionProvider"


def test_cuda_graph_failure_retries_standard_cuda(tmp_path: Path) -> None:
    dummy_model = tmp_path / "dummy.onnx"
    dummy_model.write_bytes(b"fake-onnx")
    attempts: list[bool] = []

    class _RetryingSession:
        def __init__(self, path: str, sess_options: object, providers: list[object]) -> None:
            cuda_opts = providers[0][1]  # type: ignore[index]
            has_graph = bool(cuda_opts.get("enable_cuda_graph", False))
            attempts.append(has_graph)
            if has_graph:
                raise RuntimeError("CUDA Graph unsupported on mock op")

        def get_providers(self) -> list[str]:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]

    with patch.object(bk.ort, "get_available_providers", return_value=["CUDAExecutionProvider", "CPUExecutionProvider"]), \
         patch.object(bk, "list_cuda_devices", return_value=[]), \
         patch.object(bk.ort, "InferenceSession", _RetryingSession):
        _sess, info = create_inference_session(dummy_model, enable_cuda_graph=True)

    assert attempts == [True, False]
    assert info.using_cuda is True


def test_invalid_backend_raises_value_error(tmp_path: Path) -> None:
    dummy_model = tmp_path / "dummy.onnx"
    dummy_model.write_bytes(b"fake-onnx")
    with pytest.raises(ValueError, match="Invalid backend"):
        create_inference_session(dummy_model, backend="rocm")


def test_diagnose_environment_warns_on_missing_cuda_ep_and_conflicts() -> None:
    mock_gpus = [GpuDevice(0, "NVIDIA GeForce RTX 4080", "NVIDIA", 16384, "cuda", "8.9", "566.03")]
    with patch.object(bk.ort, "get_available_providers", return_value=["CPUExecutionProvider"]), \
         patch.object(bk, "list_cuda_devices", return_value=mock_gpus), \
         patch.object(bk, "_installed_ort_packages", return_value=["onnxruntime==1.24.4", "onnxruntime-gpu==1.24.4"]):
        diag = diagnose_environment()

    assert diag["cuda_ready"] is False
    assert len(diag["cuda_devices"]) == 1
    assert any("Multiple ONNX Runtime packages" in w for w in diag["warnings"])
    assert any("CUDAExecutionProvider is not active" in w for w in diag["warnings"])


def test_dxgi_directml_enumeration_when_available() -> None:
    if sys.platform != "win32" or not is_directml_available():
        return
    devices = list_directml_devices(include_software=False)
    assert all(not d.is_software for d in devices)

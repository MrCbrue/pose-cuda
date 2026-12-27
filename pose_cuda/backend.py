"""GPU discovery and ONNX Runtime session builder for NVIDIA CUDA / TensorRT.

Primary execution targets NVIDIA GPUs on Windows and Linux via ONNX Runtime:
  1. TensorRT EP (opt-in FP16 Tensor Cores with on-disk engine cache)
  2. CUDA EP (default NVIDIA GPU backend with automatic CUDA/cuDNN DLL preloading)
  3. DirectML EP (optional local fallback on Windows AMD/Intel GPUs)
  4. CPU EP (universal fallback or explicit `--cpu`)
"""

from __future__ import annotations

import ctypes
import importlib.metadata
import logging
import os
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import onnxruntime as ort

logger = logging.getLogger(__name__)

_DLLS_PRELOADED = False
DEFAULT_TRT_CACHE_DIR = Path(__file__).resolve().parent.parent / "trt_cache"

_DXGI_VENDOR_MAP: dict[int, str] = {
    0x1002: "AMD",
    0x1022: "AMD",
    0x10DE: "NVIDIA",
    0x8086: "Intel",
    0x1414: "Microsoft",
    0x5143: "Qualcomm",
}
_DXGI_ADAPTER_FLAG_SOFTWARE = 0x2
_DXGI_ERROR_NOT_FOUND = 0x887A0002

VALID_BACKENDS = ("auto", "cuda", "tensorrt", "directml", "cpu")
VALID_CUDNN_ALGOS = ("HEURISTIC", "EXHAUSTIVE", "DEFAULT")


@dataclass(frozen=True)
class GpuDevice:
    """Represents a GPU adapter discovered via nvidia-smi (CUDA) or DXGI (DirectML)."""

    device_id: int
    name: str
    vendor: str
    vram_mb: int
    backend: str  # "cuda" | "directml"
    compute_capability: str = ""
    driver_version: str = ""
    is_software: bool = False

    @property
    def display_label(self) -> str:
        if self.backend == "cuda":
            parts = [f"{self.vram_mb} MB VRAM"] if self.vram_mb > 0 else []
            if self.compute_capability:
                parts.append(f"SM {self.compute_capability}")
            suffix = f" ({', '.join(parts)})" if parts else ""
            return f"[{self.device_id}] {self.name}{suffix}"
        kind = "Software" if self.is_software else f"{self.vram_mb} MB VRAM"
        return f"[{self.device_id}] {self.name} ({self.vendor}, {kind})"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SessionInfo:
    """Metadata describing the active ONNX Runtime execution provider and device."""

    requested_provider: str
    active_providers: list[str]
    backend: str  # "tensorrt" | "cuda" | "directml" | "cpu"
    using_gpu: bool
    using_cuda: bool
    using_tensorrt: bool
    using_directml: bool
    device_id: int | None
    device_name: str
    ort_version: str

    @property
    def provider_label(self) -> str:
        if self.using_tensorrt:
            return f"TensorRT: {self.device_name}"
        if self.using_cuda:
            return f"CUDA: {self.device_name}"
        if self.using_directml:
            return f"DirectML: {self.device_name}"
        return "CPU"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def preload_cuda_libraries() -> bool:
    """Preload pip-installed NVIDIA CUDA / cuDNN shared libraries for ONNX Runtime 1.21+.

    Calling this before querying providers or creating a session resolves common
    Windows/Linux DLL discovery failures (e.g. LoadLibrary error 126) when using
    `onnxruntime-gpu[cuda,cudnn]` without a system-wide CUDA Toolkit installation.
    """
    global _DLLS_PRELOADED
    if _DLLS_PRELOADED:
        return True
    _DLLS_PRELOADED = True

    preload_fn = getattr(ort, "preload_dlls", None)
    if not callable(preload_fn):
        return False
    try:
        preload_fn(cuda=True, cudnn=True)
        return True
    except TypeError:
        try:
            preload_fn()
            return True
        except Exception as exc:
            logger.debug("onnxruntime.preload_dlls() failed: %s", exc)
            return False
    except Exception as exc:
        logger.debug("onnxruntime.preload_dlls(cuda=True, cudnn=True) skipped: %s", exc)
        return False


def _find_nvidia_smi() -> str | None:
    found = shutil.which("nvidia-smi")
    if found:
        return found
    if sys.platform == "win32":
        candidates = (
            Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe",
            Path(r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"),
        )
        for path in candidates:
            if path.is_file():
                return str(path)
    return None


def list_cuda_devices() -> list[GpuDevice]:
    """Query installed NVIDIA GPUs via `nvidia-smi` on Windows or Linux."""
    nvidia_smi = _find_nvidia_smi()
    if not nvidia_smi:
        return []

    cmd = [
        nvidia_smi,
        "--query-gpu=index,name,memory.total,compute_cap,driver_version",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0:
            return []
    except Exception as exc:
        logger.debug("nvidia-smi query failed: %s", exc)
        return []

    devices: list[GpuDevice] = []
    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            idx = int(parts[0])
            name = parts[1]
            vram_mb = int(float(parts[2])) if parts[2] not in ("", "N/A", "[N/A]") else 0
            cc = parts[3] if len(parts) > 3 and parts[3] not in ("N/A", "[N/A]") else ""
            drv = parts[4] if len(parts) > 4 and parts[4] not in ("N/A", "[N/A]") else ""
            devices.append(
                GpuDevice(
                    device_id=idx,
                    name=name,
                    vendor="NVIDIA",
                    vram_mb=vram_mb,
                    backend="cuda",
                    compute_capability=cc,
                    driver_version=drv,
                    is_software=False,
                )
            )
        except ValueError:
            continue
    return devices


# --- Windows DXGI enumeration for optional DirectML local fallback ---


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_uint32),
        ("Data2", ctypes.c_uint16),
        ("Data3", ctypes.c_uint16),
        ("Data4", ctypes.c_ubyte * 8),
    ]


class _LUID(ctypes.Structure):
    _fields_ = [
        ("LowPart", ctypes.c_uint32),
        ("HighPart", ctypes.c_int32),
    ]


class _DXGI_ADAPTER_DESC1(ctypes.Structure):
    _fields_ = [
        ("Description", ctypes.c_wchar * 128),
        ("VendorId", ctypes.c_uint32),
        ("DeviceId", ctypes.c_uint32),
        ("SubSysId", ctypes.c_uint32),
        ("Revision", ctypes.c_uint32),
        ("DedicatedVideoMemory", ctypes.c_size_t),
        ("DedicatedSystemMemory", ctypes.c_size_t),
        ("SharedSystemMemory", ctypes.c_size_t),
        ("AdapterLuid", _LUID),
        ("Flags", ctypes.c_uint32),
    ]


_IID_IDXGIFACTORY1 = _GUID(
    0x770AAE78,
    0xF26F,
    0x4DBA,
    (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87),
)


def _com_vtable_fn(obj_ptr: ctypes.c_void_p, index: int, restype: Any, *argtypes: Any) -> Any:
    vtable_ptr = ctypes.cast(obj_ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    fn_addr = vtable_ptr[index]
    prototype = ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)
    return prototype(fn_addr)


def list_directml_devices(include_software: bool = False) -> list[GpuDevice]:
    """Enumerate Windows DXGI adapters in DirectML device_id order."""
    if sys.platform != "win32":
        return []

    devices: list[GpuDevice] = []
    factory = ctypes.c_void_p()
    try:
        dxgi = ctypes.windll.dxgi
        create_factory = dxgi.CreateDXGIFactory1
        create_factory.argtypes = [ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)]
        create_factory.restype = ctypes.c_uint32

        hr = create_factory(ctypes.byref(_IID_IDXGIFACTORY1), ctypes.byref(factory))
        if hr != 0 or not factory.value:
            return []

        enum_adapters1 = _com_vtable_fn(
            factory, 12, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)
        )
        release_factory = _com_vtable_fn(factory, 2, ctypes.c_uint32)

        try:
            for index in range(64):
                adapter = ctypes.c_void_p()
                hr = enum_adapters1(factory, index, ctypes.byref(adapter))
                if hr == _DXGI_ERROR_NOT_FOUND or hr != 0 or not adapter.value:
                    break
                try:
                    get_desc1 = _com_vtable_fn(
                        adapter, 10, ctypes.c_uint32, ctypes.POINTER(_DXGI_ADAPTER_DESC1)
                    )
                    desc = _DXGI_ADAPTER_DESC1()
                    if get_desc1(adapter, ctypes.byref(desc)) == 0:
                        is_sw = bool(desc.Flags & _DXGI_ADAPTER_FLAG_SOFTWARE)
                        if not (is_sw and not include_software):
                            vendor = _DXGI_VENDOR_MAP.get(
                                desc.VendorId, f"Unknown (0x{desc.VendorId:04X})"
                            )
                            devices.append(
                                GpuDevice(
                                    device_id=index,
                                    name=desc.Description.strip(),
                                    vendor=vendor,
                                    vram_mb=int(desc.DedicatedVideoMemory // (1024 * 1024)),
                                    backend="directml",
                                    is_software=is_sw,
                                )
                            )
                finally:
                    release_adapter = _com_vtable_fn(adapter, 2, ctypes.c_uint32)
                    release_adapter(adapter)
        finally:
            release_factory(factory)
    except Exception as exc:  # pragma: no cover - defensive fallback
        logger.debug("DXGI adapter enumeration failed: %s", exc)
    return devices


def is_cuda_available() -> bool:
    """Return True if ONNX Runtime exposes CUDAExecutionProvider."""
    preload_cuda_libraries()
    return "CUDAExecutionProvider" in ort.get_available_providers()


def is_tensorrt_available() -> bool:
    """Return True if ONNX Runtime exposes TensorrtExecutionProvider."""
    preload_cuda_libraries()
    return "TensorrtExecutionProvider" in ort.get_available_providers()


def is_directml_available() -> bool:
    """Return True if ONNX Runtime exposes DmlExecutionProvider."""
    return "DmlExecutionProvider" in ort.get_available_providers()


def list_gpu_devices(include_software: bool = False) -> list[GpuDevice]:
    """List available GPUs matching the active ONNX Runtime acceleration backend."""
    cuda_gpus = list_cuda_devices()
    if cuda_gpus and (is_cuda_available() or is_tensorrt_available() or not is_directml_available()):
        return cuda_gpus
    if is_directml_available():
        return list_directml_devices(include_software=include_software)
    return cuda_gpus


def select_best_device(
    devices: list[GpuDevice] | None = None,
    preferred_id: int | None = None,
    backend_hint: str = "cuda",
) -> GpuDevice | None:
    """Pick the requested GPU index or the highest-VRAM hardware GPU."""
    adapters = list_gpu_devices() if devices is None else devices
    if preferred_id is not None:
        for dev in adapters:
            if dev.device_id == preferred_id:
                return dev
        label = "CUDA GPU" if backend_hint in ("cuda", "tensorrt") else "DirectML GPU"
        return GpuDevice(
            device_id=preferred_id,
            name=f"{label} {preferred_id}",
            vendor="NVIDIA" if backend_hint in ("cuda", "tensorrt") else "Unknown",
            vram_mb=0,
            backend="cuda" if backend_hint in ("cuda", "tensorrt") else "directml",
            is_software=False,
        )

    hardware = [d for d in adapters if not d.is_software]
    if not hardware:
        return adapters[0] if adapters else None

    def _cc_value(cc: str) -> float:
        try:
            return float(cc)
        except ValueError:
            return 0.0

    return max(
        hardware,
        key=lambda d: (d.vram_mb, _cc_value(d.compute_capability), -d.device_id),
    )


def _installed_ort_packages() -> list[str]:
    """Return all installed `onnxruntime*` distribution names to spot conflicts."""
    found: list[str] = []
    for pkg in ("onnxruntime", "onnxruntime-gpu", "onnxruntime-directml"):
        try:
            ver = importlib.metadata.version(pkg)
            found.append(f"{pkg}=={ver}")
        except importlib.metadata.PackageNotFoundError:
            continue
    return found


def diagnose_environment() -> dict[str, Any]:
    """Inspect ONNX Runtime providers, NVIDIA GPUs, and common installation issues."""
    preload_cuda_libraries()
    providers = list(ort.get_available_providers())
    cuda_devices = list_cuda_devices()
    dml_devices = list_directml_devices(include_software=True) if sys.platform == "win32" else []
    ort_pkgs = _installed_ort_packages()

    warnings: list[str] = []
    if len(ort_pkgs) > 1:
        warnings.append(
            f"Multiple ONNX Runtime packages detected ({', '.join(ort_pkgs)}). "
            "Uninstall all of them and install only `onnxruntime-gpu[cuda,cudnn]` to avoid DLL conflicts."
        )
    if cuda_devices and "CUDAExecutionProvider" not in providers:
        warnings.append(
            "NVIDIA GPU detected via nvidia-smi, but CUDAExecutionProvider is not active in ONNX Runtime. "
            "Install `onnxruntime-gpu[cuda,cudnn]` (and uninstall plain `onnxruntime` / `onnxruntime-directml`)."
        )

    return {
        "onnxruntime_version": ort.__version__,
        "installed_ort_packages": ort_pkgs,
        "available_providers": providers,
        "cuda_ready": "CUDAExecutionProvider" in providers,
        "tensorrt_ready": "TensorrtExecutionProvider" in providers,
        "directml_ready": "DmlExecutionProvider" in providers,
        "cuda_devices": [d.to_dict() for d in cuda_devices],
        "directml_devices": [d.to_dict() for d in dml_devices],
        "warnings": warnings,
    }


def _supports_fp16(device: GpuDevice | None) -> bool:
    if device is None or not device.compute_capability:
        return True
    try:
        return float(device.compute_capability) >= 5.3
    except ValueError:
        return True


def create_inference_session(
    model_path: str | Path,
    device_id: int | None = None,
    backend: str = "auto",
    force_cpu: bool = False,
    use_tensorrt: bool = False,
    trt_fp16: bool = True,
    trt_cache_dir: Path | None = None,
    trt_max_workspace_mb: int = 2048,
    cudnn_algo_search: str = "HEURISTIC",
    enable_cuda_graph: bool = False,
    intra_op_threads: int = 0,
) -> tuple[ort.InferenceSession, SessionInfo]:
    """Create an optimized ONNX Runtime session prioritizing NVIDIA CUDA / TensorRT.

    Provider order:
      - TensorRT FP16 (when `use_tensorrt=True` or `backend="tensorrt"`) -> CUDA -> CPU
      - CUDA (default on NVIDIA systems) -> CPU
      - DirectML (fallback when running locally with `onnxruntime-directml` on Windows) -> CPU
      - CPU (universal fallback or explicit `--cpu` / `backend="cpu"`)
    """
    model_file = Path(model_path)
    if not model_file.is_file():
        raise FileNotFoundError(f"ONNX model file not found: {model_file}")

    norm_backend = backend.strip().lower()
    if norm_backend not in VALID_BACKENDS:
        raise ValueError(f"Invalid backend '{backend}'. Choose from: {', '.join(VALID_BACKENDS)}")

    if force_cpu or norm_backend == "cpu":
        norm_backend = "cpu"
    elif norm_backend == "tensorrt":
        use_tensorrt = True

    preload_cuda_libraries()
    available = list(ort.get_available_providers())
    cuda_avail = "CUDAExecutionProvider" in available
    trt_avail = "TensorrtExecutionProvider" in available
    dml_avail = "DmlExecutionProvider" in available

    def _make_options(enable_mem_pattern: bool = True) -> ort.SessionOptions:
        opts = ort.SessionOptions()
        opts.enable_mem_pattern = enable_mem_pattern
        opts.enable_cpu_mem_arena = True
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.log_severity_level = 3
        if intra_op_threads > 0:
            opts.intra_op_num_threads = intra_op_threads
        return opts

    want_nvidia = norm_backend in ("auto", "cuda", "tensorrt")
    if want_nvidia and (cuda_avail or (use_tensorrt and trt_avail)):
        cuda_devices = list_cuda_devices()
        selected = select_best_device(
            devices=cuda_devices,
            preferred_id=device_id,
            backend_hint="cuda",
        )
        resolved_id = selected.device_id if selected is not None else int(device_id or 0)
        device_name = selected.name if selected is not None else f"NVIDIA CUDA GPU {resolved_id}"

        algo = cudnn_algo_search.strip().upper()
        if algo not in VALID_CUDNN_ALGOS:
            algo = "HEURISTIC"

        def _build_nvidia_providers(with_cuda_graph: bool) -> list[Any]:
            provs: list[Any] = []
            if use_tensorrt and trt_avail:
                cache_path = Path(trt_cache_dir) if trt_cache_dir else DEFAULT_TRT_CACHE_DIR
                cache_path.mkdir(parents=True, exist_ok=True)
                fp16_flag = bool(trt_fp16 and _supports_fp16(selected))
                provs.append(
                    (
                        "TensorrtExecutionProvider",
                        {
                            "device_id": int(resolved_id),
                            "trt_fp16_enable": fp16_flag,
                            "trt_engine_cache_enable": True,
                            "trt_engine_cache_path": str(cache_path),
                            "trt_max_workspace_size": int(max(256, trt_max_workspace_mb)) * 1024 * 1024,
                        },
                    )
                )
            if cuda_avail:
                cuda_opts: dict[str, Any] = {
                    "device_id": int(resolved_id),
                    "arena_extend_strategy": "kSameAsRequested",
                    "cudnn_conv_algo_search": algo,
                    "do_copy_in_default_stream": True,
                }
                if with_cuda_graph:
                    cuda_opts["enable_cuda_graph"] = True
                provs.append(("CUDAExecutionProvider", cuda_opts))
            provs.append("CPUExecutionProvider")
            return provs

        requested = (
            "TensorrtExecutionProvider"
            if (use_tensorrt and trt_avail)
            else "CUDAExecutionProvider"
        )

        # Retry without CUDA Graph if user enabled it on an incompatible op/driver.
        graph_attempts = [True, False] if enable_cuda_graph else [False]
        for try_graph in graph_attempts:
            try:
                session = ort.InferenceSession(
                    str(model_file),
                    sess_options=_make_options(enable_mem_pattern=True),
                    providers=_build_nvidia_providers(with_cuda_graph=try_graph),
                )
                active = list(session.get_providers())
                using_trt = "TensorrtExecutionProvider" in active
                using_cuda = "CUDAExecutionProvider" in active
                if using_trt or using_cuda:
                    active_backend = "tensorrt" if using_trt else "cuda"
                    info = SessionInfo(
                        requested_provider=requested,
                        active_providers=active,
                        backend=active_backend,
                        using_gpu=True,
                        using_cuda=using_cuda,
                        using_tensorrt=using_trt,
                        using_directml=False,
                        device_id=resolved_id,
                        device_name=device_name,
                        ort_version=ort.__version__,
                    )
                    return session, info
            except Exception as exc:
                if try_graph:
                    logger.warning(
                        "CUDA Graph initialization failed (%s); retrying standard CUDAExecutionProvider.",
                        exc,
                    )
                    continue
                logger.warning(
                    "NVIDIA CUDA/TensorRT session initialization failed on GPU %s (%s). "
                    "Falling back to CPUExecutionProvider.",
                    resolved_id,
                    exc,
                )

    # DirectML fallback (Windows AMD/Intel GPUs when onnxruntime-directml is installed).
    if norm_backend in ("auto", "directml") and dml_avail:
        dml_devices = list_directml_devices(include_software=False)
        selected = select_best_device(
            devices=dml_devices,
            preferred_id=device_id,
            backend_hint="directml",
        )
        resolved_id = selected.device_id if selected is not None else int(device_id or 0)
        device_name = selected.name if selected is not None else f"DirectML GPU {resolved_id}"
        try:
            session = ort.InferenceSession(
                str(model_file),
                sess_options=_make_options(enable_mem_pattern=False),
                providers=[
                    ("DmlExecutionProvider", {"device_id": int(resolved_id)}),
                    "CPUExecutionProvider",
                ],
            )
            active = list(session.get_providers())
            if "DmlExecutionProvider" in active:
                info = SessionInfo(
                    requested_provider=(
                        "DmlExecutionProvider"
                        if norm_backend == "directml"
                        else "CUDAExecutionProvider"
                    ),
                    active_providers=active,
                    backend="directml",
                    using_gpu=True,
                    using_cuda=False,
                    using_tensorrt=False,
                    using_directml=True,
                    device_id=resolved_id,
                    device_name=device_name,
                    ort_version=ort.__version__,
                )
                return session, info
        except Exception as exc:
            logger.warning(
                "DirectML fallback failed on device %s (%s). Falling back to CPUExecutionProvider.",
                resolved_id,
                exc,
            )

    # Universal CPU fallback (or explicit --cpu).
    session = ort.InferenceSession(
        str(model_file),
        sess_options=_make_options(enable_mem_pattern=True),
        providers=["CPUExecutionProvider"],
    )
    active = list(session.get_providers())
    requested = "CPUExecutionProvider" if norm_backend == "cpu" else "CUDAExecutionProvider"
    info = SessionInfo(
        requested_provider=requested,
        active_providers=active,
        backend="cpu",
        using_gpu=False,
        using_cuda=False,
        using_tensorrt=False,
        using_directml=False,
        device_id=None,
        device_name="CPU",
        ort_version=ort.__version__,
    )
    return session, info

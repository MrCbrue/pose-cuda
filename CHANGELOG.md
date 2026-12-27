# Changelog

All notable changes to **Pose-CUDA** are documented in this file.

## [1.0.0] - 2026-12-26

### Added
- **NVIDIA CUDA & TensorRT FP16 Backend** (`pose_cuda.backend`):
  - Native `CUDAExecutionProvider` support via `onnxruntime-gpu[cuda,cudnn]` with automatic `ort.preload_dlls(cuda=True, cudnn=True)`.
  - `nvidia-smi` multi-GPU discovery (Windows & Linux) with automatic highest-VRAM GPU selection and `--device-id` targeting.
  - Opt-in `TensorrtExecutionProvider` FP16 support (`--tensorrt`, `--no-trt-fp16`, `--trt-cache-dir`) with persistent on-disk engine caching.
  - Configurable `--cudnn-algo` and opt-in `--cuda-graph`, plus environment diagnostics in `pose-cuda devices`.
  - Graceful Windows DirectML and CPU fallbacks.
- **3-Stage Overlapped Video Pipeline** (`pose_cuda.pipeline`):
  - Dedicated reader/preprocess, GPU inference/tracking, and output/rendering stages with ROI-only HUD blending and zero-render JSON-only mode.
- **High-Definition Webcam Negotiation** (`pose_cuda.sources`):
  - Automatically negotiates Full HD (`1920x1080 @ 30 FPS`) instead of OpenCV's legacy `640x480` default, with GUI presets up to 4K UHD and 1080p60 across Windows (`DSHOW`), Linux (`V4L2`), and macOS (`AVFoundation`).
- **Combinable Outputs** (`pose_cuda.outputs`):
  - Live desktop GUI preview, OpenCV interactive window (`--show`), HTTP MJPEG + `/latest.json` live stream (`--mjpeg-port`), annotated video files (`--output-video`), structured `.json` (`--output-json`), streaming `.jsonl` (`--output-jsonl`), and stdout NDJSON (`--stdout-json`).
- **GitHub Release & CI Infrastructure**:
  - MIT License, pinned CUDA 12 and DirectML requirement files, comprehensive `.gitignore`, and GitHub Actions CI across Linux and Windows.

# Pose-CUDA

Multi-person pose estimation and 2D position tracking in Python, accelerated on **NVIDIA GPUs via ONNX Runtime CUDA & TensorRT FP16** (with optional Windows DirectML and CPU fallbacks). Works on **Windows and Linux** with no PyTorch dependency required at runtime.

## Highlights

- **NVIDIA CUDA & TensorRT FP16 Acceleration**:
  - Uses `onnxruntime-gpu[cuda,cudnn]` with automatic `ort.preload_dlls(cuda=True, cudnn=True)` so pip-bundled CUDA/cuDNN libraries load cleanly on Windows and Linux without manually configuring system CUDA `PATH` variables.
  - Auto-discovers NVIDIA GPUs via `nvidia-smi` (selecting the highest-VRAM GPU automatically, or targeting any GPU with `--device-id`).
  - Opt-in **TensorRT FP16** (`--tensorrt` or GUI checkbox) with on-disk engine caching (`trt_cache/`) for Tensor Core acceleration on RTX / Tesla T4 / L4 / A10 / A100 GPUs.
  - Opt-in **CUDA Graphs** (`--cuda-graph`) and configurable cuDNN algorithm search (`--cudnn-algo HEURISTIC|EXHAUSTIVE|DEFAULT`).
  - Graceful fallback to **DirectML** (if installed via `requirements-directml.txt` on Windows AMD/Intel GPUs) or **CPU**.
- **3-Stage Overlapped Pipeline**: Decodes and preprocesses video on a reader thread, runs continuous GPU inference on a dedicated inference thread, and renders/encodes/exports outputs in parallel to keep GPU clocks boosted and throughput high.
- **Flexible Video Inputs**:
  - **Video files**: `.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`, `.m4v` (exact sequential frame-by-frame reading).
  - **Webcams / capture cards**: Auto-negotiates **Full HD (`1920×1080 @ 30 FPS`)** instead of OpenCV's legacy `640×480` default, with selectable quality presets up to **4K UHD** and **1080p @ 60 FPS** (DirectShow on Windows, V4L2 on Linux, AVFoundation on macOS).
  - **Live network streams**: `rtsp://`, `rtmp://`, `http://`, `https://` with low-latency threaded frame grabbing and auto-reconnect.
- **Any Combination of Outputs (Simultaneously)**:
  1. **Live Video Feed**: Embedded dark-themed Tkinter desktop preview, interactive OpenCV window (`--show` with keyboard hotkeys), and/or live HTTP MJPEG + JSON server (`--mjpeg-port 8080`).
  2. **Output Video File**: Annotated `.mp4`, `.avi`, or `.mkv` (`--output-video`).
  3. **JSON Skeleton Positions**: Structured `.json` (`--output-json`), real-time streaming `.jsonl` (`--output-jsonl`), or live NDJSON stdout piping (`--stdout-json`).
- **Person Position Anchors & Multi-Person Tracking**:
  - Extracts all 17 COCO keypoints (pixel + normalized `[0, 1]` coordinates, confidence, visibility), bounding boxes, persistent cross-frame person IDs, and three location anchors per person: **`foot`** (ankle midpoint / ground anchor), **`torso`**, and **`center`**.

---

## Requirements

- **Python 3.11+**
- **NVIDIA GPU** with up-to-date NVIDIA display driver (Windows or Linux)
- *(Windows only)* [Microsoft Visual C++ Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist)

---

## Installation

### Standard Setup (NVIDIA GPU — Windows & Linux)

```bash
git clone https://github.com/MrCbrue/pose-cuda.git
cd pose-cuda

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
pip install -e . --no-deps
```

### Older NVIDIA Drivers (CUDA 12.x)

Latest `onnxruntime-gpu` wheels bundle CUDA 13 runtime libraries. If your NVIDIA driver supports CUDA 12.x (e.g., driver R550–R575), install the pinned CUDA 12 + cuDNN 9 requirements instead:

```bash
pip install -r requirements-cuda12.txt
pip install -e . --no-deps
```

### Optional: TensorRT FP16 Tensor Core Acceleration

```bash
pip install tensorrt
# Then run with --tensorrt (first run compiles and caches the engine in ./trt_cache)
```

### Optional: AMD / Intel GPU Fallback on Windows (DirectML)

```bash
pip install -r requirements-directml.txt
pip install -e . --no-deps
```

> **Important:** Never install `onnxruntime`, `onnxruntime-gpu`, and `onnxruntime-directml` in the same virtual environment — their native libraries conflict and cause silent CPU fallbacks.

---

## Quick Start

### 1. Verify NVIDIA GPU & Benchmark vs. CPU

```bash
pose-cuda devices --scan-cameras
pose-cuda benchmark --model yolo11n-pose
# With TensorRT FP16:
pose-cuda benchmark --model yolo11n-pose --tensorrt
```

### 2. Launch the Desktop GUI

```bash
python app.py
# or
pose-cuda gui
```

### 3. CLI Examples

**Webcam (auto Full HD 1080p) → live OpenCV preview:**
```bash
pose-cuda run --source 0 --show
```

**Webcam at 1080p 60 FPS → live browser MJPEG feed + real-time JSONL:**
```bash
pose-cuda run --source 0 --width 1920 --height 1080 --fps 60 --mjpeg-port 8080 --output-jsonl outputs/live.jsonl
# Open http://127.0.0.1:8080 in any browser (MJPEG at /video, live JSON at /latest.json)
```

**Video file → annotated MP4 + JSON skeleton positions (with YOLO11 Small on CUDA):**
```bash
pose-cuda run --source match.mp4 --model yolo11s-pose --output-video outputs/match_pose.mp4 --output-json outputs/match_poses.json
```

**Maximum speed with TensorRT FP16 + cached engine:**
```bash
pose-cuda run --source match.mp4 --model yolo11m-pose --tensorrt --output-video outputs/out.mp4 --output-json outputs/out.json
```

**Live RTSP camera → pipe live NDJSON skeleton positions directly to another program:**
```bash
pose-cuda run --source rtsp://192.168.1.50:554/stream --stdout-json --quiet
```

### OpenCV Window Hotkeys (`--show`)

| Key | Action |
|---|---|
| `q` / `ESC` | Quit and finalize video/JSON outputs cleanly |
| `Space` / `p` | Pause / Resume |
| `b` | Toggle bounding boxes |
| `k` | Toggle skeleton & keypoints |
| `g` | Toggle foot/ground position crosshairs |
| `l` | Toggle person ID & position labels |
| `h` | Toggle FPS/GPU HUD |
| `s` | Save PNG snapshot to `outputs/` |

---

## Available Pose Models

Models auto-download on first use into `models/` (or pass any custom `.onnx` path to `--model`):

```bash
pose-cuda models
pose-cuda models --download yolo11s-pose
```

| Model | Approx. Size | Best For |
|---|---:|---|
| `yolo11n-pose` *(default)* | ~11.8 MB | Ultra-fast live streams & high-FPS tracking |
| `yolo11s-pose` | ~38.5 MB | Best speed/accuracy balance on RTX & T4 GPUs |
| `yolo11m-pose` | ~84.0 MB | Crowded scenes & distant players |
| `yolo11l-pose` | ~105.0 MB | High accuracy (great with TensorRT FP16) |
| `yolo11x-pose` | ~235.0 MB | Maximum accuracy on high-end RTX GPUs |
| `yolov8n-pose` / `s` / `m` | 13–106 MB | YOLOv8 pose baselines |

---

## JSON Skeleton Output Schema

```json
{
  "schema_version": "1.0",
  "generated_at_utc": "2026-12-27T04:00:00+00:00",
  "source": {
    "source_type": "file",
    "source_label": "match.mp4",
    "width": 1920,
    "height": 1080,
    "fps": 30.0,
    "total_frames": 300,
    "is_live": false
  },
  "model": {
    "model_spec": "yolo11s-pose",
    "model_file": "yolo11s-pose.onnx",
    "execution_provider": "CUDAExecutionProvider",
    "backend": "cuda",
    "using_gpu": true,
    "using_cuda": true,
    "using_tensorrt": false,
    "using_directml": false,
    "device_id": 0,
    "device_name": "NVIDIA GeForce RTX 4070"
  },
  "keypoint_names": ["nose", "left_eye", "..."],
  "skeleton_edges": [{"from_index": 5, "to_index": 6, "from": "left_shoulder", "to": "right_shoulder", "group": "torso"}],
  "summary": {
    "total_frames": 300,
    "avg_inference_ms": 3.4,
    "max_people_in_frame": 6,
    "unique_person_ids": [1, 2, 3, 4, 5, 6]
  },
  "frames": [
    {
      "frame_index": 0,
      "timestamp_sec": 0.0,
      "inference_ms": 3.2,
      "person_count": 1,
      "people": [
        {
          "id": 1,
          "confidence": 0.91,
          "bbox": { "x1": 410.2, "y1": 120.5, "x2": 580.9, "y2": 640.0, "width": 170.7, "height": 519.5, "x1_norm": 0.21365, "y1_norm": 0.11157, "x2_norm": 0.30255, "y2_norm": 0.59259 },
          "position": {
            "center": { "x": 495.55, "y": 380.25, "x_norm": 0.2581, "y_norm": 0.35208 },
            "foot": { "x": 492.4, "y": 625.1, "x_norm": 0.25646, "y_norm": 0.5788, "source": "ankles" },
            "torso": { "x": 496.0, "y": 310.8, "x_norm": 0.25833, "y_norm": 0.28778 }
          },
          "keypoints": {
            "nose": { "x": 494.1, "y": 152.3, "x_norm": 0.25734, "y_norm": 0.14102, "confidence": 0.96, "visible": true }
          }
        }
      ]
    }
  ]
}
```

---

## Troubleshooting

- **`CUDAExecutionProvider` missing / falling back to CPU**:
  Run `pose-cuda devices` to inspect detected issues. Most often, plain `onnxruntime` and `onnxruntime-gpu` were installed in the same environment:
  ```bash
  pip uninstall -y onnxruntime onnxruntime-gpu onnxruntime-directml
  pip install -r requirements.txt
  ```
- **Windows `LoadLibrary failed with error 126`**:
  Ensure you installed `onnxruntime-gpu[cuda,cudnn]` (with extras) and have the latest Microsoft Visual C++ Redistributable installed. If your NVIDIA driver is on CUDA 12.x, use `requirements-cuda12.txt`.
- **Headless Linux server (no display / no `tkinter`)**:
  Use CLI flags `--mjpeg-port 8080`, `--output-video`, `--output-json`, `--output-jsonl`, or `--stdout-json` instead of `--show` or `gui`.

---

## License

The source code in this repository is licensed under the **MIT License** — see [LICENSE](LICENSE).

Pre-exported YOLO11 / YOLOv8 ONNX pose models are not bundled in this repository; they are downloaded separately at runtime from third-party Hugging Face repositories and remain subject to Ultralytics' original model licensing (AGPL-3.0) unless you supply your own custom `.onnx` model via `--model path/to/model.onnx`.

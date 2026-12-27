"""Command-line interface for Pose-CUDA."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np

from .backend import (
    VALID_BACKENDS,
    VALID_CUDNN_ALGOS,
    diagnose_environment,
    list_cuda_devices,
    list_directml_devices,
    select_best_device,
)
from .models import AVAILABLE_MODELS, DEFAULT_MODEL_NAME, list_models, resolve_model_path
from .pipeline import PipelineConfig, PosePipeline
from .pose import PoseEstimator
from .renderer import RenderOptions
from .sources import detect_cameras


def _configure_logging(verbose: bool, quiet: bool) -> None:
    level = logging.DEBUG if verbose else (logging.WARNING if quiet else logging.INFO)
    logging.basicConfig(
        level=level,
        format="[%(levelname)s] %(message)s",
        stream=sys.stderr,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pose-cuda",
        description=(
            "Multi-person pose estimation & position tracking accelerated on NVIDIA GPUs "
            "via ONNX Runtime CUDA / TensorRT (with DirectML & CPU fallback). "
            "Run with no arguments to launch the desktop GUI."
        ),
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging.")
    parser.add_argument("-q", "--quiet", action="store_true", help="Reduce console output.")

    sub = parser.add_subparsers(dest="command")

    # --- run ---
    p_run = sub.add_parser(
        "run",
        help="Run pose positioning on a video file, webcam, or live stream.",
    )
    p_run.add_argument(
        "-s",
        "--source",
        default="0",
        help="Video file path, webcam index (e.g. 0), or live stream URL (rtsp://, http://, rtmp://).",
    )
    p_run.add_argument(
        "-m",
        "--model",
        default=DEFAULT_MODEL_NAME,
        help=f"Pose model name ({', '.join(AVAILABLE_MODELS.keys())}) or path to local .onnx file.",
    )
    p_run.add_argument(
        "--backend",
        choices=VALID_BACKENDS,
        default="auto",
        help="Execution backend (default: auto -> CUDA, then DirectML, then CPU).",
    )
    p_run.add_argument(
        "--device-id",
        type=int,
        default=None,
        help="GPU device index (default: auto-select highest-VRAM GPU).",
    )
    p_run.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPUExecutionProvider instead of GPU acceleration.",
    )
    p_run.add_argument(
        "--tensorrt",
        action="store_true",
        help="Enable NVIDIA TensorRT EP (FP16 Tensor Cores with on-disk engine caching).",
    )
    p_run.add_argument(
        "--no-trt-fp16",
        action="store_true",
        help="Run TensorRT in FP32 instead of FP16 (only applies with --tensorrt).",
    )
    p_run.add_argument(
        "--trt-cache-dir",
        default=None,
        help="Directory to cache compiled TensorRT engines (default: ./trt_cache).",
    )
    p_run.add_argument(
        "--cudnn-algo",
        choices=VALID_CUDNN_ALGOS,
        default="HEURISTIC",
        help="cuDNN convolution search strategy for CUDA EP (default: HEURISTIC).",
    )
    p_run.add_argument(
        "--cuda-graph",
        action="store_true",
        help="Enable CUDA Graphs in CUDAExecutionProvider for lower launch latency.",
    )
    p_run.add_argument("--conf", type=float, default=0.30, help="Person confidence threshold (default: 0.30).")
    p_run.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold (default: 0.45).")
    p_run.add_argument("--kp-conf", type=float, default=0.30, help="Keypoint visibility threshold (default: 0.30).")
    p_run.add_argument("--no-track", action="store_true", help="Disable persistent cross-frame person ID tracking.")

    # Outputs
    p_run.add_argument(
        "--show",
        action="store_true",
        help="Show live annotated video feed window (hotkeys: q quit, space pause, b/k/g/l/h overlays, s snapshot).",
    )
    p_run.add_argument(
        "--mjpeg-port",
        type=int,
        default=None,
        help="Serve live annotated video feed & live JSON over HTTP (e.g. --mjpeg-port 8080).",
    )
    p_run.add_argument(
        "--mjpeg-host",
        default="127.0.0.1",
        help="Bind host for the live MJPEG HTTP server (default: 127.0.0.1).",
    )
    p_run.add_argument(
        "-ov",
        "--output-video",
        default=None,
        help="Path to save annotated output video file (e.g. outputs/annotated.mp4).",
    )
    p_run.add_argument(
        "--codec",
        default=None,
        help="FourCC video codec override (e.g. mp4v, avc1, XVID).",
    )
    p_run.add_argument(
        "-oj",
        "--output-json",
        default=None,
        help="Path to save structured JSON skeleton positions (e.g. outputs/poses.json).",
    )
    p_run.add_argument(
        "--compact-json",
        action="store_true",
        help="Write minified JSON instead of pretty-printed JSON.",
    )
    p_run.add_argument(
        "-ojl",
        "--output-jsonl",
        default=None,
        help="Path to stream newline-delimited JSONL skeleton frames in real time.",
    )
    p_run.add_argument(
        "--stdout-json",
        action="store_true",
        help="Stream per-frame JSON skeleton positions to stdout (NDJSON).",
    )

    # Overlay flags
    p_run.add_argument("--no-boxes", action="store_true", help="Hide person bounding boxes.")
    p_run.add_argument("--no-skeleton", action="store_true", help="Hide skeleton bone connections.")
    p_run.add_argument("--no-keypoints", action="store_true", help="Hide keypoint joint circles.")
    p_run.add_argument("--no-labels", action="store_true", help="Hide person ID/confidence labels.")
    p_run.add_argument("--no-positions", action="store_true", help="Hide foot/ground position markers.")
    p_run.add_argument("--no-hud", action="store_true", help="Hide top-left FPS/GPU HUD.")

    # Capture / stream controls
    p_run.add_argument("--width", type=int, default=None, help="Requested capture width for webcam (default: auto Full HD 1920).")
    p_run.add_argument("--height", type=int, default=None, help="Requested capture height for webcam (default: auto Full HD 1080).")
    p_run.add_argument("--fps", type=float, default=None, help="Requested capture FPS for webcam (default: 30; e.g. 60 for 60 FPS cams).")
    p_run.add_argument("--max-frames", type=int, default=None, help="Stop after processing N frames.")
    p_run.add_argument(
        "--no-drop-frames",
        action="store_true",
        help="Read live sources synchronously without dropping queued frames.",
    )

    # --- gui ---
    sub.add_parser("gui", help="Launch the interactive desktop GUI application.")

    # --- devices ---
    p_dev = sub.add_parser("devices", help="Inspect NVIDIA CUDA/TensorRT GPUs, providers, and webcams.")
    p_dev.add_argument(
        "--scan-cameras",
        action="store_true",
        help="Also probe local webcam indices (0..4).",
    )

    # --- models ---
    p_mod = sub.add_parser("models", help="List or pre-download ONNX pose estimation models.")
    p_mod.add_argument(
        "--download",
        default=None,
        help="Model name to download immediately (e.g. yolo11n-pose).",
    )

    # --- benchmark ---
    p_bench = sub.add_parser("benchmark", help="Benchmark NVIDIA CUDA / TensorRT GPU vs CPU inference speed.")
    p_bench.add_argument("-m", "--model", default=DEFAULT_MODEL_NAME, help="Model name or .onnx path.")
    p_bench.add_argument("--device-id", type=int, default=None, help="GPU device index.")
    p_bench.add_argument("--tensorrt", action="store_true", help="Also benchmark TensorRT FP16 EP.")
    p_bench.add_argument("--runs", type=int, default=30, help="Number of timed inference runs (default: 30).")
    p_bench.add_argument("--no-cpu", action="store_true", help="Skip CPU comparison baseline.")

    return parser


def _cmd_devices(scan_cameras: bool) -> int:
    diag = diagnose_environment()
    print(f"ONNX Runtime version : {diag['onnxruntime_version']}")
    if diag["installed_ort_packages"]:
        print(f"Installed ORT wheel  : {', '.join(diag['installed_ort_packages'])}")
    print(f"Available providers  : {', '.join(diag['available_providers'])}")
    print(f"NVIDIA CUDA ready    : {'YES' if diag['cuda_ready'] else 'NO'}")
    print(f"TensorRT ready       : {'YES' if diag['tensorrt_ready'] else 'NO'}")
    if diag["directml_ready"]:
        print("DirectML fallback    : YES")
    print()

    cuda_devs = list_cuda_devices()
    if cuda_devs:
        best_cuda = select_best_device(cuda_devs, backend_hint="cuda")
        print("NVIDIA CUDA GPUs (nvidia-smi):")
        for dev in cuda_devs:
            marker = "  <-- auto-selected" if best_cuda and dev.device_id == best_cuda.device_id else ""
            drv = f" | Driver {dev.driver_version}" if dev.driver_version else ""
            print(f"  {dev.display_label}{drv}{marker}")
    else:
        print("NVIDIA CUDA GPUs     : None detected (nvidia-smi unavailable or no NVIDIA GPU).")

    if diag["directml_ready"]:
        dml_devs = list_directml_devices(include_software=True)
        if dml_devs:
            best_dml = select_best_device(
                [d for d in dml_devs if not d.is_software], backend_hint="directml"
            )
            print()
            print("DirectML Fallback Adapters (Windows DXGI):")
            for dev in dml_devs:
                marker = "  <-- fallback" if best_dml and dev.device_id == best_dml.device_id else ""
                print(f"  {dev.display_label}{marker}")

    if diag["warnings"]:
        print()
        for warn in diag["warnings"]:
            print(f"[WARNING] {warn}")

    if scan_cameras:
        print()
        print("Scanning local webcams...")
        cams = detect_cameras()
        if not cams:
            print("  No active webcams detected.")
        else:
            for cam in cams:
                print(f"  [{cam['index']}] {cam['label']} @ {cam['fps']} FPS")
    return 0


def _cmd_models(download_name: str | None) -> int:
    if download_name:
        def _progress(done: int, total: int | None) -> None:
            if total:
                pct = done * 100.0 / total
                print(
                    f"\rDownloading {download_name}: {pct:5.1f}% ({done / 1e6:.1f}/{total / 1e6:.1f} MB)",
                    end="",
                    flush=True,
                )
            else:
                print(f"\rDownloading {download_name}: {done / 1e6:.1f} MB", end="", flush=True)

        path = resolve_model_path(download_name, progress_cb=_progress)
        print(f"\nModel ready at: {path}")
        return 0

    print("Available ONNX Pose Models:")
    for item in list_models():
        status = f"CACHED ({item['actual_size_mb']} MB)" if item["cached"] else f"~{item['approx_size_mb']} MB"
        print(f"  {item['name']:<14} [{status:<18}]  {item['description']}")
    return 0


def _cmd_benchmark(
    model: str,
    device_id: int | None,
    use_tensorrt: bool,
    runs: int,
    skip_cpu: bool,
) -> int:
    runs = max(5, int(runs))
    dummy_frame = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)

    def _bench(force_cpu: bool, trt: bool) -> tuple[str, float, float]:
        est = PoseEstimator(
            model=model,
            device_id=device_id,
            force_cpu=force_cpu,
            use_tensorrt=trt,
            warmup_runs=5,
        )
        times_ms: list[float] = []
        for idx in range(runs):
            res = est.estimate(dummy_frame, frame_index=idx)
            times_ms.append(res.inference_ms)
        avg_ms = float(np.mean(times_ms))
        fps = 1000.0 / max(avg_ms, 1e-6)
        return est.info.provider_label, avg_ms, fps

    print(f"Benchmarking model '{model}' over {runs} frames (1280x720)...")
    gpu_label, gpu_ms, gpu_fps = _bench(force_cpu=False, trt=False)
    print(f"  {gpu_label:<42} : {gpu_ms:6.2f} ms/frame  ({gpu_fps:6.1f} FPS)")

    trt_ms: float | None = None
    if use_tensorrt:
        trt_label, trt_ms, trt_fps = _bench(force_cpu=False, trt=True)
        print(f"  {trt_label:<42} : {trt_ms:6.2f} ms/frame  ({trt_fps:6.1f} FPS)")

    if not skip_cpu:
        cpu_label, cpu_ms, cpu_fps = _bench(force_cpu=True, trt=False)
        print(f"  {cpu_label:<42} : {cpu_ms:6.2f} ms/frame  ({cpu_fps:6.1f} FPS)")
        fastest_ms = min(gpu_ms, trt_ms) if trt_ms is not None else gpu_ms
        if fastest_ms > 0:
            print(f"  Best GPU speedup vs CPU                    : {cpu_ms / fastest_ms:.2f}x")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    has_output = any(
        [
            args.show,
            args.mjpeg_port is not None,
            args.output_video is not None,
            args.output_json is not None,
            args.output_jsonl is not None,
            args.stdout_json,
        ]
    )
    show_window = bool(args.show or not has_output)
    if not has_output:
        logging.getLogger(__name__).info(
            "No output flags specified; defaulting to live preview window (--show)."
        )

    render_opts = RenderOptions(
        show_skeleton=not args.no_skeleton,
        show_keypoints=not args.no_keypoints,
        show_boxes=not args.no_boxes,
        show_labels=not args.no_labels,
        show_positions=not args.no_positions,
        show_hud=not args.no_hud,
    )

    config = PipelineConfig(
        source=args.source,
        model=args.model,
        device_id=args.device_id,
        backend=args.backend,
        force_cpu=args.cpu,
        use_tensorrt=args.tensorrt,
        trt_fp16=not args.no_trt_fp16,
        trt_cache_dir=Path(args.trt_cache_dir) if args.trt_cache_dir else None,
        cudnn_algo_search=args.cudnn_algo,
        enable_cuda_graph=args.cuda_graph,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        kp_threshold=args.kp_conf,
        enable_tracking=not args.no_track,
        threaded_live=not args.no_drop_frames,
        capture_width=args.width,
        capture_height=args.height,
        capture_fps=args.fps,
        max_frames=args.max_frames,
        show_live_window=show_window,
        mjpeg_port=args.mjpeg_port,
        mjpeg_host=args.mjpeg_host,
        output_video=args.output_video,
        video_codec=args.codec,
        output_json=args.output_json,
        output_jsonl=args.output_jsonl,
        stdout_json=args.stdout_json,
        pretty_json=not args.compact_json,
        render_options=render_opts,
    )

    last_log_t = 0.0

    def _on_progress(stats: object) -> None:
        nonlocal last_log_t
        if args.stdout_json or args.quiet:
            return
        now = time.perf_counter()
        if now - last_log_t >= 2.0:
            last_log_t = now
            prog = getattr(stats, "progress", None)
            prog_str = f" ({prog * 100:.0f}%)" if prog is not None else ""
            sys.stderr.write(
                f"\r[PROGRESS] Frame {getattr(stats, 'frames_processed', 0)}{prog_str} | "
                f"{getattr(stats, 'fps', 0.0):.1f} FPS | "
                f"Infer {getattr(stats, 'last_inference_ms', 0.0):.1f} ms | "
                f"People: {getattr(stats, 'current_people', 0)}   "
            )
            sys.stderr.flush()

    pipeline = PosePipeline(
        config,
        on_progress=_on_progress if not (args.show or args.stdout_json) else None,
    )
    stats = pipeline.run()
    if not args.stdout_json and not args.quiet:
        sys.stderr.write("\n")
        print(
            f"Done! Processed {stats.frames_processed} frames in {stats.elapsed_sec:.2f}s "
            f"| Backend: {stats.provider_label} "
            f"| Avg infer: {stats.avg_inference_ms:.1f} ms | Max people: {stats.max_people}"
        )
        if args.output_video:
            print(f"  Output video : {Path(args.output_video).resolve()}")
        if args.output_json:
            print(f"  Output JSON  : {Path(args.output_json).resolve()}")
        if args.output_jsonl:
            print(f"  Output JSONL : {Path(args.output_jsonl).resolve()}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _configure_logging(verbose=args.verbose, quiet=args.quiet)

    if args.command is None or args.command == "gui":
        try:
            from .gui import launch_gui
        except ImportError as exc:
            print(
                f"Desktop GUI is unavailable ({exc}). On headless Linux servers, install python3-tk "
                "or run the CLI directly with `--mjpeg-port 8080`, `--output-video`, or `--output-json`.",
                file=sys.stderr,
            )
            return 1
        launch_gui()
        return 0
    if args.command == "devices":
        return _cmd_devices(scan_cameras=args.scan_cameras)
    if args.command == "models":
        return _cmd_models(download_name=args.download)
    if args.command == "benchmark":
        return _cmd_benchmark(
            model=args.model,
            device_id=args.device_id,
            use_tensorrt=args.tensorrt,
            runs=args.runs,
            skip_cpu=args.no_cpu,
        )
    if args.command == "run":
        return _cmd_run(args)

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

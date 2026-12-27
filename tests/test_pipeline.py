"""End-to-end tests running YOLO11-Pose ONNX across video, JSON, JSONL, MJPEG, and CLI."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from pose_cuda.backend import is_cuda_available, is_directml_available, is_tensorrt_available
from pose_cuda.cli import _build_parser
from pose_cuda.outputs import MjpegStreamServer
from pose_cuda.pipeline import PipelineConfig, PipelineStats, PosePipeline
from pose_cuda.pose import PoseEstimator


def _create_sample_video(path: Path, num_frames: int = 8, width: int = 640, height: int = 480) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 15.0, (width, height))
    assert writer.isOpened()
    for i in range(num_frames):
        frame = np.full((height, width, 3), 35, dtype=np.uint8)
        cx = 160 + i * 30
        cv2.circle(frame, (cx, 180), 30, (200, 180, 160), -1)
        cv2.rectangle(frame, (cx - 25, 210), (cx + 25, 360), (90, 150, 220), -1)
        writer.write(frame)
    writer.release()


def test_real_session_and_inference() -> None:
    estimator = PoseEstimator(model="yolo11n-pose", warmup_runs=1)
    gpu_expected = is_cuda_available() or is_tensorrt_available() or is_directml_available()
    if gpu_expected:
        assert estimator.info.using_gpu, (
            f"Expected GPU execution when provider is available, got {estimator.info.active_providers}"
        )
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    result = estimator.estimate(frame, frame_index=0, timestamp_sec=0.0)
    assert result.width == 640
    assert result.height == 480
    assert result.inference_ms > 0.0

    # Explicit CPU override must always use CPUExecutionProvider.
    cpu_est = PoseEstimator(model="yolo11n-pose", force_cpu=True, warmup_runs=1)
    assert cpu_est.info.backend == "cpu"
    assert cpu_est.info.using_gpu is False


def test_pipeline_video_file_to_video_json_and_jsonl(tmp_path: Path) -> None:
    in_video = tmp_path / "sample_in.mp4"
    out_video = tmp_path / "sample_out.mp4"
    out_json = tmp_path / "poses.json"
    out_jsonl = tmp_path / "poses.jsonl"
    _create_sample_video(in_video, num_frames=6)

    progress_updates: list[int] = []

    def _on_progress(st: PipelineStats) -> None:
        progress_updates.append(st.frames_processed)

    cfg = PipelineConfig(
        source=str(in_video),
        model="yolo11n-pose",
        output_video=out_video,
        output_json=out_json,
        output_jsonl=out_jsonl,
        show_live_window=False,
    )
    stats = PosePipeline(cfg, on_progress=_on_progress).run()

    assert stats.frames_processed == 6
    assert progress_updates == [1, 2, 3, 4, 5, 6]

    # 1. Verify annotated output video is readable and matches frame count.
    assert out_video.is_file() and out_video.stat().st_size > 0
    cap = cv2.VideoCapture(str(out_video))
    try:
        assert cap.isOpened()
        read_count = 0
        while True:
            ok, img = cap.read()
            if not ok:
                break
            assert img.shape == (480, 640, 3)
            read_count += 1
        assert read_count == 6
    finally:
        cap.release()

    # 2. Verify structured JSON skeleton output & NVIDIA-ready metadata schema.
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "1.0"
    assert payload["model"]["backend"] in ("tensorrt", "cuda", "directml", "cpu")
    assert "using_gpu" in payload["model"]
    assert "using_cuda" in payload["model"]
    assert "using_tensorrt" in payload["model"]
    assert len(payload["keypoint_names"]) == 17
    assert payload["summary"]["total_frames"] == 6
    assert len(payload["frames"]) == 6

    # 3. Verify streaming JSONL skeleton output (1 header + 6 frames).
    lines = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 7
    assert lines[0]["type"] == "header"
    assert all(item["type"] == "frame" for item in lines[1:])


def test_mjpeg_live_stream_server() -> None:
    estimator = PoseEstimator(model="yolo11n-pose", force_cpu=True, warmup_runs=1)
    frame = np.full((360, 640, 3), 80, dtype=np.uint8)
    result = estimator.estimate(frame, frame_index=0, timestamp_sec=0.0)

    server = MjpegStreamServer(host="127.0.0.1", port=0)
    url = server.start()
    try:
        server.update(frame, result, status={"provider_label": estimator.info.provider_label, "fps": 30.0})

        with urllib.request.urlopen(f"{url}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
            assert "Pose-CUDA Live Stream" in html

        with urllib.request.urlopen(f"{url}/latest.json", timeout=5) as resp:
            latest = json.loads(resp.read().decode("utf-8"))
            assert latest["frame_index"] == 0
            assert "people" in latest

        with urllib.request.urlopen(f"{url}/status", timeout=5) as resp:
            st = json.loads(resp.read().decode("utf-8"))
            assert st["fps"] == 30.0

        with urllib.request.urlopen(f"{url}/video", timeout=5) as resp:
            ctype = resp.headers.get("Content-Type", "")
            assert "multipart/x-mixed-replace" in ctype
            chunk = resp.read(2048)
            assert b"--frame" in chunk
            assert b"\xff\xd8" in chunk
    finally:
        server.close()


def test_cli_nvidia_arguments_parse() -> None:
    parser = _build_parser()
    args = parser.parse_args(
        [
            "run",
            "--source",
            "clip.mp4",
            "--backend",
            "tensorrt",
            "--tensorrt",
            "--cudnn-algo",
            "EXHAUSTIVE",
            "--cuda-graph",
            "--device-id",
            "1",
            "--output-json",
            "out.json",
        ]
    )
    assert args.command == "run"
    assert args.backend == "tensorrt"
    assert args.tensorrt is True
    assert args.cudnn_algo == "EXHAUSTIVE"
    assert args.cuda_graph is True
    assert args.device_id == 1

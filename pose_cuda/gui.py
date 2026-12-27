"""Desktop GUI for Pose-CUDA using built-in Tkinter + Pillow."""

from __future__ import annotations

import json
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageTk

from .backend import (
    GpuDevice,
    is_cuda_available,
    is_directml_available,
    is_tensorrt_available,
    list_gpu_devices,
    select_best_device,
)
from .models import AVAILABLE_MODELS, DEFAULT_MODEL_NAME
from .pipeline import PipelineConfig, PipelineStats, PosePipeline
from .pose import FramePoseResult
from .renderer import RenderOptions
from .sources import detect_cameras


class PoseDesktopApp:
    """Interactive dark-themed desktop interface for NVIDIA CUDA / TensorRT pose estimation."""

    BG_DARK = "#11161d"
    BG_PANEL = "#18202b"
    BG_INPUT = "#202b3a"
    FG_TEXT = "#e6edf3"
    FG_MUTED = "#8b9bb0"
    ACCENT = "#2ea043"
    ACCENT_BLUE = "#388bfd"
    DANGER = "#da3633"

    WEBCAM_QUALITY_PRESETS: tuple[tuple[str, int | None, int | None, float | None], ...] = (
        ("Auto Full HD (1920x1080 @ 30)", 1920, 1080, 30.0),
        ("Full HD 60 FPS (1920x1080 @ 60)", 1920, 1080, 60.0),
        ("4K UHD (3840x2160 @ 30)", 3840, 2160, 30.0),
        ("QHD (2560x1440 @ 30)", 2560, 1440, 30.0),
        ("HD 60 FPS (1280x720 @ 60)", 1280, 720, 60.0),
        ("HD (1280x720 @ 30)", 1280, 720, 30.0),
        ("SD (640x480 @ 30)", 640, 480, 30.0),
    )

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Pose-CUDA — NVIDIA GPU Pose Positioning")
        self.root.geometry("1280x840")
        self.root.minsize(1040, 700)
        self.root.configure(bg=self.BG_DARK)

        self._cuda_ready = is_cuda_available()
        self._trt_ready = is_tensorrt_available()
        self._dml_ready = is_directml_available()
        self._gpu_ready = self._cuda_ready or self._trt_ready or self._dml_ready
        self._devices: list[GpuDevice] = list_gpu_devices(include_software=False)
        self._best_device = select_best_device(self._devices)
        # Tuple of (display_label, device_id, backend, force_cpu)
        self._device_choices: list[tuple[str, int | None, str, bool]] = []

        # Shared thread-safe state between inference worker and Tk UI loop.
        self._state_lock = threading.Lock()
        self._latest_frame_bgr: np.ndarray | None = None
        self._latest_result: FramePoseResult | None = None
        self._latest_stats: PipelineStats | None = None
        self._latest_status: str = "Ready. Choose an input source and click Start."
        self._frame_dirty = False
        self._json_dirty = False
        self._last_json_paint = 0.0
        self._preview_enabled = True
        self._worker_done_flag = False
        self._worker_error: str | None = None
        self._refresh_after_id: str | None = None
        self._closing = False

        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._photo_image: ImageTk.PhotoImage | None = None
        self._render_options = RenderOptions()

        self._init_variables()
        self._configure_styles()
        self._build_layout()
        self._on_source_mode_changed()
        self._schedule_ui_refresh()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _init_variables(self) -> None:
        self.var_source_mode = tk.StringVar(value="file")
        self.var_file_path = tk.StringVar(value="")
        self.var_camera = tk.StringVar(value="0")
        self.var_cam_quality = tk.StringVar(value=self.WEBCAM_QUALITY_PRESETS[0][0])
        self.var_stream_url = tk.StringVar(value="rtsp://")

        self._device_choices = []
        if self._cuda_ready or self._trt_ready:
            auto_label = (
                f"Auto CUDA ({self._best_device.name})"
                if self._best_device
                else "Auto CUDA (GPU 0)"
            )
            self._device_choices.append((auto_label, None, "auto", False))
            for dev in self._devices:
                if dev.backend == "cuda":
                    self._device_choices.append((dev.display_label, dev.device_id, "cuda", False))
        elif self._dml_ready:
            auto_label = (
                f"Auto DirectML ({self._best_device.name})"
                if self._best_device
                else "Auto DirectML (GPU 0)"
            )
            self._device_choices.append((auto_label, None, "directml", False))
            for dev in self._devices:
                if not dev.is_software:
                    self._device_choices.append((dev.display_label, dev.device_id, "directml", False))
        self._device_choices.append(("CPU Only", None, "cpu", True))

        self.var_device = tk.StringVar(value=self._device_choices[0][0])
        self.var_use_trt = tk.BooleanVar(value=False)
        self.var_model = tk.StringVar(value=DEFAULT_MODEL_NAME)
        self.var_conf = tk.DoubleVar(value=0.30)
        self.var_kp_conf = tk.DoubleVar(value=0.30)
        self.var_track = tk.BooleanVar(value=True)

        # Outputs
        self.var_out_preview = tk.BooleanVar(value=True)
        self.var_out_mjpeg = tk.BooleanVar(value=False)
        self.var_mjpeg_port = tk.StringVar(value="8080")
        self.var_out_video = tk.BooleanVar(value=False)
        self.var_out_video_path = tk.StringVar(value=str(Path("outputs") / "pose_output.mp4"))
        self.var_out_json = tk.BooleanVar(value=False)
        self.var_out_json_path = tk.StringVar(value=str(Path("outputs") / "skeletons.json"))

        # Live overlays
        self.var_ov_skeleton = tk.BooleanVar(value=True)
        self.var_ov_boxes = tk.BooleanVar(value=True)
        self.var_ov_positions = tk.BooleanVar(value=True)
        self.var_ov_labels = tk.BooleanVar(value=True)
        self.var_ov_hud = tk.BooleanVar(value=True)

        # Telemetry labels
        if self._cuda_ready or self._trt_ready:
            ready_text = (
                f"CUDA Ready: {self._best_device.name}"
                if self._best_device
                else "NVIDIA CUDA Ready"
            )
        elif self._dml_ready:
            ready_text = (
                f"DirectML Fallback: {self._best_device.name}"
                if self._best_device
                else "DirectML Fallback Ready"
            )
        else:
            ready_text = "CPU Mode"

        self.var_badge_device = tk.StringVar(value=ready_text)
        self.var_stat_fps = tk.StringVar(value="FPS: --")
        self.var_stat_infer = tk.StringVar(value="Infer: -- ms")
        self.var_stat_people = tk.StringVar(value="People: 0")
        self.var_stat_frames = tk.StringVar(value="Frames: 0")
        self.var_status_bar = tk.StringVar(value=self._latest_status)

    def _configure_styles(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure(".", background=self.BG_DARK, foreground=self.FG_TEXT, font=("Segoe UI", 9))
        style.configure("Panel.TFrame", background=self.BG_PANEL)
        style.configure("Dark.TFrame", background=self.BG_DARK)
        style.configure("Panel.TLabel", background=self.BG_PANEL, foreground=self.FG_TEXT)
        style.configure("Muted.TLabel", background=self.BG_PANEL, foreground=self.FG_MUTED)
        style.configure("Title.TLabel", background=self.BG_DARK, foreground=self.FG_TEXT, font=("Segoe UI", 12, "bold"))
        style.configure(
            "Section.TLabelframe",
            background=self.BG_PANEL,
            foreground=self.FG_TEXT,
            bordercolor="#2a3647",
            relief="solid",
        )
        style.configure(
            "Section.TLabelframe.Label",
            background=self.BG_PANEL,
            foreground="#79c0ff",
            font=("Segoe UI", 9, "bold"),
        )
        style.configure("Panel.TCheckbutton", background=self.BG_PANEL, foreground=self.FG_TEXT)
        style.configure("Panel.TRadiobutton", background=self.BG_PANEL, foreground=self.FG_TEXT)
        style.map(
            "Panel.TCheckbutton",
            background=[("active", self.BG_PANEL)],
            foreground=[("active", self.FG_TEXT), ("disabled", "#556477")],
        )
        style.map(
            "Panel.TRadiobutton",
            background=[("active", self.BG_PANEL)],
            foreground=[("active", self.FG_TEXT)],
        )
        style.configure(
            "TEntry",
            fieldbackground=self.BG_INPUT,
            foreground=self.FG_TEXT,
            insertcolor=self.FG_TEXT,
        )
        style.configure(
            "TCombobox",
            fieldbackground=self.BG_INPUT,
            background=self.BG_INPUT,
            foreground=self.FG_TEXT,
        )
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", self.BG_INPUT)],
            foreground=[("readonly", self.FG_TEXT)],
        )
        style.configure("TButton", background="#263345", foreground=self.FG_TEXT, padding=(8, 4))
        style.map("TButton", background=[("active", "#32435b")])
        style.configure("Accent.TButton", background=self.ACCENT, foreground="#ffffff", font=("Segoe UI", 9, "bold"), padding=(12, 6))
        style.map("Accent.TButton", background=[("active", "#3fb950"), ("disabled", "#1f3a29")])
        style.configure("Danger.TButton", background=self.DANGER, foreground="#ffffff", font=("Segoe UI", 9, "bold"), padding=(12, 6))
        style.map("Danger.TButton", background=[("active", "#f85149"), ("disabled", "#4a2426")])
        style.configure("Horizontal.TProgressbar", troughcolor=self.BG_INPUT, background=self.ACCENT_BLUE)

    def _build_layout(self) -> None:
        container = ttk.Frame(self.root, style="Dark.TFrame")
        container.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        sidebar = ttk.Frame(container, style="Panel.TFrame", width=365)
        sidebar.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        sidebar.pack_propagate(False)

        self._build_sidebar(sidebar)

        right = ttk.Frame(container, style="Dark.TFrame")
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self._build_right_pane(right)

        status_frame = tk.Frame(self.root, bg="#0b0f14", height=26)
        status_frame.pack(side=tk.BOTTOM, fill=tk.X)
        tk.Label(
            status_frame,
            textvariable=self.var_status_bar,
            bg="#0b0f14",
            fg=self.FG_MUTED,
            anchor="w",
            padx=12,
            font=("Segoe UI", 9),
        ).pack(fill=tk.X, pady=3)

    def _build_sidebar(self, parent: ttk.Frame) -> None:
        pad = {"padx": 10, "pady": 5}

        header = tk.Label(
            parent,
            text="Pose-CUDA Controls",
            bg=self.BG_PANEL,
            fg=self.FG_TEXT,
            font=("Segoe UI", 12, "bold"),
            anchor="w",
        )
        header.pack(fill=tk.X, padx=12, pady=(10, 4))

        # 1. Input source
        sec_in = ttk.LabelFrame(parent, text="1. Video Input Source", style="Section.TLabelframe")
        sec_in.pack(fill=tk.X, **pad)

        radio_row = ttk.Frame(sec_in, style="Panel.TFrame")
        radio_row.pack(fill=tk.X, padx=8, pady=(6, 4))
        for label, val in (("Video File", "file"), ("Webcam", "webcam"), ("Live Stream", "stream")):
            ttk.Radiobutton(
                radio_row,
                text=label,
                value=val,
                variable=self.var_source_mode,
                command=self._on_source_mode_changed,
                style="Panel.TRadiobutton",
            ).pack(side=tk.LEFT, padx=(0, 8))

        self.frame_src_file = ttk.Frame(sec_in, style="Panel.TFrame")
        ttk.Entry(self.frame_src_file, textvariable=self.var_file_path).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
        ttk.Button(self.frame_src_file, text="Browse...", command=self._browse_video_file).pack(side=tk.RIGHT)

        self.frame_src_webcam = ttk.Frame(sec_in, style="Panel.TFrame")
        cam_top = ttk.Frame(self.frame_src_webcam, style="Panel.TFrame")
        cam_top.pack(fill=tk.X)
        self.combo_camera = ttk.Combobox(
            cam_top,
            textvariable=self.var_camera,
            values=["0", "1", "2"],
        )
        self.combo_camera.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
        self.btn_scan_cam = ttk.Button(cam_top, text="Scan", command=self._scan_cameras_async)
        self.btn_scan_cam.pack(side=tk.RIGHT)
        cam_qual = ttk.Frame(self.frame_src_webcam, style="Panel.TFrame")
        cam_qual.pack(fill=tk.X, pady=(6, 0))
        ttk.Label(cam_qual, text="Quality:", style="Muted.TLabel").pack(side=tk.LEFT, padx=(0, 6))
        ttk.Combobox(
            cam_qual,
            textvariable=self.var_cam_quality,
            values=[label for label, _, _, _ in self.WEBCAM_QUALITY_PRESETS],
            state="readonly",
        ).pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.frame_src_stream = ttk.Frame(sec_in, style="Panel.TFrame")
        ttk.Entry(self.frame_src_stream, textvariable=self.var_stream_url).pack(fill=tk.X, expand=True)

        # 2. GPU & Model
        sec_ml = ttk.LabelFrame(parent, text="2. NVIDIA GPU & Pose Model", style="Section.TLabelframe")
        sec_ml.pack(fill=tk.X, **pad)

        ttk.Label(sec_ml, text="Execution Device:", style="Muted.TLabel").pack(anchor="w", padx=8, pady=(6, 2))
        ttk.Combobox(
            sec_ml,
            textvariable=self.var_device,
            values=[label for label, _, _, _ in self._device_choices],
            state="readonly",
        ).pack(fill=tk.X, padx=8, pady=(0, 4))

        trt_label = (
            "Enable TensorRT FP16 (cached engine)"
            if self._trt_ready
            else "TensorRT FP16 (install tensorrt to enable)"
        )
        self.chk_trt = ttk.Checkbutton(
            sec_ml,
            text=trt_label,
            variable=self.var_use_trt,
            style="Panel.TCheckbutton",
            state=tk.NORMAL if self._trt_ready else tk.DISABLED,
        )
        self.chk_trt.pack(anchor="w", padx=8, pady=(0, 4))

        ttk.Label(sec_ml, text="ONNX Pose Model:", style="Muted.TLabel").pack(anchor="w", padx=8, pady=(2, 2))
        model_row = ttk.Frame(sec_ml, style="Panel.TFrame")
        model_row.pack(fill=tk.X, padx=8, pady=(0, 6))
        ttk.Combobox(
            model_row,
            textvariable=self.var_model,
            values=list(AVAILABLE_MODELS.keys()),
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
        ttk.Button(model_row, text=".onnx...", command=self._browse_model_file).pack(side=tk.RIGHT)

        self.lbl_conf = ttk.Label(sec_ml, text="Person Confidence: 0.30", style="Muted.TLabel")
        self.lbl_conf.pack(anchor="w", padx=8)
        ttk.Scale(
            sec_ml,
            from_=0.10,
            to=0.90,
            variable=self.var_conf,
            command=lambda v: self.lbl_conf.configure(text=f"Person Confidence: {float(v):.2f}"),
        ).pack(fill=tk.X, padx=8, pady=(0, 4))

        self.lbl_kp = ttk.Label(sec_ml, text="Keypoint Visibility: 0.30", style="Muted.TLabel")
        self.lbl_kp.pack(anchor="w", padx=8)
        ttk.Scale(
            sec_ml,
            from_=0.10,
            to=0.90,
            variable=self.var_kp_conf,
            command=lambda v: self.lbl_kp.configure(text=f"Keypoint Visibility: {float(v):.2f}"),
        ).pack(fill=tk.X, padx=8, pady=(0, 4))

        ttk.Checkbutton(
            sec_ml,
            text="Track persistent Person IDs across frames",
            variable=self.var_track,
            style="Panel.TCheckbutton",
        ).pack(anchor="w", padx=8, pady=(2, 6))

        # 3. Outputs
        sec_out = ttk.LabelFrame(parent, text="3. Outputs (Combine Any)", style="Section.TLabelframe")
        sec_out.pack(fill=tk.X, **pad)

        ttk.Checkbutton(
            sec_out,
            text="Live Video Feed (in-app preview)",
            variable=self.var_out_preview,
            command=self._sync_preview_flag,
            style="Panel.TCheckbutton",
        ).pack(anchor="w", padx=8, pady=(6, 2))

        mjpeg_row = ttk.Frame(sec_out, style="Panel.TFrame")
        mjpeg_row.pack(fill=tk.X, padx=8, pady=2)
        ttk.Checkbutton(
            mjpeg_row,
            text="Live HTTP MJPEG Stream  Port:",
            variable=self.var_out_mjpeg,
            style="Panel.TCheckbutton",
        ).pack(side=tk.LEFT)
        ttk.Entry(mjpeg_row, textvariable=self.var_mjpeg_port, width=7).pack(side=tk.RIGHT)

        ttk.Checkbutton(
            sec_out,
            text="Save Annotated Output Video (.mp4 / .avi)",
            variable=self.var_out_video,
            style="Panel.TCheckbutton",
        ).pack(anchor="w", padx=8, pady=(4, 2))
        vid_row = ttk.Frame(sec_out, style="Panel.TFrame")
        vid_row.pack(fill=tk.X, padx=8, pady=(0, 4))
        ttk.Entry(vid_row, textvariable=self.var_out_video_path).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
        ttk.Button(vid_row, text="Save As", command=self._browse_out_video).pack(side=tk.RIGHT)

        ttk.Checkbutton(
            sec_out,
            text="Export Skeleton Positions (.json / .jsonl)",
            variable=self.var_out_json,
            style="Panel.TCheckbutton",
        ).pack(anchor="w", padx=8, pady=(4, 2))
        json_row = ttk.Frame(sec_out, style="Panel.TFrame")
        json_row.pack(fill=tk.X, padx=8, pady=(0, 6))
        ttk.Entry(json_row, textvariable=self.var_out_json_path).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
        ttk.Button(json_row, text="Save As", command=self._browse_out_json).pack(side=tk.RIGHT)

        # 4. Overlays
        sec_ov = ttk.LabelFrame(parent, text="4. Visual Overlays", style="Section.TLabelframe")
        sec_ov.pack(fill=tk.X, **pad)
        ov_grid = ttk.Frame(sec_ov, style="Panel.TFrame")
        ov_grid.pack(fill=tk.X, padx=8, pady=6)
        overlay_items = (
            ("Skeleton", self.var_ov_skeleton),
            ("Boxes", self.var_ov_boxes),
            ("Foot Pos", self.var_ov_positions),
            ("Labels", self.var_ov_labels),
            ("HUD", self.var_ov_hud),
        )
        for i, (txt, var) in enumerate(overlay_items):
            ttk.Checkbutton(
                ov_grid,
                text=txt,
                variable=var,
                command=self._sync_render_options,
                style="Panel.TCheckbutton",
            ).grid(row=i // 3, column=i % 3, sticky="w", padx=(0, 10), pady=2)

        # 5. Action Buttons
        btn_row = ttk.Frame(parent, style="Panel.TFrame")
        btn_row.pack(fill=tk.X, padx=10, pady=(8, 10))
        self.btn_start = ttk.Button(btn_row, text="Start", style="Accent.TButton", command=self._start)
        self.btn_start.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
        self.btn_pause = ttk.Button(btn_row, text="Pause", command=self._toggle_pause, state=tk.DISABLED)
        self.btn_pause.pack(side=tk.LEFT, padx=(0, 6))
        self.btn_stop = ttk.Button(btn_row, text="Stop", style="Danger.TButton", command=self._stop, state=tk.DISABLED)
        self.btn_stop.pack(side=tk.LEFT)

    def _build_right_pane(self, parent: ttk.Frame) -> None:
        top_bar = tk.Frame(parent, bg=self.BG_PANEL, highlightbackground="#2a3647", highlightthickness=1)
        top_bar.pack(fill=tk.X, pady=(0, 8))

        tk.Label(
            top_bar,
            textvariable=self.var_badge_device,
            bg="#1b3a2d" if self._gpu_ready else "#3a2e1b",
            fg="#56d364" if self._gpu_ready else "#e3b341",
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=4,
        ).pack(side=tk.LEFT, padx=8, pady=6)

        for var in (self.var_stat_fps, self.var_stat_infer, self.var_stat_people, self.var_stat_frames):
            tk.Label(
                top_bar,
                textvariable=var,
                bg=self.BG_PANEL,
                fg=self.FG_TEXT,
                font=("Consolas", 10),
                padx=10,
            ).pack(side=tk.LEFT)

        self.progress = ttk.Progressbar(parent, mode="determinate", maximum=100.0)
        self.progress.pack(fill=tk.X, pady=(0, 8))

        paned = tk.PanedWindow(
            parent,
            orient=tk.VERTICAL,
            bg=self.BG_DARK,
            sashwidth=6,
            sashrelief=tk.FLAT,
        )
        paned.pack(fill=tk.BOTH, expand=True)

        preview_frame = tk.Frame(paned, bg="#080b0f", highlightbackground="#2a3647", highlightthickness=1)
        self.canvas = tk.Canvas(preview_frame, bg="#080b0f", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self._canvas_placeholder = self.canvas.create_text(
            420,
            240,
            text="Live Pose Feed Preview\n\nSelect a video file, webcam, or live stream and press Start.",
            fill=self.FG_MUTED,
            font=("Segoe UI", 12),
            justify=tk.CENTER,
        )
        paned.add(preview_frame, stretch="always", minsize=300)

        json_frame = tk.Frame(paned, bg=self.BG_PANEL, highlightbackground="#2a3647", highlightthickness=1)
        json_hdr = tk.Frame(json_frame, bg=self.BG_PANEL)
        json_hdr.pack(fill=tk.X, padx=8, pady=(6, 4))
        tk.Label(
            json_hdr,
            text="Live Skeleton Positions (JSON Snapshot)",
            bg=self.BG_PANEL,
            fg="#79c0ff",
            font=("Segoe UI", 9, "bold"),
        ).pack(side=tk.LEFT)
        ttk.Button(json_hdr, text="Copy Latest JSON", command=self._copy_latest_json).pack(side=tk.RIGHT)

        text_wrap = tk.Frame(json_frame, bg="#0d1117")
        text_wrap.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))
        self.txt_json = tk.Text(
            text_wrap,
            height=9,
            bg="#0d1117",
            fg="#9cdcfe",
            font=("Consolas", 9),
            relief=tk.FLAT,
            wrap=tk.NONE,
        )
        scroll_y = ttk.Scrollbar(text_wrap, orient=tk.VERTICAL, command=self.txt_json.yview)
        self.txt_json.configure(yscrollcommand=scroll_y.set)
        self.txt_json.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll_y.pack(side=tk.RIGHT, fill=tk.Y)
        self.txt_json.insert("1.0", '{\n  "people": []\n}')
        self.txt_json.configure(state=tk.DISABLED)

        paned.add(json_frame, stretch="never", minsize=150)

    def _on_source_mode_changed(self) -> None:
        for frame in (self.frame_src_file, self.frame_src_webcam, self.frame_src_stream):
            frame.pack_forget()
        mode = self.var_source_mode.get()
        target = {
            "file": self.frame_src_file,
            "webcam": self.frame_src_webcam,
            "stream": self.frame_src_stream,
        }[mode]
        target.pack(fill=tk.X, padx=8, pady=(0, 8))

    def _browse_video_file(self) -> None:
        path = filedialog.askopenfilename(
            title="Select Input Video File",
            filetypes=[
                ("Video Files", "*.mp4 *.avi *.mov *.mkv *.webm *.m4v"),
                ("All Files", "*.*"),
            ],
        )
        if path:
            self.var_file_path.set(path)

    def _browse_model_file(self) -> None:
        path = filedialog.askopenfilename(
            title="Select Custom ONNX Pose Model",
            filetypes=[("ONNX Model", "*.onnx"), ("All Files", "*.*")],
        )
        if path:
            self.var_model.set(path)

    def _browse_out_video(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Save Annotated Output Video",
            defaultextension=".mp4",
            filetypes=[("MP4 Video", "*.mp4"), ("AVI Video", "*.avi"), ("MKV Video", "*.mkv")],
        )
        if path:
            self.var_out_video_path.set(path)
            self.var_out_video.set(True)

    def _browse_out_json(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Save Skeleton Positions JSON",
            defaultextension=".json",
            filetypes=[("JSON File", "*.json"), ("Streaming JSONL", "*.jsonl")],
        )
        if path:
            self.var_out_json_path.set(path)
            self.var_out_json.set(True)

    def _scan_cameras_async(self) -> None:
        self.btn_scan_cam.configure(state=tk.DISABLED)
        self._set_status("Scanning local cameras...")

        def _scan() -> None:
            cams = detect_cameras(max_index=5)

            def _apply() -> None:
                if self._closing:
                    return
                self.btn_scan_cam.configure(state=tk.NORMAL)
                if cams:
                    labels = [f"{c['index']} - {c['label']}" for c in cams]
                    self.combo_camera.configure(values=labels)
                    self.var_camera.set(labels[0])
                    self._set_status(f"Found {len(cams)} camera(s).")
                else:
                    self._set_status("No local webcams detected.")

            if not self._closing:
                try:
                    self.root.after(0, _apply)
                except tk.TclError:
                    pass

        threading.Thread(target=_scan, daemon=True).start()

    def _sync_preview_flag(self) -> None:
        self._preview_enabled = bool(self.var_out_preview.get())

    def _sync_render_options(self) -> None:
        self._render_options.show_skeleton = self.var_ov_skeleton.get()
        self._render_options.show_keypoints = self.var_ov_skeleton.get()
        self._render_options.show_boxes = self.var_ov_boxes.get()
        self._render_options.show_positions = self.var_ov_positions.get()
        self._render_options.show_labels = self.var_ov_labels.get()
        self._render_options.show_hud = self.var_ov_hud.get()

    def _resolve_source(self) -> str | int:
        mode = self.var_source_mode.get()
        if mode == "file":
            path = self.var_file_path.get().strip()
            if not path:
                raise ValueError("Please choose an input video file.")
            return path
        if mode == "webcam":
            raw = self.var_camera.get().strip()
            token = raw.split("-", 1)[0].strip()
            if not token.isdigit():
                raise ValueError(f"Invalid webcam index: '{raw}'. Enter a number like 0.")
            return int(token)
        url = self.var_stream_url.get().strip()
        if not url or url in ("rtsp://", "http://", "https://"):
            raise ValueError("Please enter a valid live stream URL (e.g. rtsp://... or http://...).")
        return url

    def _resolve_webcam_quality(self) -> tuple[int | None, int | None, float | None]:
        if self.var_source_mode.get() != "webcam":
            return None, None, None
        selected = self.var_cam_quality.get()
        for label, w, h, fps in self.WEBCAM_QUALITY_PRESETS:
            if label == selected:
                return w, h, fps
        return 1920, 1080, 30.0

    def _resolve_device(self) -> tuple[int | None, str, bool]:
        selected = self.var_device.get()
        for label, dev_id, backend, force_cpu in self._device_choices:
            if label == selected:
                return dev_id, backend, force_cpu
        return None, "auto", False

    def _start(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return

        try:
            source = self._resolve_source()
        except ValueError as exc:
            messagebox.showwarning("Input Required", str(exc))
            return

        mjpeg_port: int | None = None
        if self.var_out_mjpeg.get():
            port_str = self.var_mjpeg_port.get().strip()
            if not port_str.isdigit() or not (1024 <= int(port_str) <= 65535):
                messagebox.showwarning("Invalid Port", "MJPEG stream port must be between 1024 and 65535.")
                return
            mjpeg_port = int(port_str)

        out_video = self.var_out_video_path.get().strip() if self.var_out_video.get() else None
        out_json: str | None = None
        out_jsonl: str | None = None
        if self.var_out_json.get():
            jp = self.var_out_json_path.get().strip()
            if not jp:
                messagebox.showwarning("Output Required", "Please select a destination path for JSON export.")
                return
            if jp.lower().endswith(".jsonl") or jp.lower().endswith(".ndjson"):
                out_jsonl = jp
            else:
                out_json = jp

        if not any([self.var_out_preview.get(), mjpeg_port, out_video, out_json, out_jsonl]):
            messagebox.showwarning("Output Required", "Enable at least one output option before starting.")
            return

        device_id, backend, force_cpu = self._resolve_device()
        use_trt = bool(self.var_use_trt.get() and not force_cpu)
        cap_w, cap_h, cap_fps = self._resolve_webcam_quality()
        self._sync_render_options()
        self._sync_preview_flag()
        self._stop_event.clear()
        self._pause_event.clear()
        with self._state_lock:
            self._worker_done_flag = False
            self._worker_error = None
            self._latest_frame_bgr = None
            self._latest_result = None
            self._frame_dirty = False
            self._json_dirty = False

        config = PipelineConfig(
            source=source,
            model=self.var_model.get().strip() or DEFAULT_MODEL_NAME,
            device_id=device_id,
            backend=backend,
            force_cpu=force_cpu,
            use_tensorrt=use_trt,
            conf_threshold=round(float(self.var_conf.get()), 2),
            kp_threshold=round(float(self.var_kp_conf.get()), 2),
            enable_tracking=self.var_track.get(),
            capture_width=cap_w,
            capture_height=cap_h,
            capture_fps=cap_fps,
            show_live_window=False,
            mjpeg_port=mjpeg_port,
            output_video=out_video,
            output_json=out_json,
            output_jsonl=out_jsonl,
            render_options=self._render_options,
        )

        self.btn_start.configure(state=tk.DISABLED)
        self.btn_pause.configure(state=tk.NORMAL, text="Pause")
        self.btn_stop.configure(state=tk.NORMAL)
        self.progress.configure(value=0.0)

        preview_wanted = self._preview_enabled

        def _on_frame(annotated_bgr: np.ndarray, result: FramePoseResult, stats: PipelineStats) -> None:
            with self._state_lock:
                if self._preview_enabled:
                    self._latest_frame_bgr = annotated_bgr
                    self._frame_dirty = True
                self._latest_result = result
                self._latest_stats = PipelineStats(**vars(stats))
                self._json_dirty = True

        def _on_progress(stats: PipelineStats) -> None:
            with self._state_lock:
                self._latest_stats = PipelineStats(**vars(stats))

        def _on_status(msg: str) -> None:
            self._set_status(msg)

        def _run_worker() -> None:
            error_msg: str | None = None
            try:
                pipeline = PosePipeline(
                    config,
                    on_frame=_on_frame if preview_wanted else None,
                    on_progress=None if preview_wanted else _on_progress,
                    on_status=_on_status,
                    stop_event=self._stop_event,
                    pause_event=self._pause_event,
                )
                pipeline.run()
            except Exception as exc:
                error_msg = str(exc)
                self._set_status(f"Error: {error_msg}")
            finally:
                with self._state_lock:
                    self._worker_error = error_msg
                    self._worker_done_flag = True

        self._worker = threading.Thread(target=_run_worker, name="PoseGUIWorker", daemon=True)
        self._worker.start()

    def _toggle_pause(self) -> None:
        if self._pause_event.is_set():
            self._pause_event.clear()
            self.btn_pause.configure(text="Pause")
            self._set_status("Resumed.")
        else:
            self._pause_event.set()
            self.btn_pause.configure(text="Resume")
            self._set_status("Paused.")

    def _stop(self) -> None:
        self._stop_event.set()
        self._pause_event.clear()
        self._set_status("Stopping and finalizing outputs...")

    def _on_worker_finished(self, error_msg: str | None) -> None:
        self.btn_start.configure(state=tk.NORMAL)
        self.btn_pause.configure(state=tk.DISABLED, text="Pause")
        self.btn_stop.configure(state=tk.DISABLED)
        if error_msg:
            messagebox.showerror("Pose-CUDA Error", error_msg)

    def _set_status(self, message: str) -> None:
        with self._state_lock:
            self._latest_status = message

    def _copy_latest_json(self) -> None:
        with self._state_lock:
            result = self._latest_result
        if result is None:
            return
        text = json.dumps(result.to_dict(), indent=2)
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self._set_status("Copied latest frame skeleton JSON to clipboard.")

    def _schedule_ui_refresh(self) -> None:
        if self._closing:
            return
        frame_to_draw: np.ndarray | None = None
        result_to_paint: FramePoseResult | None = None
        stats: PipelineStats | None = None
        status_text: str | None = None
        worker_done = False
        worker_error: str | None = None

        with self._state_lock:
            if self._frame_dirty and self._latest_frame_bgr is not None:
                frame_to_draw = self._latest_frame_bgr
                self._frame_dirty = False
            if self._json_dirty and self._latest_result is not None:
                now = time.perf_counter()
                if now - self._last_json_paint >= 0.25:
                    result_to_paint = self._latest_result
                    self._json_dirty = False
                    self._last_json_paint = now
            stats = self._latest_stats
            status_text = self._latest_status
            if self._worker_done_flag:
                worker_done = True
                worker_error = self._worker_error
                self._worker_done_flag = False

        if status_text is not None:
            self.var_status_bar.set(status_text)

        if stats is not None:
            self.var_badge_device.set(stats.provider_label)
            self.var_stat_fps.set(f"FPS: {stats.fps:.1f}")
            self.var_stat_infer.set(f"Infer: {stats.last_inference_ms:.1f} ms")
            self.var_stat_people.set(f"People: {stats.current_people}")
            if stats.total_frames:
                self.var_stat_frames.set(f"Frames: {stats.frames_processed}/{stats.total_frames}")
                self.progress.configure(value=(stats.progress or 0.0) * 100.0)
            else:
                self.var_stat_frames.set(f"Frames: {stats.frames_processed}")

        if frame_to_draw is not None:
            self._paint_canvas(frame_to_draw)

        if result_to_paint is not None:
            self._paint_json(result_to_paint.to_dict())

        if worker_done:
            self._on_worker_finished(worker_error)

        if not self._closing:
            self._refresh_after_id = self.root.after(25, self._schedule_ui_refresh)

    def _paint_canvas(self, frame_bgr: np.ndarray) -> None:
        cw = max(2, self.canvas.winfo_width())
        ch = max(2, self.canvas.winfo_height())
        fh, fw = frame_bgr.shape[:2]
        scale = min(cw / float(fw), ch / float(fh))
        new_w = max(1, int(fw * scale))
        new_h = max(1, int(fh * scale))

        if (new_w, new_h) != (fw, fh):
            interp = (
                cv2.INTER_AREA
                if (new_w < fw and fw * fh <= 1920 * 1080)
                else cv2.INTER_LINEAR
            )
            resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=interp)
        else:
            resized = frame_bgr
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

        pil_img = Image.fromarray(rgb)
        self._photo_image = ImageTk.PhotoImage(image=pil_img)
        self.canvas.delete("all")
        self.canvas.create_image(cw // 2, ch // 2, image=self._photo_image, anchor=tk.CENTER)

    def _paint_json(self, result_dict: dict[str, Any]) -> None:
        compact_view = {
            "frame_index": result_dict.get("frame_index"),
            "timestamp_sec": result_dict.get("timestamp_sec"),
            "inference_ms": result_dict.get("inference_ms"),
            "person_count": result_dict.get("person_count"),
            "people": result_dict.get("people", []),
        }
        rendered = json.dumps(compact_view, indent=2)
        self.txt_json.configure(state=tk.NORMAL)
        self.txt_json.delete("1.0", tk.END)
        self.txt_json.insert("1.0", rendered)
        self.txt_json.configure(state=tk.DISABLED)

    def _on_close(self) -> None:
        self._closing = True
        if self._refresh_after_id is not None:
            try:
                self.root.after_cancel(self._refresh_after_id)
            except tk.TclError:
                pass
            self._refresh_after_id = None
        self._stop_event.set()
        self._pause_event.clear()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=2.0)
        self.root.destroy()


def launch_gui() -> None:
    """Start the Pose-CUDA desktop GUI event loop."""
    root = tk.Tk()
    PoseDesktopApp(root)
    root.mainloop()

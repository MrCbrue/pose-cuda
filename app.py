"""Convenience launcher for Pose-CUDA (runs desktop GUI with no arguments, or full CLI)."""

from pose_cuda.cli import main

if __name__ == "__main__":
    raise SystemExit(main())

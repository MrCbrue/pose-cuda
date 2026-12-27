# Contributing

Contributions are welcome!

## Development Setup

```bash
python -m venv .venv
# Activate venv, then install core + dev tools:
pip install -r requirements.txt
pip install -e ".[dev]" --no-deps
```

If developing on a machine without an NVIDIA GPU, you can install `onnxruntime` (CPU) or `requirements-directml.txt` (Windows AMD/Intel) and run the full test suite — NVIDIA CUDA and TensorRT code paths are covered by mocked unit tests alongside real ONNX inference integration tests.

## Running Tests

```bash
pytest -v
```

## Guidelines

- Keep `models/*.onnx`, `trt_cache/`, `outputs/`, and local virtual environments out of commits.
- Make sure `pytest -v` passes on both CPU-only and GPU environments before opening a pull request.

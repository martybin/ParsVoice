"""Tests for environment diagnostics."""

import parsvoice
from parsvoice.cli import main
from parsvoice.utils.environment import (
    DiagnosticReport,
    MatmulProbe,
    collect_diagnostics,
    format_bytes,
    format_report,
    parse_meminfo,
    probe_matmul,
)


def _probe(**overrides: object) -> MatmulProbe:
    values: dict[str, object] = {
        "device": "cuda:0",
        "dtype": "float32",
        "size": 8,
        "finite": True,
        "elapsed_ms": 0.1,
        "peak_allocated_bytes": 1024,
        "peak_reserved_bytes": 2048,
    }
    values.update(overrides)
    return MatmulProbe(**values)  # type: ignore[arg-type]


def _report(**overrides: object) -> DiagnosticReport:
    values: dict[str, object] = {
        "python_version": "3.14.4",
        "executable": "/tmp/python",
        "virtual_env": "/tmp/.venv",
        "torch_version": "2.15.0+cu132",
        "torch_cuda_version": "13.2",
        "cuda_available": True,
        "gpu_name": "Example GPU",
        "gpu_total_bytes": 8 * 1024**3,
        "compute_capability": "12.0",
        "bf16_supported": True,
        "float_matmul": _probe(),
        "bf16_matmul": _probe(dtype="bfloat16"),
        "ram_total_bytes": 32 * 1024**3,
        "ram_available_bytes": 16 * 1024**3,
        "disk_total_bytes": 256 * 1024**3,
        "disk_free_bytes": 64 * 1024**3,
        "ffmpeg": None,
        "nvidia_driver": "595.112.07",
        "nvidia_smi_gpu": "Example GPU",
        "nvidia_smi_memory": "8151 MiB",
        "warnings": ("FFmpeg is not on PATH.",),
    }
    values.update(overrides)
    return DiagnosticReport(**values)  # type: ignore[arg-type]


def test_parse_meminfo_converts_kib_to_bytes() -> None:
    total, available = parse_meminfo("MemTotal:       1024 kB\nMemAvailable:   512 kB\n")
    assert total == 1024 * 1024
    assert available == 512 * 1024


def test_parse_meminfo_ignores_malformed_lines() -> None:
    total, available = parse_meminfo("MemTotal: not-a-number\nno-separator\n")
    assert total is None
    assert available is None


def test_format_bytes() -> None:
    assert format_bytes(None) == "n/a"
    assert format_bytes(1536 * 1024) == "1.5 MiB"
    assert format_bytes(3 * 1024**3) == "3.00 GiB"


def test_report_fails_without_torch() -> None:
    assert _report(torch_version=None, cuda_available=False).ok is False


def test_report_fails_when_cuda_product_is_not_finite() -> None:
    report = _report(float_matmul=_probe(finite=False))
    assert report.ok is False
    text = format_report(report)
    assert "Status: failed" in text


def test_report_ok_includes_warning_without_failing() -> None:
    text = format_report(_report())
    assert "Status: ok" in text
    assert "FFmpeg is not on PATH." in text
    assert "shape=8x8" in text


def test_cpu_matmul_is_finite() -> None:
    probe = probe_matmul(device="cpu", size=8)
    assert probe.finite
    assert probe.shape == (8, 8)
    assert probe.elapsed_ms is None


def test_collect_diagnostics_sees_this_project() -> None:
    report = collect_diagnostics(matmul_size=64)
    assert report.python_version
    assert report.torch_version is not None
    assert "cu132" in report.torch_version
    assert report.torch_cuda_version is not None
    assert report.torch_cuda_version.startswith("13.2")
    assert report.cuda_available
    assert report.gpu_name is not None
    assert "5070" in report.gpu_name
    assert report.bf16_supported
    assert report.float_matmul is not None
    assert report.float_matmul.finite
    assert report.float_matmul.shape == (64, 64)
    assert report.bf16_matmul is not None
    assert report.bf16_matmul.finite
    assert report.ram_total_bytes is not None
    assert report.disk_free_bytes > 0
    assert report.virtual_env is not None
    assert report.virtual_env.endswith(".venv")
    assert report.float_matmul.peak_allocated_bytes is not None
    assert report.float_matmul.peak_allocated_bytes > 0
    assert report.ok


def test_doctor_command(capsys) -> None:
    exit_code = main(["doctor"])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "ParsVoice environment diagnostics" in captured.out
    assert "Status: ok" in captured.out
    assert parsvoice.__version__ == "0.0.1"

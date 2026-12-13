"""Local environment diagnostics.

The CUDA probe multiplies two square matrices. For an ``n x n`` pair the
product has shape ``(n, n)``. A naive algorithm performs ``n**3``
multiplications; this probe only checks that the installed PyTorch build can
execute that operation and return finite values. One elapsed-time sample is
not a GPU benchmark.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

_KIB = 1024
_MIB = 1024**2
_GIB = 1024**3


@dataclass(frozen=True)
class MatmulProbe:
    """Result of one matrix-multiplication smoke test."""

    device: str
    dtype: str
    size: int
    finite: bool
    elapsed_ms: float | None
    peak_allocated_bytes: int | None
    peak_reserved_bytes: int | None

    @property
    def shape(self) -> tuple[int, int]:
        return (self.size, self.size)


@dataclass(frozen=True)
class DiagnosticReport:
    """Snapshot of the machine and Python environment."""

    python_version: str
    executable: str
    virtual_env: str | None
    torch_version: str | None
    torch_cuda_version: str | None
    cuda_available: bool
    gpu_name: str | None
    gpu_total_bytes: int | None
    compute_capability: str | None
    bf16_supported: bool
    float_matmul: MatmulProbe | None
    bf16_matmul: MatmulProbe | None
    ram_total_bytes: int | None
    ram_available_bytes: int | None
    disk_total_bytes: int
    disk_free_bytes: int
    ffmpeg: str | None
    nvidia_driver: str | None
    nvidia_smi_gpu: str | None
    nvidia_smi_memory: str | None
    warnings: tuple[str, ...]

    @property
    def ok(self) -> bool:
        """Return whether the diagnostic found a usable PyTorch install.

        CUDA is optional for the process exit code. When CUDA is present, the
        floating-point product must be finite. When BF16 is reported as
        supported, its product must be finite too.
        """
        if self.torch_version is None:
            return False
        if not self.cuda_available:
            return True
        if self.float_matmul is None or not self.float_matmul.finite:
            return False
        if self.bf16_supported and (self.bf16_matmul is None or not self.bf16_matmul.finite):
            return False
        return True


def format_bytes(num_bytes: int | None) -> str:
    """Format a byte count in GiB or MiB."""
    if num_bytes is None:
        return "n/a"
    if abs(num_bytes) >= _GIB:
        return f"{num_bytes / _GIB:.2f} GiB"
    return f"{num_bytes / _MIB:.1f} MiB"


def parse_meminfo(text: str) -> tuple[int | None, int | None]:
    """Parse ``MemTotal`` and ``MemAvailable`` from Linux ``/proc/meminfo`` text.

    Values in that file are kilobytes. The returned pair is ``(total, available)``
    in bytes.
    """
    values: dict[str, int] = {}
    for line in text.splitlines():
        key, separator, rest = line.partition(":")
        if not separator:
            continue
        parts = rest.split()
        if not parts:
            continue
        try:
            values[key] = int(parts[0]) * _KIB
        except ValueError:
            continue
    return values.get("MemTotal"), values.get("MemAvailable")


def read_linux_memory() -> tuple[int | None, int | None]:
    """Read total and available RAM on Linux."""
    path = Path("/proc/meminfo")
    if not path.is_file():
        return None, None
    return parse_meminfo(path.read_text(encoding="utf-8"))


def detect_virtual_env() -> str | None:
    """Return the active virtual environment, including an unactivated venv interpreter.

    ``VIRTUAL_ENV`` is set by shell activation. Invoking ``.venv/bin/python``
    directly does not set it, but ``sys.prefix`` still points at the environment.
    """
    configured = os.environ.get("VIRTUAL_ENV")
    if configured:
        return configured
    if sys.prefix != sys.base_prefix:
        return sys.prefix
    return None


def _run_command(
    command: list[str],
    timeout: float = 10,
) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None


def ffmpeg_version() -> str | None:
    """Return the first line of ``ffmpeg -version``, or ``None`` when absent."""
    if shutil.which("ffmpeg") is None:
        return None
    completed = _run_command(["ffmpeg", "-version"])
    if completed is None or completed.returncode != 0:
        return None
    first = completed.stdout.splitlines()
    return first[0].strip() if first else None


def nvidia_smi_summary() -> tuple[str | None, str | None, str | None]:
    """Return ``(driver, gpu name, memory.total)`` from ``nvidia-smi``.

    Missing or failing ``nvidia-smi`` yields three ``None`` values. This does
    not change the driver.
    """
    if shutil.which("nvidia-smi") is None:
        return None, None, None
    completed = _run_command(
        [
            "nvidia-smi",
            "--query-gpu=driver_version,name,memory.total",
            "--format=csv,noheader",
        ]
    )
    if completed is None or completed.returncode != 0:
        return None, None, None
    line = completed.stdout.strip().splitlines()
    if not line:
        return None, None, None
    parts = [part.strip() for part in line[0].split(",")]
    if len(parts) < 3:
        return None, None, None
    return parts[0], parts[1], parts[2]


def probe_matmul(*, device: str, size: int = 256, dtype_name: str = "float32") -> MatmulProbe:
    """Multiply two random ``size x size`` matrices and check the product.

    On CUDA, one untimed product warms the kernel launch path. The reported
    elapsed time is the following product only. Peak memory is the caching
    allocator's high-water mark for the process and includes the CUDA context,
    so it is larger than the three matrices alone.
    """
    if size < 1:
        raise ValueError("size must be positive")

    import torch

    dtype = getattr(torch, dtype_name)
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
        # Drop unused cached blocks so this probe does not inherit an earlier peak.
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    left = torch.randn(size, size, device=device, dtype=dtype)
    right = torch.randn(size, size, device=device, dtype=dtype)
    warmup = left @ right
    del warmup

    elapsed_ms: float | None = None
    if device == "cuda":
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start.record()
        product = left @ right
        end.record()
        torch.cuda.synchronize()
        elapsed_ms = float(start.elapsed_time(end))
        peak_allocated: int | None = int(torch.cuda.max_memory_allocated())
        peak_reserved: int | None = int(torch.cuda.max_memory_reserved())
    else:
        product = left @ right
        peak_allocated = None
        peak_reserved = None

    finite = bool(product.shape == (size, size) and torch.isfinite(product).all().item())
    return MatmulProbe(
        device=str(product.device),
        dtype=dtype_name,
        size=size,
        finite=finite,
        elapsed_ms=elapsed_ms,
        peak_allocated_bytes=peak_allocated,
        peak_reserved_bytes=peak_reserved,
    )


def collect_diagnostics(*, matmul_size: int = 256, root: Path | None = None) -> DiagnosticReport:
    """Collect a diagnostic snapshot without modifying installed software."""
    warnings: list[str] = []
    ram_total, ram_available = read_linux_memory()
    if ram_total is None:
        warnings.append("RAM figures are unavailable because /proc/meminfo could not be read.")

    disk_root = Path.cwd() if root is None else root
    disk = shutil.disk_usage(disk_root)
    ffmpeg = ffmpeg_version()
    if ffmpeg is None:
        warnings.append(
            "FFmpeg is not on PATH. Phase 00 does not install it. Later audio phases need it."
        )

    driver, smi_gpu, smi_memory = nvidia_smi_summary()
    torch_version: str | None = None
    torch_cuda_version: str | None = None
    cuda_available = False
    gpu_name: str | None = None
    gpu_total_bytes: int | None = None
    compute_capability: str | None = None
    bf16_supported = False
    float_probe: MatmulProbe | None = None
    bf16_probe: MatmulProbe | None = None

    try:
        import torch
    except ImportError:
        warnings.append("PyTorch is not installed in this interpreter.")
    else:
        torch_version = torch.__version__
        torch_cuda_version = torch.version.cuda
        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            properties = torch.cuda.get_device_properties(0)
            gpu_name = str(properties.name)
            gpu_total_bytes = int(properties.total_memory)
            compute_capability = f"{properties.major}.{properties.minor}"
            bf16_supported = bool(torch.cuda.is_bf16_supported())
            if not bf16_supported:
                warnings.append("This GPU does not report BF16 support.")
            try:
                float_probe = probe_matmul(device="cuda", size=matmul_size, dtype_name="float32")
            except Exception as exc:
                warnings.append(f"Float32 CUDA matmul failed: {exc}")
            if bf16_supported:
                try:
                    bf16_probe = probe_matmul(
                        device="cuda",
                        size=matmul_size,
                        dtype_name="bfloat16",
                    )
                except Exception as exc:
                    warnings.append(f"BF16 CUDA matmul failed: {exc}")
            if float_probe is not None and not float_probe.finite:
                warnings.append("Float32 CUDA matmul returned a non-finite value.")
            if bf16_probe is not None and not bf16_probe.finite:
                warnings.append("BF16 CUDA matmul returned a non-finite value.")
        else:
            warnings.append("CUDA is not available to this PyTorch build.")

    return DiagnosticReport(
        python_version=sys.version.split()[0],
        executable=sys.executable,
        virtual_env=detect_virtual_env(),
        torch_version=torch_version,
        torch_cuda_version=torch_cuda_version,
        cuda_available=cuda_available,
        gpu_name=gpu_name,
        gpu_total_bytes=gpu_total_bytes,
        compute_capability=compute_capability,
        bf16_supported=bf16_supported,
        float_matmul=float_probe,
        bf16_matmul=bf16_probe,
        ram_total_bytes=ram_total,
        ram_available_bytes=ram_available,
        disk_total_bytes=disk.total,
        disk_free_bytes=disk.free,
        ffmpeg=ffmpeg,
        nvidia_driver=driver,
        nvidia_smi_gpu=smi_gpu,
        nvidia_smi_memory=smi_memory,
        warnings=tuple(warnings),
    )


def _probe_line(label: str, probe: MatmulProbe | None) -> str:
    if probe is None:
        return f"{label}: not run"
    elapsed = "n/a" if probe.elapsed_ms is None else f"{probe.elapsed_ms:.3f} ms"
    state = "ok" if probe.finite else "failed"
    return (
        f"{label}: {state}  shape={probe.size}x{probe.size}  "
        f"dtype={probe.dtype}  elapsed={elapsed}  "
        f"peak_allocated={format_bytes(probe.peak_allocated_bytes)}  "
        f"peak_reserved={format_bytes(probe.peak_reserved_bytes)}"
    )


def format_report(report: DiagnosticReport) -> str:
    """Render a diagnostic report as plain text."""
    virtual_env = report.virtual_env or "not activated"
    torch_version = report.torch_version or "not installed"
    torch_cuda = report.torch_cuda_version or "n/a"
    lines = [
        "ParsVoice environment diagnostics",
        f"Python: {report.python_version} ({report.executable})",
        f"Virtual env: {virtual_env}",
        f"PyTorch: {torch_version}",
        f"PyTorch CUDA: {torch_cuda}",
        f"CUDA available: {'yes' if report.cuda_available else 'no'}",
        f"GPU: {report.gpu_name or 'n/a'}",
        f"GPU total memory: {format_bytes(report.gpu_total_bytes)}",
        f"Compute capability: {report.compute_capability or 'n/a'}",
        f"BF16 supported: {'yes' if report.bf16_supported else 'no'}",
        _probe_line("Float32 matmul", report.float_matmul),
        _probe_line("BF16 matmul", report.bf16_matmul),
        f"RAM total: {format_bytes(report.ram_total_bytes)}",
        f"RAM available: {format_bytes(report.ram_available_bytes)}",
        f"Disk total: {format_bytes(report.disk_total_bytes)}",
        f"Disk free: {format_bytes(report.disk_free_bytes)}",
        f"FFmpeg: {report.ffmpeg or 'not found'}",
        f"NVIDIA driver: {report.nvidia_driver or 'n/a'}",
        f"nvidia-smi GPU: {report.nvidia_smi_gpu or 'n/a'}",
        f"nvidia-smi memory.total: {report.nvidia_smi_memory or 'n/a'}",
    ]
    if report.warnings:
        lines.append("Warnings:")
        lines.extend(f"- {warning}" for warning in report.warnings)
    lines.append(f"Status: {'ok' if report.ok else 'failed'}")
    return "\n".join(lines)


def run_doctor() -> int:
    """Print the diagnostic report and return ``0`` when it is usable."""
    report = collect_diagnostics()
    print(format_report(report))
    return 0 if report.ok else 1

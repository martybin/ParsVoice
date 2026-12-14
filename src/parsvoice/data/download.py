"""Resumable HTTP downloads.

A partial file is continued with an HTTP Range request. A ``206`` response is
appended. A ``200`` response means the server ignored the range, so the local
file is replaced. When ``expected_sha256`` is set, a file that already matches
is left untouched. This client does not extract archives and does not choose
which upstream dataset to fetch.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from urllib.request import Request, urlopen


@dataclass(frozen=True)
class DownloadResult:
    """Outcome of one file download."""

    path: Path
    num_bytes: int
    sha256: str
    resumed: bool
    skipped: bool


def download_file(
    url: str,
    destination: str | Path,
    *,
    expected_sha256: str | None = None,
    chunk_size: int = 65536,
    timeout: float = 30.0,
) -> DownloadResult:
    """Download ``url`` to ``destination``, resuming a partial file when possible."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    if expected_sha256 is not None and path.is_file() and _sha256(path) == expected_sha256:
        return DownloadResult(
            path=path,
            num_bytes=path.stat().st_size,
            sha256=expected_sha256,
            resumed=False,
            skipped=True,
        )

    existing = path.stat().st_size if path.is_file() else 0
    request = Request(url)
    if existing:
        request.add_header("Range", f"bytes={existing}-")
    resumed = False
    with urlopen(request, timeout=timeout) as response:
        status = int(getattr(response, "status", 200))
        if status == 206 and existing:
            mode = "ab"
            resumed = True
        elif status == 200:
            mode = "wb"
        else:
            raise RuntimeError(f"Unexpected HTTP status {status} for {url}")
        with path.open(mode) as handle:
            while True:
                chunk = response.read(chunk_size)
                if not chunk:
                    break
                handle.write(chunk)
    digest = _sha256(path)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {path}: {digest} != {expected_sha256}")
    return DownloadResult(
        path=path,
        num_bytes=path.stat().st_size,
        sha256=digest,
        resumed=resumed,
        skipped=False,
    )


def _sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()

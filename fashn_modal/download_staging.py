"""Safe, process-local staging for authenticated Studio recovery downloads.

The persistent Modal Volume remains read-only during recovery. A recovered PNG
is copied into this Studio container so Gradio can serve it from the same web
process that authenticated the user.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import tempfile
import time


_TEST_ID = re.compile(r"[0-9a-f]{32}\Z")
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class DownloadStagingError(ValueError):
    """Raised when a local recovery download cannot be staged safely."""


@dataclass(frozen=True)
class StagedDownload:
    """Integrity metadata for one process-local recovery download."""

    path: Path
    sha256: str
    size_bytes: int


def recovery_filename(test_id: str) -> str:
    """Return the only filename allowed for a recovered test result."""

    if not isinstance(test_id, str) or _TEST_ID.fullmatch(test_id) is None:
        raise DownloadStagingError(
            "Test ID must contain exactly 32 lowercase hexadecimal characters."
        )
    return f"{test_id}-recovered-result.png"


def _prepare_root(root: Path | str) -> Path:
    candidate = Path(root)
    if candidate.is_symlink():
        raise DownloadStagingError("The recovery download directory is not safe.")
    candidate.mkdir(parents=True, exist_ok=True)
    return candidate.resolve()


def _target_for(root: Path | str, test_id: str) -> tuple[Path, Path]:
    filename = recovery_filename(test_id)
    safe_root = _prepare_root(root)
    test_dir = safe_root / test_id
    if test_dir.is_symlink():
        raise DownloadStagingError("The recovery download directory is not safe.")
    test_dir.mkdir(mode=0o700, exist_ok=True)
    resolved_test_dir = test_dir.resolve()
    if resolved_test_dir.parent != safe_root:
        raise DownloadStagingError("The recovery download path escaped its staging root.")
    return safe_root, resolved_test_dir / filename


def stage_recovery_download(
    root: Path | str,
    test_id: str,
    payload: bytes,
    *,
    max_bytes: int,
) -> StagedDownload:
    """Atomically stage unchanged PNG bytes in a controlled local directory."""

    if not isinstance(max_bytes, int) or isinstance(max_bytes, bool) or max_bytes <= 0:
        raise DownloadStagingError("The recovery download size limit is invalid.")
    if not isinstance(payload, bytes):
        raise DownloadStagingError("The recovered result did not contain PNG bytes.")
    if not payload or len(payload) > max_bytes:
        raise DownloadStagingError("The recovered PNG has an invalid size.")
    if not payload.startswith(_PNG_SIGNATURE):
        raise DownloadStagingError("The recovered result is not a PNG image.")

    _, target = _target_for(root, test_id)
    handle, temporary_name = tempfile.mkstemp(
        prefix=f".{test_id}-",
        suffix=".tmp",
        dir=target.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise

    digest = hashlib.sha256(payload).hexdigest()
    staged = StagedDownload(path=target, sha256=digest, size_bytes=len(payload))
    validate_staged_recovery_download(root, staged.path, digest)
    return staged


def validate_staged_recovery_download(
    root: Path | str,
    path: Path | str,
    expected_sha256: str,
) -> StagedDownload:
    """Validate containment, filename, type, and byte integrity before serving."""

    safe_root = _prepare_root(root)
    candidate = Path(path)
    if candidate.is_symlink() or not candidate.is_file():
        raise DownloadStagingError(
            "The recovered download expired. Click Recover Result again."
        )
    resolved = candidate.resolve()
    if len(resolved.parents) < 2 or resolved.parents[1] != safe_root:
        raise DownloadStagingError("The recovery download path is not allowed.")
    test_id = resolved.parent.name
    if resolved.name != recovery_filename(test_id):
        raise DownloadStagingError("The recovery download filename is not allowed.")

    payload = resolved.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != expected_sha256:
        raise DownloadStagingError("The recovered download failed its integrity check.")
    if not payload.startswith(_PNG_SIGNATURE):
        raise DownloadStagingError("The staged download is not a PNG image.")
    return StagedDownload(path=resolved, sha256=digest, size_bytes=len(payload))


def cleanup_expired_recovery_downloads(
    root: Path | str,
    *,
    max_age_seconds: int,
    now: float | None = None,
) -> int:
    """Delete only expired, fixed-name recovery copies from this container."""

    if max_age_seconds <= 0:
        raise DownloadStagingError("Download lifetime must be positive.")
    safe_root = _prepare_root(root)
    cutoff = (time.time() if now is None else now) - max_age_seconds
    removed = 0
    for test_dir in safe_root.iterdir():
        if _TEST_ID.fullmatch(test_dir.name) is None:
            continue
        if test_dir.is_symlink() or not test_dir.is_dir():
            continue
        target = test_dir / recovery_filename(test_dir.name)
        if target.is_symlink() or not target.is_file():
            continue
        if target.stat().st_mtime >= cutoff:
            continue
        target.unlink()
        try:
            test_dir.rmdir()
        except OSError:
            pass
        removed += 1
    return removed

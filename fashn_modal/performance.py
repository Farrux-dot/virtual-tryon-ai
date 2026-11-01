"""CPU-only performance calculations for asynchronous FASHN jobs.

The helpers in this module never import Modal, invoke the GPU backend, or
change an existing job/result record.  Optional history is written to a
separate append-only namespace so evaluation timing evidence can survive a
Studio container restart without altering the source records.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Mapping

from .async_jobs import validate_job_id


PERFORMANCE_HISTORY_NAMESPACE = "studio_performance_v1"
PERFORMANCE_HISTORY_VERSION = 1
DEFAULT_DELAY_WARNING_MINUTES = (2.0, 5.0, 15.0)
SOURCE_RE = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")


class PerformanceRecordError(RuntimeError):
    """A performance setting or history record is invalid or unsafe."""


@dataclass(frozen=True)
class DelayThresholds:
    notice_seconds: float
    warning_seconds: float
    critical_seconds: float

    @classmethod
    def from_minutes(cls, values: tuple[float, float, float]) -> "DelayThresholds":
        if len(values) != 3:
            raise PerformanceRecordError("Exactly three delay thresholds are required.")
        try:
            seconds = tuple(float(value) * 60.0 for value in values)
        except (TypeError, ValueError) as error:
            raise PerformanceRecordError("Delay thresholds must be numbers.") from error
        if not all(math.isfinite(value) and value > 0 for value in seconds):
            raise PerformanceRecordError("Delay thresholds must be positive finite values.")
        if not seconds[0] < seconds[1] < seconds[2]:
            raise PerformanceRecordError("Delay thresholds must increase from low to high.")
        return cls(*seconds)

    def level(self, seconds: float | None) -> str:
        if seconds is None:
            return "unavailable"
        if seconds >= self.critical_seconds:
            return "critical"
        if seconds >= self.warning_seconds:
            return "warning"
        if seconds >= self.notice_seconds:
            return "notice"
        return "normal"


DEFAULT_DELAY_THRESHOLDS = DelayThresholds.from_minutes(
    DEFAULT_DELAY_WARNING_MINUTES
)


def parse_delay_thresholds(value: str | None) -> DelayThresholds:
    """Parse three comma-separated minute thresholds, defaulting to 2, 5, 15."""

    if value is None or not str(value).strip():
        return DEFAULT_DELAY_THRESHOLDS
    pieces = tuple(piece.strip() for piece in str(value).split(","))
    if len(pieces) != 3:
        raise PerformanceRecordError(
            "FASHN_DELAY_WARNING_MINUTES must contain three comma-separated values."
        )
    try:
        minutes = tuple(float(piece) for piece in pieces)
    except ValueError as error:
        raise PerformanceRecordError(
            "FASHN_DELAY_WARNING_MINUTES contains a non-numeric value."
        ) from error
    return DelayThresholds.from_minutes(minutes)  # type: ignore[arg-type]


def _parse_utc(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _seconds_between(start: Any, end: Any) -> float | None:
    first = _parse_utc(start)
    second = _parse_utc(end)
    if first is None or second is None or second < first:
        return None
    return round((second - first).total_seconds(), 3)


def _finite_nonnegative(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    converted = float(value)
    if not math.isfinite(converted) or converted < 0:
        return None
    return round(converted, 3)


def _measurement(
    record: Mapping[str, Any],
    name: str,
    start_field: str,
    end_field: str,
) -> tuple[float | None, str | None]:
    timing = record.get("timing")
    if isinstance(timing, Mapping):
        value = _finite_nonnegative(timing.get(name))
        if value is not None:
            return value, f"job.timing.{name}"
    value = _seconds_between(record.get(start_field), record.get(end_field))
    if value is not None:
        return value, f"{start_field} to {end_field}"
    return None, None


def build_performance_snapshot(
    record: Mapping[str, Any],
    *,
    observed_at_utc: str | None = None,
    recovery_duration_seconds: float | None = None,
    thresholds: DelayThresholds = DEFAULT_DELAY_THRESHOLDS,
) -> dict[str, Any]:
    """Calculate only measurements supported by timestamps or saved durations."""

    job_id = validate_job_id(record.get("job_id"))
    observed = observed_at_utc or datetime.now(timezone.utc).isoformat()
    if _parse_utc(observed) is None:
        raise PerformanceRecordError("The observation timestamp is invalid.")

    scheduling, scheduling_source = _measurement(
        record,
        "scheduling_seconds",
        "submitted_at_utc",
        "started_at_utc",
    )
    execution, execution_source = _measurement(
        record,
        "execution_seconds",
        "started_at_utc",
        "finished_at_utc",
    )

    state = str(record.get("state", "Unknown"))
    terminal_end = record.get("finished_at_utc") if state in {"Completed", "Failed", "Cancelled"} else None
    total_end = terminal_end or observed
    total_elapsed = _seconds_between(record.get("submitted_at_utc"), total_end)
    total_source = (
        "submitted_at_utc to finished_at_utc"
        if terminal_end is not None and total_elapsed is not None
        else (
            "submitted_at_utc to observation time"
            if total_elapsed is not None
            else None
        )
    )

    backend_metadata = record.get("backend_metadata")
    if not isinstance(backend_metadata, Mapping):
        backend_metadata = {}
    pipeline = _finite_nonnegative(backend_metadata.get("duration_seconds"))
    pipeline_source = "backend_metadata.duration_seconds" if pipeline is not None else None

    modal_timing = record.get("modal_timing")
    if not isinstance(modal_timing, Mapping):
        modal_timing = {}
    backend_startup = _finite_nonnegative(modal_timing.get("startup_time_seconds"))
    startup_source = (
        "modal_timing.startup_time_seconds" if backend_startup is not None else None
    )

    recovery = _finite_nonnegative(recovery_duration_seconds)
    recovery_source = "Studio recovery timer" if recovery is not None else None

    warning_basis_seconds = scheduling
    warning_basis = "verified scheduling wait"
    if warning_basis_seconds is None and state in {"Pending", "Running"}:
        warning_basis_seconds = _seconds_between(record.get("submitted_at_utc"), observed)
        warning_basis = "elapsed wait at observation time"
    warning_level = thresholds.level(warning_basis_seconds)

    thresholds_minutes = {
        "notice": thresholds.notice_seconds / 60.0,
        "warning": thresholds.warning_seconds / 60.0,
        "critical": thresholds.critical_seconds / 60.0,
    }
    warning_messages = {
        "unavailable": "Delay warning unavailable because no supported wait timestamp exists.",
        "normal": "Delay is below the 2-minute notice threshold.",
        "notice": "Delay reached the 2-minute notice threshold.",
        "warning": "Delay reached the 5-minute warning threshold.",
        "critical": "Delay reached the 15-minute critical threshold.",
    }

    missing = []
    if scheduling is None:
        missing.append("scheduling wait")
    if execution is None:
        missing.append("execution duration")
    if backend_startup is None:
        missing.append("backend startup")
    if recovery is None:
        missing.append("result recovery")

    return {
        "version": PERFORMANCE_HISTORY_VERSION,
        "job_id": job_id,
        "state": state,
        "observed_at_utc": observed,
        "measurements": {
            "scheduling_seconds": scheduling,
            "execution_seconds": execution,
            "total_elapsed_seconds": total_elapsed,
            "pipeline_seconds": pipeline,
            "backend_startup_seconds": backend_startup,
            "recovery_seconds": recovery,
        },
        "sources": {
            "scheduling_seconds": scheduling_source,
            "execution_seconds": execution_source,
            "total_elapsed_seconds": total_source,
            "pipeline_seconds": pipeline_source,
            "backend_startup_seconds": startup_source,
            "recovery_seconds": recovery_source,
        },
        "delay_warning": {
            "level": warning_level,
            "basis": warning_basis,
            "seconds": warning_basis_seconds,
            "thresholds_minutes": thresholds_minutes,
            "message": warning_messages[warning_level],
        },
        "modal_call_stale": bool(record.get("modal_call_stale")),
        "missing_measurements": missing,
    }


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "unavailable"
    total = float(seconds)
    if total < 60:
        return f"{total:.1f} seconds"
    minutes, remainder = divmod(total, 60)
    if minutes < 60:
        return f"{int(minutes)} minutes {remainder:.1f} seconds"
    hours, minutes = divmod(int(minutes), 60)
    return f"{hours} hours {minutes} minutes {remainder:.1f} seconds"


def performance_status_text(snapshot: Mapping[str, Any]) -> str:
    measurements = snapshot.get("measurements")
    if not isinstance(measurements, Mapping):
        raise PerformanceRecordError("Performance measurements are missing.")
    warning = snapshot.get("delay_warning")
    if not isinstance(warning, Mapping):
        raise PerformanceRecordError("Delay warning information is missing.")
    lines = [
        "### Verified performance",
        f"- Scheduling wait: {format_duration(measurements.get('scheduling_seconds'))}",
        f"- Execution duration: {format_duration(measurements.get('execution_seconds'))}",
        f"- Total elapsed time: {format_duration(measurements.get('total_elapsed_seconds'))}",
        f"- Pipeline duration: {format_duration(measurements.get('pipeline_seconds'))}",
        f"- Backend startup: {format_duration(measurements.get('backend_startup_seconds'))}",
        f"- Result recovery: {format_duration(measurements.get('recovery_seconds'))}",
        "",
        f"**Delay level: {str(warning.get('level', 'unavailable')).upper()}** - "
        f"{warning.get('message', '')}",
    ]
    if snapshot.get("modal_call_stale"):
        lines.append(
            "Modal status is stale. Persistent records remain authoritative; no state was guessed."
        )
    return "\n".join(lines)


def alternative_execution_text(snapshot: Mapping[str, Any]) -> str:
    """Return advisory-only options without switching, cancelling, or submitting."""

    warning = snapshot.get("delay_warning")
    level = warning.get("level") if isinstance(warning, Mapping) else "unavailable"
    if level in {"warning", "critical"}:
        guidance = (
            "Future comparison may evaluate a reviewed L4 warm-container policy and a "
            "separately approved 24 GB execution baseline using identical inputs and settings."
        )
    elif level == "notice":
        guidance = (
            "Continue observing the L4. Compare alternatives only if repeated jobs cross the "
            "5-minute warning threshold."
        )
    else:
        guidance = "Current verified timing does not trigger an execution-alternative review."
    return (
        "### Execution options\n"
        + guidance
        + " This panel is read-only and never switches GPUs, cancels, retries, or resubmits."
    )


class PerformanceHistoryStore:
    """Append-only, duplicate-resistant performance events in a separate namespace."""

    def __init__(self, root: Path | str):
        candidate = Path(root)
        if candidate.is_symlink():
            raise PerformanceRecordError("The performance history root is not safe.")
        candidate.mkdir(parents=True, exist_ok=True)
        self.root = candidate.resolve()
        self.events_dir = self.root / "events"
        self.events_dir.mkdir(exist_ok=True)

    def _job_dir(self, job_id: Any) -> Path:
        safe_id = validate_job_id(job_id)
        candidate = self.events_dir / safe_id
        if candidate.is_symlink():
            raise PerformanceRecordError("The performance job path is not safe.")
        resolved = candidate.resolve(strict=False)
        if resolved.parent != self.events_dir.resolve():
            raise PerformanceRecordError("The performance job path escaped its root.")
        return candidate

    @staticmethod
    def _event_identity(snapshot: Mapping[str, Any], source: str) -> str:
        measurements = snapshot.get("measurements")
        warning = snapshot.get("delay_warning")
        identity = {
            "version": PERFORMANCE_HISTORY_VERSION,
            "job_id": snapshot.get("job_id"),
            "source": source,
            "state": snapshot.get("state"),
            "scheduling_seconds": measurements.get("scheduling_seconds") if isinstance(measurements, Mapping) else None,
            "execution_seconds": measurements.get("execution_seconds") if isinstance(measurements, Mapping) else None,
            "pipeline_seconds": measurements.get("pipeline_seconds") if isinstance(measurements, Mapping) else None,
            "backend_startup_seconds": measurements.get("backend_startup_seconds") if isinstance(measurements, Mapping) else None,
            "warning_level": warning.get("level") if isinstance(warning, Mapping) else None,
            "modal_call_stale": bool(snapshot.get("modal_call_stale")),
        }
        canonical = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(canonical).hexdigest()

    def record(self, snapshot: Mapping[str, Any], *, source: str) -> tuple[bool, Path]:
        safe_id = validate_job_id(snapshot.get("job_id"))
        normalized_source = str(source or "").strip().lower()
        if SOURCE_RE.fullmatch(normalized_source) is None:
            raise PerformanceRecordError("The performance event source is invalid.")
        event_id = self._event_identity(snapshot, normalized_source)
        job_dir = self._job_dir(safe_id)
        job_dir.mkdir(parents=True, exist_ok=True)
        path = job_dir / f"{event_id}.json"
        payload = {
            "version": PERFORMANCE_HISTORY_VERSION,
            "event_id": event_id,
            "source": normalized_source,
            "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
            "snapshot": dict(snapshot),
        }
        descriptor: int | None = None
        try:
            descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                descriptor = None
                json.dump(payload, stream, indent=2, sort_keys=True)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            return True, path
        except FileExistsError:
            return False, path
        finally:
            if descriptor is not None:
                os.close(descriptor)

    def list_events(self, job_id: Any) -> list[dict[str, Any]]:
        job_dir = self._job_dir(job_id)
        if not job_dir.is_dir():
            return []
        events = []
        for path in sorted(job_dir.glob("*.json")):
            if path.is_symlink() or path.stat().st_size > 256_000:
                raise PerformanceRecordError("A performance history file is unsafe.")
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError) as error:
                raise PerformanceRecordError("A performance history file is unreadable.") from error
            if not isinstance(value, dict):
                raise PerformanceRecordError("A performance history file is invalid.")
            events.append(value)
        return events

"""Persistent, CPU-only job tracking for the Studio v2 async workflow.

This module deliberately has no Modal import.  It can therefore be exercised
locally without contacting Modal or allocating a GPU.  The deployable Studio
adapts Modal's documented ``spawn/get/cancel`` calls to the small gateway
protocol defined here.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Callable, Mapping, Protocol
from uuid import uuid4

from .core import GenerationConfig, RequestValidationError, safe_error_summary
from .preprocessing import PreprocessedImage, artifact_filenames


ASYNC_JOB_NAMESPACE = "studio_jobs_v2_async"
LEGACY_RESULT_NAMESPACE = "studio_tests"
BACKEND_APP_NAME = "fashn-vton-backend"
BACKEND_FUNCTION_NAME = "generate_tryon"
CONTRACT_VERSION = "studio-v2-async-1"

JOB_STATES = frozenset({"Pending", "Running", "Completed", "Failed", "Cancelled"})
TERMINAL_STATES = frozenset({"Completed", "Failed", "Cancelled"})
JOB_ID_RE = re.compile(r"^[0-9a-f]{32}$")
REQUEST_KEY_RE = re.compile(r"^[0-9a-f]{64}$")


class JobRecordError(RuntimeError):
    """A persistent job record is missing, malformed, or unsafe."""


@dataclass(frozen=True)
class SubmissionResult:
    record: dict[str, Any]
    created: bool


@dataclass(frozen=True)
class CallPoll:
    """Normalized result of a non-blocking Modal FunctionCall check."""

    kind: str
    response: Any = None
    detail: str = ""


class AsyncCallGateway(Protocol):
    def spawn(self, *args: Any) -> str: ...

    def poll(self, call_id: str) -> CallPoll: ...

    def cancel(self, call_id: str) -> None: ...


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def validate_job_id(value: Any) -> str:
    candidate = str(value or "").strip().lower()
    if JOB_ID_RE.fullmatch(candidate) is None:
        raise RequestValidationError(
            "Job ID must contain exactly 32 lowercase hexadecimal characters."
        )
    return candidate


def _validate_request_key(value: Any) -> str:
    candidate = str(value or "").strip().lower()
    if REQUEST_KEY_RE.fullmatch(candidate) is None:
        raise JobRecordError("The request identifier is invalid.")
    return candidate


def stable_request_key(
    person: PreprocessedImage,
    garment: PreprocessedImage,
    config: GenerationConfig,
) -> str:
    """Hash the exact inputs and settings that can affect one inference."""

    payload = {
        "contract": CONTRACT_VERSION,
        "person_original_sha256": person.metadata["original_sha256"],
        "person_inference_sha256": person.metadata["inference_sha256"],
        "garment_original_sha256": garment.metadata["original_sha256"],
        "garment_inference_sha256": garment.metadata["inference_sha256"],
        "config": config.to_dict(),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(canonical).hexdigest()


def _atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(prefix=f".{path.name}-", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    _atomic_bytes(
        path,
        (json.dumps(dict(value), indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )


def _read_json(path: Path, *, maximum_bytes: int = 256_000) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise JobRecordError(f"Required job file is missing: {path.name}.")
    if path.stat().st_size > maximum_bytes:
        raise JobRecordError(f"Job file is unexpectedly large: {path.name}.")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise JobRecordError(f"Job file is unreadable: {path.name}.") from error
    if not isinstance(value, dict):
        raise JobRecordError(f"Job file has an invalid format: {path.name}.")
    return value


def _parse_utc(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)


def _seconds_between(start: Any, end: Any) -> float | None:
    first = _parse_utc(start)
    second = _parse_utc(end)
    if first is None or second is None or second < first:
        return None
    return round((second - first).total_seconds(), 3)


class JobStore:
    """Filesystem-backed job records stored in a dedicated Volume namespace."""

    def __init__(self, root: Path | str):
        candidate = Path(root)
        if candidate.is_symlink():
            raise JobRecordError("The async job storage root is not safe.")
        candidate.mkdir(parents=True, exist_ok=True)
        self.root = candidate.resolve()
        self.jobs_dir = self.root / "jobs"
        self.requests_dir = self.root / "requests"
        self.jobs_dir.mkdir(exist_ok=True)
        self.requests_dir.mkdir(exist_ok=True)

    def _job_dir(self, job_id: Any) -> Path:
        safe_id = validate_job_id(job_id)
        candidate = self.jobs_dir / safe_id
        if candidate.is_symlink():
            raise JobRecordError("The job record path is not safe.")
        resolved = candidate.resolve(strict=False)
        if resolved.parent != self.jobs_dir.resolve():
            raise JobRecordError("The job record escaped its storage root.")
        return candidate

    def _request_path(self, request_key: Any) -> Path:
        safe_key = _validate_request_key(request_key)
        return self.requests_dir / f"{safe_key}.json"

    def read(self, job_id: Any) -> dict[str, Any]:
        safe_id = validate_job_id(job_id)
        record = _read_json(self._job_dir(safe_id) / "job.json")
        if record.get("job_id") != safe_id or record.get("state") not in JOB_STATES:
            raise JobRecordError("The saved job record is inconsistent.")
        return record

    def _write(self, record: Mapping[str, Any]) -> dict[str, Any]:
        safe_id = validate_job_id(record.get("job_id"))
        normalized = dict(record)
        if normalized.get("state") not in JOB_STATES:
            raise JobRecordError("The job state is invalid.")
        normalized["updated_at_utc"] = utc_now()
        _atomic_json(self._job_dir(safe_id) / "job.json", normalized)
        return normalized

    def create_or_get(
        self,
        person: PreprocessedImage,
        garment: PreprocessedImage,
        config: GenerationConfig,
    ) -> SubmissionResult:
        request_key = stable_request_key(person, garment, config)
        request_path = self._request_path(request_key)
        if request_path.exists():
            reservation = _read_json(request_path, maximum_bytes=16_000)
            return SubmissionResult(self.read(reservation.get("job_id")), False)

        job_id = uuid4().hex
        reservation = {
            "version": 1,
            "request_key": request_key,
            "job_id": job_id,
            "reserved_at_utc": utc_now(),
        }
        request_path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(
            request_path,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            0o600,
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                json.dump(reservation, stream, indent=2, sort_keys=True)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
        except Exception:
            request_path.unlink(missing_ok=True)
            raise

        job_dir = self._job_dir(job_id)
        job_dir.mkdir(parents=False, exist_ok=False)
        for kind, image in (("person", person), ("garment", garment)):
            names = artifact_filenames(kind, image)
            _atomic_bytes(job_dir / names["original"], image.original_bytes)
            _atomic_bytes(job_dir / names["inference"], image.inference_bytes)

        submitted_at = utc_now()
        record = {
            "version": 1,
            "job_id": job_id,
            "request_key": request_key,
            "state": "Pending",
            "state_reason": "Validated and reserved; awaiting Modal submission.",
            "submitted_at_utc": submitted_at,
            "updated_at_utc": submitted_at,
            "last_verified_at_utc": submitted_at,
            "modal_call_id": None,
            "modal_call_stale": False,
            "cancel_requested_at_utc": None,
            "backend": {
                "app": BACKEND_APP_NAME,
                "function": BACKEND_FUNCTION_NAME,
                "contract": CONTRACT_VERSION,
            },
            "config": config.to_dict(),
            "inputs": {
                "person": dict(person.metadata),
                "garment": dict(garment.metadata),
            },
            "result": None,
            "timing": {
                "scheduling_seconds": None,
                "execution_seconds": None,
            },
        }
        return SubmissionResult(self._write(record), True)

    def update(self, job_id: Any, **changes: Any) -> dict[str, Any]:
        record = self.read(job_id)
        record.update(changes)
        return self._write(record)

    def attach_call(self, job_id: Any, call_id: Any) -> dict[str, Any]:
        normalized = str(call_id or "").strip()
        if not normalized:
            raise JobRecordError("Modal did not return a Function Call ID.")
        record = self.read(job_id)
        if record.get("modal_call_id") not in (None, normalized):
            raise JobRecordError("This job already references another Modal call.")
        record.update(
            {
                "modal_call_id": normalized,
                "state": "Pending",
                "state_reason": "Submitted once; waiting for a backend container.",
                "last_verified_at_utc": utc_now(),
            }
        )
        return self._write(record)

    def mark_state(
        self,
        job_id: Any,
        state: str,
        reason: str,
        *,
        metadata: Mapping[str, Any] | None = None,
        result_path: str | None = None,
    ) -> dict[str, Any]:
        if state not in JOB_STATES:
            raise JobRecordError("The requested job state is invalid.")
        record = self.read(job_id)
        previous = record["state"]
        if previous in TERMINAL_STATES and state != previous:
            raise JobRecordError(f"Terminal job {record['job_id']} cannot change state.")

        now = utc_now()
        record.update(
            {
                "state": state,
                "state_reason": str(reason)[:500],
                "last_verified_at_utc": now,
            }
        )
        if state == "Running":
            started = (metadata or {}).get("started_at_utc") or now
            record["started_at_utc"] = started
            record["timing"]["scheduling_seconds"] = _seconds_between(
                record.get("submitted_at_utc"), started
            )
        elif state in TERMINAL_STATES:
            if not record.get("started_at_utc") and (metadata or {}).get("started_at_utc"):
                record["started_at_utc"] = metadata["started_at_utc"]
                record["timing"]["scheduling_seconds"] = _seconds_between(
                    record.get("submitted_at_utc"), record["started_at_utc"]
                )
            record["finished_at_utc"] = (metadata or {}).get("completed_at_utc") or now
            if record.get("started_at_utc"):
                record["timing"]["execution_seconds"] = _seconds_between(
                    record.get("started_at_utc"), record["finished_at_utc"]
                )
            elif isinstance((metadata or {}).get("duration_seconds"), (int, float)):
                record["timing"]["execution_seconds"] = round(
                    float(metadata["duration_seconds"]), 3
                )
        if state == "Completed":
            record["result"] = {
                "path": result_path or f"{LEGACY_RESULT_NAMESPACE}/{record['job_id']}/result.png",
                "metadata": dict(metadata or {}),
            }
        if metadata:
            record["backend_metadata"] = dict(metadata)
        return self._write(record)


def probe_legacy_result(root: Path | str, job_id: Any) -> dict[str, Any] | None:
    """Inspect only the fixed legacy result path for one validated job ID."""

    safe_id = validate_job_id(job_id)
    base = Path(root)
    if base.is_symlink():
        raise JobRecordError("The legacy result root is not safe.")
    resolved_base = base.resolve(strict=False)
    record_dir = base / safe_id
    if record_dir.is_symlink() or record_dir.resolve(strict=False).parent != resolved_base:
        raise JobRecordError("The legacy result path is not safe.")
    if not record_dir.is_dir():
        return None

    metadata: dict[str, Any] = {}
    metadata_path = record_dir / "metadata.json"
    if metadata_path.is_file() and not metadata_path.is_symlink():
        try:
            if metadata_path.stat().st_size <= 256_000:
                parsed = json.loads(metadata_path.read_text(encoding="utf-8"))
                if isinstance(parsed, dict):
                    metadata = parsed
        except (OSError, UnicodeError, json.JSONDecodeError):
            metadata = {}

    result_path = record_dir / "result.png"
    result_exists = (
        result_path.is_file()
        and not result_path.is_symlink()
        and result_path.stat().st_size > 0
    )
    status = str(metadata.get("status", "")).lower()
    if result_exists and status in ("", "completed"):
        return {
            "state": "Completed",
            "reason": "Persistent result.png and completion metadata were verified.",
            "metadata": metadata,
            "result_path": f"{LEGACY_RESULT_NAMESPACE}/{safe_id}/result.png",
        }
    if status in {"started", "checkpointed", "running"}:
        return {
            "state": "Running",
            "reason": "The backend wrote a running checkpoint to persistent storage.",
            "metadata": metadata,
            "result_path": None,
        }
    if status == "failed":
        return {
            "state": "Failed",
            "reason": str(metadata.get("error", "Backend inference failed."))[:500],
            "metadata": metadata,
            "result_path": None,
        }
    if status == "cancelled":
        return {
            "state": "Cancelled",
            "reason": "The backend recorded cancellation.",
            "metadata": metadata,
            "result_path": None,
        }
    return None


class AsyncJobService:
    """Coordinate one persisted job with a documented Modal call gateway."""

    def __init__(self, store: JobStore, gateway: AsyncCallGateway, legacy_root: Path | str):
        self.store = store
        self.gateway = gateway
        self.legacy_root = Path(legacy_root)

    def submit(
        self,
        person: PreprocessedImage,
        garment: PreprocessedImage,
        config: GenerationConfig,
        *,
        before_spawn: Callable[[], None] | None = None,
    ) -> SubmissionResult:
        submission = self.store.create_or_get(person, garment, config)
        if not submission.created:
            return submission
        job_id = submission.record["job_id"]
        try:
            # A cloud adapter commits the reservation and exact input artifacts
            # before starting the one GPU request.  Local tests can omit the hook.
            if before_spawn is not None:
                before_spawn()
            call_id = self.gateway.spawn(
                person.inference_bytes,
                garment.inference_bytes,
                config.category,
                config.photo_type,
                config.steps,
                config.seed,
                job_id,
            )
            record = self.store.attach_call(job_id, call_id)
        except Exception as error:
            record = self.store.mark_state(
                job_id,
                "Failed",
                "Modal submission failed: " + safe_error_summary(error),
            )
        return SubmissionResult(record, True)

    def refresh(self, job_id: Any) -> dict[str, Any]:
        record = self.store.read(job_id)
        if record["state"] in TERMINAL_STATES:
            return record
        durable = probe_legacy_result(self.legacy_root, record["job_id"])
        if durable is not None:
            record = self.store.mark_state(
                record["job_id"],
                durable["state"],
                durable["reason"],
                metadata=durable["metadata"],
                result_path=durable["result_path"],
            )
            if record["state"] in TERMINAL_STATES:
                return record
        call_id = record.get("modal_call_id")
        if not call_id:
            return record

        poll = self.gateway.poll(call_id)
        now = utc_now()
        if poll.kind == "pending":
            reason = (
                "A persistent backend checkpoint verifies that execution started; "
                "Modal reports the call is still unfinished."
                if record["state"] == "Running"
                else "Modal reports the call is unfinished; no backend start is verified."
            )
            return self.store.update(
                record["job_id"],
                last_verified_at_utc=now,
                state_reason=reason,
            )
        if poll.kind == "completed":
            response = poll.response
            try:
                output_bytes, metadata = response
                if not isinstance(output_bytes, (bytes, bytearray)) or not output_bytes:
                    raise ValueError("missing result bytes")
                if not isinstance(metadata, Mapping):
                    raise ValueError("missing result metadata")
                if metadata.get("test_id") != record["job_id"]:
                    raise ValueError("result test ID mismatch")
            except (TypeError, ValueError) as error:
                return self.store.mark_state(
                    record["job_id"],
                    "Failed",
                    "Backend returned an incompatible response: " + str(error),
                )
            return self.store.mark_state(
                record["job_id"],
                "Completed",
                "Modal returned a verified result for this exact call.",
                metadata=dict(metadata),
            )
        if poll.kind == "cancelled":
            return self.store.mark_state(
                record["job_id"],
                "Cancelled",
                "Modal confirmed cancellation of this exact function call.",
            )
        if poll.kind == "failed":
            return self.store.mark_state(
                record["job_id"],
                "Failed",
                poll.detail or "Modal reported that backend execution failed.",
            )
        if poll.kind in {"not_found", "output_expired"}:
            return self.store.update(
                record["job_id"],
                modal_call_stale=True,
                last_verified_at_utc=now,
                state_reason=(
                    "The Modal call ID is unknown or its output expired. The job was not "
                    "resubmitted; inspect persistent results and Modal history manually."
                ),
            )
        return self.store.update(
            record["job_id"],
            last_verified_at_utc=now,
            state_reason="Modal returned an unrecognized call state; no state was guessed.",
        )

    def cancel(self, job_id: Any) -> dict[str, Any]:
        record = self.refresh(job_id)
        if record["state"] in TERMINAL_STATES:
            return record
        call_id = record.get("modal_call_id")
        if not call_id:
            return self.store.update(
                record["job_id"],
                state_reason="This job has no Modal call ID and cannot be cancelled automatically.",
            )
        try:
            self.gateway.cancel(call_id)
        except Exception as error:
            return self.store.update(
                record["job_id"],
                state_reason="Cancellation was not confirmed: " + safe_error_summary(error),
            )
        return self.store.update(
            record["job_id"],
            cancel_requested_at_utc=utc_now(),
            state_reason=(
                "Cancellation was requested for this exact call. Refresh until Modal "
                "confirms a terminal state."
            ),
        )


def status_text(record: Mapping[str, Any]) -> str:
    state = record.get("state", "Unknown")
    parts = [f"{state.upper()} | Job {record.get('job_id', 'unknown')}"]
    timing = record.get("timing") if isinstance(record.get("timing"), Mapping) else {}
    if timing.get("scheduling_seconds") is not None:
        parts.append(f"Scheduling {timing['scheduling_seconds']}s")
    else:
        parts.append("Scheduling not yet verified")
    if timing.get("execution_seconds") is not None:
        parts.append(f"Execution {timing['execution_seconds']}s")
    reason = str(record.get("state_reason", "")).strip()
    text = " | ".join(parts) + "."
    return text + (" " + reason if reason else "")

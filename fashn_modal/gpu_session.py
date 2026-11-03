"""CPU-only state machine for controlled FASHN GPU warm sessions.

The module has no Modal import.  A deployable adapter supplies the documented
autoscaler and current-stat operations, while this module owns validation,
persistent state, timeouts, active-job protection, and user-facing status.
It never submits, cancels, or clears a generation input.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any, Callable, Mapping, Protocol
from uuid import uuid4

from .async_jobs import JOB_ID_RE, JOB_STATES, JobStore


GPU_SESSION_NAMESPACE = "studio_gpu_sessions_v1"
GPU_SESSION_VERSION = 1
GPU_SESSION_STATUSES = frozenset(
    {"Off", "Starting", "Ready", "Stopping", "Error", "Unknown"}
)
ACTIVE_JOB_STATES = frozenset({"Pending", "Running"})
OPERATION_ID_RE = re.compile(r"^[0-9a-f]{32}$")

STARTUP_TIMEOUT_SECONDS = 300
IDLE_SHUTDOWN_SECONDS = 300
STOP_VERIFICATION_TIMEOUT_SECONDS = 300
DEFAULT_POLL_SECONDS = 5.0

# Modal public list rates checked on 1 November 2026.  These are estimates,
# not billing records.  The backend requests one L4, two physical CPU cores,
# and 8 GiB of RAM.
L4_USD_PER_SECOND = 0.000222
CPU_CORE_USD_PER_SECOND = 0.0000131
MEMORY_GIB_USD_PER_SECOND = 0.00000222
BACKEND_CPU_CORES = 2.0
BACKEND_MEMORY_GIB = 8.0
ESTIMATED_BACKEND_USD_PER_SECOND = (
    L4_USD_PER_SECOND
    + BACKEND_CPU_CORES * CPU_CORE_USD_PER_SECOND
    + BACKEND_MEMORY_GIB * MEMORY_GIB_USD_PER_SECOND
)
PRICING_CHECKED_DATE = "2026-11-01"


class GpuSessionError(RuntimeError):
    """A GPU session operation could not be completed or verified safely."""


@dataclass(frozen=True)
class AutoscalerSettings:
    min_containers: int
    max_containers: int | None
    buffer_containers: int
    scaledown_window: int

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "AutoscalerSettings":
        try:
            minimum = int(value["min_containers"] or 0)
            maximum_raw = value.get("max_containers")
            maximum = None if maximum_raw is None else int(maximum_raw)
            buffer = int(value["buffer_containers"] or 0)
            window = int(value["scaledown_window"])
        except (KeyError, TypeError, ValueError) as error:
            raise GpuSessionError("Saved autoscaler settings are invalid.") from error
        candidate = cls(minimum, maximum, buffer, window)
        candidate.validate()
        return candidate

    def validate(self) -> None:
        if self.min_containers < 0:
            raise GpuSessionError("Minimum containers cannot be negative.")
        if self.max_containers is not None and self.max_containers < 1:
            raise GpuSessionError("Maximum containers must be positive or unset.")
        if self.buffer_containers < 0:
            raise GpuSessionError("Buffer containers cannot be negative.")
        if not 2 <= self.scaledown_window <= 3600:
            raise GpuSessionError("Scale-down window is outside Modal's supported range.")


@dataclass(frozen=True)
class BackendInfo:
    gpu_type: str
    gpu_count: int
    cpu_cores: float | None = None
    memory_mib: int | None = None


@dataclass(frozen=True)
class RuntimeStats:
    backlog: int
    live_containers: int
    running_inputs: int

    @property
    def has_active_input(self) -> bool:
        return self.backlog > 0 or self.running_inputs > 0


class GpuControlGateway(Protocol):
    def backend_info(self) -> BackendInfo: ...

    def autoscaler_settings(self) -> AutoscalerSettings: ...

    def update_autoscaler(self, settings: AutoscalerSettings) -> AutoscalerSettings: ...

    def current_stats(self) -> RuntimeStats: ...


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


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


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}-", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(dict(value), stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _default_state() -> dict[str, Any]:
    now = utc_now()
    return {
        "version": GPU_SESSION_VERSION,
        "status": "Off",
        "operation": None,
        "operation_id": None,
        # `requested_at_utc` is the most recent control-operation request.  The
        # session-specific fields below are deliberately separate so a Stop
        # request cannot overwrite the time a GPU warm-up began.
        "requested_at_utc": None,
        "session_id": None,
        "startup_requested_at_utc": None,
        "startup_failed_at_utc": None,
        "stop_requested_at_utc": None,
        "updated_at_utc": now,
        "deadline_at_utc": None,
        "ready_at_utc": None,
        "off_observed_at_utc": None,
        "original_autoscaler": None,
        "last_applied_autoscaler": None,
        "settings_restored": True,
        "live_containers": 0,
        "pending_inputs": 0,
        "running_inputs": 0,
        "message": "No managed GPU session is active.",
        "billing_risk": False,
    }


class GpuSessionStore:
    """Small persistent state record in a dedicated Volume namespace."""

    def __init__(
        self,
        root: Path | str,
        *,
        after_write: Callable[[], None] | None = None,
    ):
        candidate = Path(root)
        if candidate.is_symlink():
            raise GpuSessionError("GPU session storage root is not safe.")
        candidate.mkdir(parents=True, exist_ok=True)
        self.root = candidate.resolve()
        self.state_path = self.root / "state.json"
        self.events_dir = self.root / "events"
        if self.events_dir.is_symlink():
            raise GpuSessionError("GPU session event storage is not safe.")
        self.events_dir.mkdir(exist_ok=True)
        self.after_write = after_write

    def read(self) -> dict[str, Any]:
        if not self.state_path.exists():
            return _default_state()
        if self.state_path.is_symlink() or not self.state_path.is_file():
            raise GpuSessionError("GPU session state path is not safe.")
        if self.state_path.stat().st_size > 128_000:
            raise GpuSessionError("GPU session state is unexpectedly large.")
        try:
            value = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise GpuSessionError("GPU session state is unreadable.") from error
        if not isinstance(value, dict):
            raise GpuSessionError("GPU session state has an invalid format.")
        if value.get("version") != GPU_SESSION_VERSION:
            raise GpuSessionError("GPU session state version is unsupported.")
        if value.get("status") not in GPU_SESSION_STATUSES:
            raise GpuSessionError("GPU session status is invalid.")
        operation_id = value.get("operation_id")
        if operation_id is not None and OPERATION_ID_RE.fullmatch(str(operation_id)) is None:
            raise GpuSessionError("GPU session operation identifier is invalid.")
        return value

    def write(self, state: Mapping[str, Any], *, event: str) -> dict[str, Any]:
        normalized = dict(state)
        normalized["version"] = GPU_SESSION_VERSION
        normalized["updated_at_utc"] = utc_now()
        if normalized.get("status") not in GPU_SESSION_STATUSES:
            raise GpuSessionError("GPU session status is invalid.")
        _atomic_json(self.state_path, normalized)
        operation_id = normalized.get("operation_id") or uuid4().hex
        if OPERATION_ID_RE.fullmatch(str(operation_id)) is None:
            operation_id = uuid4().hex
        event_path = self.events_dir / (
            f"{utc_now().replace(':', '').replace('+', '_')}-{event}-"
            f"{operation_id}-{uuid4().hex[:12]}.json"
        )
        _atomic_json(
            event_path,
            {
                "version": GPU_SESSION_VERSION,
                "event": str(event)[:64],
                "recorded_at_utc": utc_now(),
                "state": normalized,
            },
        )
        if self.after_write is not None:
            self.after_write()
        return normalized

    def request(self, operation: str) -> tuple[bool, dict[str, Any]]:
        if operation not in {"start", "stop"}:
            raise GpuSessionError("GPU session operation is unsupported.")
        state = self.read()
        if state.get("operation") in {"start", "stop"} and state["status"] in {
            "Starting",
            "Stopping",
        }:
            return False, state
        if operation == "start" and state["status"] == "Ready":
            return False, state
        if operation == "stop" and state["status"] == "Off" and state.get(
            "settings_restored", True
        ):
            return False, state
        now = datetime.now(timezone.utc)
        timeout = (
            STARTUP_TIMEOUT_SECONDS
            if operation == "start"
            else STOP_VERIFICATION_TIMEOUT_SECONDS
        )
        operation_id = uuid4().hex
        requested = dict(state)
        requested.update(
            {
                "status": "Starting" if operation == "start" else "Stopping",
                "operation": operation,
                "operation_id": operation_id,
                "requested_at_utc": now.isoformat(),
                "deadline_at_utc": datetime.fromtimestamp(
                    now.timestamp() + timeout, tz=timezone.utc
                ).isoformat(),
                "message": (
                    "GPU start requested. No inference job was submitted."
                    if operation == "start"
                    else "GPU stop requested. Active-job checks will run first."
                ),
                "billing_risk": state.get("live_containers", 0) > 0,
            }
        )
        if operation == "start":
            # A fresh start must never inherit readiness, shutdown, or failure
            # information from a completed or timed-out session.  Historical
            # records remain immutable in the event log written by `write`.
            requested.update(
                {
                    "session_id": operation_id,
                    "startup_requested_at_utc": now.isoformat(),
                    "startup_failed_at_utc": None,
                    "stop_requested_at_utc": None,
                    "ready_at_utc": None,
                    "off_observed_at_utc": None,
                }
            )
        else:
            # Preserve the current session's start and readiness timestamps.
            requested["stop_requested_at_utc"] = now.isoformat()
        return True, self.write(requested, event=f"{operation}-requested")


def list_active_job_ids(job_root: Path | str) -> list[str]:
    """Return conservatively verified Pending or Running persisted Job IDs."""

    store = JobStore(job_root)
    active: list[str] = []
    for candidate in sorted(store.jobs_dir.iterdir()):
        if candidate.is_symlink() or not candidate.is_dir():
            raise GpuSessionError("Async job storage contains an unsafe entry.")
        if JOB_ID_RE.fullmatch(candidate.name) is None:
            raise GpuSessionError("Async job storage contains an invalid Job ID.")
        record = store.read(candidate.name)
        state = record.get("state")
        if state not in JOB_STATES:
            raise GpuSessionError("Async job storage contains an invalid state.")
        if state in ACTIVE_JOB_STATES:
            active.append(candidate.name)
    return active


def _settings_dict(settings: AutoscalerSettings) -> dict[str, Any]:
    settings.validate()
    return asdict(settings)


def _stats_changes(stats: RuntimeStats) -> dict[str, Any]:
    return {
        "live_containers": max(0, int(stats.live_containers)),
        "pending_inputs": max(0, int(stats.backlog)),
        "running_inputs": max(0, int(stats.running_inputs)),
    }


class GpuSessionManager:
    """Run one idempotent Start or Stop operation against a documented gateway."""

    def __init__(
        self,
        store: GpuSessionStore,
        gateway: GpuControlGateway,
        job_root: Path | str,
        *,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        poll_seconds: float = DEFAULT_POLL_SECONDS,
    ):
        self.store = store
        self.gateway = gateway
        self.job_root = Path(job_root)
        self.monotonic = monotonic
        self.sleep = sleep
        self.poll_seconds = max(0.01, float(poll_seconds))

    def _requested_state(self, operation_id: str, operation: str) -> dict[str, Any]:
        state = self.store.read()
        if state.get("operation_id") != operation_id or state.get("operation") != operation:
            raise GpuSessionError("This GPU session operation is stale or was replaced.")
        expected = "Starting" if operation == "start" else "Stopping"
        if state.get("status") != expected:
            raise GpuSessionError("GPU session operation is no longer active.")
        return state

    def _verify_backend(self) -> BackendInfo:
        info = self.gateway.backend_info()
        if info.gpu_type.upper() != "L4" or info.gpu_count != 1:
            raise GpuSessionError(
                "The GPU session operation was blocked because the deployed backend is "
                "not exactly one NVIDIA L4."
            )
        if info.cpu_cores != BACKEND_CPU_CORES or info.memory_mib != int(
            BACKEND_MEMORY_GIB * 1024
        ):
            raise GpuSessionError(
                "The GPU session operation was blocked because backend CPU or memory differs from the "
                "reviewed two-core, 8 GiB configuration."
            )
        return info

    def _active_work(self, stats: RuntimeStats) -> tuple[bool, list[str]]:
        active_jobs = list_active_job_ids(self.job_root)
        return stats.has_active_input or bool(active_jobs), active_jobs

    def _save_error(
        self,
        state: Mapping[str, Any],
        message: str,
        *,
        status: str = "Error",
        stats: RuntimeStats | None = None,
        billing_risk: bool | None = None,
        event: str = "operation-error",
    ) -> dict[str, Any]:
        failed = dict(state)
        failed.update(
            {
                "status": status,
                "operation": None,
                "deadline_at_utc": None,
                "message": message,
            }
        )
        if state.get("operation") == "start" and not state.get("ready_at_utc"):
            # A failed warm-up has a measurable wait, but never a verified
            # running interval or a cost estimate.
            failed["startup_failed_at_utc"] = utc_now()
        if stats is not None:
            failed.update(_stats_changes(stats))
        failed["billing_risk"] = (
            bool(stats and stats.live_containers > 0)
            if billing_risk is None
            else bool(billing_risk)
        )
        return self.store.write(failed, event=event)

    def _restore(
        self,
        baseline: AutoscalerSettings,
    ) -> tuple[bool, AutoscalerSettings | None, str]:
        try:
            restored = self.gateway.update_autoscaler(baseline)
            return restored == baseline, restored, ""
        except Exception as error:
            return False, None, f"{type(error).__name__}: autoscaler restoration failed"

    def run(self, operation: str, operation_id: str) -> dict[str, Any]:
        if OPERATION_ID_RE.fullmatch(str(operation_id)) is None:
            raise GpuSessionError("GPU session operation identifier is invalid.")
        if operation == "start":
            return self._start(operation_id)
        if operation == "stop":
            return self._stop(operation_id)
        raise GpuSessionError("GPU session operation is unsupported.")

    def _start(self, operation_id: str) -> dict[str, Any]:
        state = self._requested_state(operation_id, "start")
        baseline: AutoscalerSettings | None = None
        warm_applied = False
        try:
            self._verify_backend()
            initial_stats = self.gateway.current_stats()
            has_active, active_jobs = self._active_work(initial_stats)
            if has_active:
                detail = (
                    f" Persisted active Job IDs: {', '.join(active_jobs[:3])}."
                    if active_jobs
                    else ""
                )
                return self._save_error(
                    state,
                    "Start was blocked because a generation is Pending or Running."
                    + detail
                    + " Refresh that job before changing the warm pool.",
                    status="Unknown",
                    stats=initial_stats,
                    event="start-blocked-active-job",
                )
            current = self.gateway.autoscaler_settings()
            baseline_value = state.get("original_autoscaler")
            if baseline_value and not state.get("settings_restored", True):
                baseline = AutoscalerSettings.from_mapping(baseline_value)
            else:
                baseline = current
            warm = AutoscalerSettings(
                min_containers=1,
                max_containers=1,
                buffer_containers=0,
                scaledown_window=IDLE_SHUTDOWN_SECONDS,
            )
            applied = self.gateway.update_autoscaler(warm)
            if applied != warm:
                raise GpuSessionError("Modal did not confirm the requested warm-pool settings.")
            warm_applied = True
            state.update(
                {
                    "original_autoscaler": _settings_dict(baseline),
                    "last_applied_autoscaler": _settings_dict(applied),
                    "settings_restored": False,
                    "message": "Waiting up to five minutes for one live L4 container.",
                }
            )
            state.update(_stats_changes(initial_stats))
            state = self.store.write(state, event="warm-pool-requested")
        except Exception as error:
            restored_ok = True
            restore_error = ""
            if warm_applied and baseline is not None:
                restored_ok, restored, restore_error = self._restore(baseline)
                if restored is not None:
                    state["last_applied_autoscaler"] = _settings_dict(restored)
                state["settings_restored"] = restored_ok
            return self._save_error(
                state,
                f"Start failed before readiness: {type(error).__name__}. No inference was submitted. "
                + (
                    "Original autoscaler settings were restored."
                    if restored_ok
                    else restore_error or "Autoscaler restoration was not verified."
                ),
                status="Unknown" if isinstance(error, GpuSessionError) else "Error",
                billing_risk=warm_applied and not restored_ok,
                event="start-setup-failed",
            )

        deadline = self.monotonic() + STARTUP_TIMEOUT_SECONDS
        last_stats = initial_stats
        try:
            while True:
                last_stats = self.gateway.current_stats()
                state.update(_stats_changes(last_stats))
                if last_stats.has_active_input:
                    restored_ok, restored, restore_error = self._restore(baseline)
                    message = (
                        "Start stopped because a generation became active during warm-up. "
                        "Original autoscaler settings were restored."
                        if restored_ok
                        else "Start stopped because a generation became active during warm-up. "
                        + (restore_error or "Autoscaler restoration was not verified.")
                    )
                    if restored is not None:
                        state["last_applied_autoscaler"] = _settings_dict(restored)
                    state["settings_restored"] = restored_ok
                    return self._save_error(
                        state,
                        message,
                        status="Unknown",
                        stats=last_stats,
                        billing_risk=last_stats.live_containers > 0,
                        event="start-interrupted-active-input",
                    )
                if last_stats.live_containers == 1:
                    idle = AutoscalerSettings(
                        min_containers=0,
                        max_containers=1,
                        buffer_containers=0,
                        scaledown_window=IDLE_SHUTDOWN_SECONDS,
                    )
                    released = self.gateway.update_autoscaler(idle)
                    if released != idle:
                        raise GpuSessionError(
                            "Modal did not confirm release of the permanent warm floor."
                        )
                    ready = dict(state)
                    ready.update(
                        {
                            "status": "Ready",
                            "operation": None,
                            "deadline_at_utc": None,
                            "ready_at_utc": utc_now(),
                            "startup_failed_at_utc": None,
                            "off_observed_at_utc": None,
                            "last_applied_autoscaler": _settings_dict(released),
                            "settings_restored": False,
                            "message": (
                                "One L4 container is live. No inference was submitted. "
                                "The warm floor is released and Modal may shut it down "
                                "after up to five idle minutes."
                            ),
                            "billing_risk": True,
                        }
                    )
                    ready.update(_stats_changes(last_stats))
                    return self.store.write(ready, event="gpu-ready")
                if self.monotonic() >= deadline:
                    break
                self.sleep(min(self.poll_seconds, max(0.0, deadline - self.monotonic())))
        except Exception as error:
            restored_ok, restored, restore_error = self._restore(baseline)
            if restored is not None:
                state["last_applied_autoscaler"] = _settings_dict(restored)
            state["settings_restored"] = restored_ok
            message = (
                f"GPU readiness could not be verified: {type(error).__name__}. "
                + (
                    "Original autoscaler settings were restored."
                    if restored_ok
                    else restore_error or "Autoscaler restoration was not verified."
                )
            )
            return self._save_error(
                state,
                message,
                status="Unknown",
                stats=last_stats,
                billing_risk=last_stats.live_containers > 0 or not restored_ok,
                event="start-observation-failed",
            )

        restored_ok, restored, restore_error = self._restore(baseline)
        if restored is not None:
            state["last_applied_autoscaler"] = _settings_dict(restored)
        state["settings_restored"] = restored_ok
        message = (
            "No live L4 was verified within five minutes. "
            + (
                "Original autoscaler settings were restored."
                if restored_ok
                else restore_error or "Autoscaler restoration was not verified."
            )
        )
        return self._save_error(
            state,
            message,
            stats=last_stats,
            billing_risk=last_stats.live_containers > 0 or not restored_ok,
            event="start-timeout",
        )

    def _stop(self, operation_id: str) -> dict[str, Any]:
        state = self._requested_state(operation_id, "stop")
        try:
            self._verify_backend()
            stats = self.gateway.current_stats()
            has_active, active_jobs = self._active_work(stats)
            if has_active:
                detail = (
                    f" Active Job IDs: {', '.join(active_jobs[:3])}."
                    if active_jobs
                    else ""
                )
                blocked = dict(state)
                blocked.update(_stats_changes(stats))
                blocked.update(
                    {
                        "status": "Ready" if stats.live_containers else "Unknown",
                        "operation": None,
                        "deadline_at_utc": None,
                        "message": (
                            "Stop was blocked because a generation is Pending or Running."
                            + detail
                            + " No autoscaler setting was changed."
                        ),
                        "billing_risk": stats.live_containers > 0,
                    }
                )
                return self.store.write(blocked, event="stop-blocked-active-job")
            baseline_value = state.get("original_autoscaler")
            if not isinstance(baseline_value, Mapping):
                return self._save_error(
                    state,
                    "Stop was not attempted because the original autoscaler settings "
                    "were not recorded. No setting was guessed.",
                    status="Unknown",
                    stats=stats,
                    billing_risk=stats.live_containers > 0,
                    event="stop-missing-baseline",
                )
            baseline = AutoscalerSettings.from_mapping(baseline_value)
            restored = self.gateway.update_autoscaler(baseline)
            if restored != baseline:
                raise GpuSessionError("Modal did not confirm the original autoscaler settings.")
            state.update(
                {
                    "last_applied_autoscaler": _settings_dict(restored),
                    "settings_restored": True,
                    "message": "Original settings restored; waiting for all L4 containers to stop.",
                }
            )
            state.update(_stats_changes(stats))
            state = self.store.write(state, event="stop-settings-restored")
        except Exception as error:
            return self._save_error(
                state,
                f"Stop could not be verified: {type(error).__name__}. Billing may continue.",
                status="Unknown",
                billing_risk=True,
                event="stop-setup-failed",
            )

        deadline = self.monotonic() + STOP_VERIFICATION_TIMEOUT_SECONDS
        last_stats = stats
        try:
            while True:
                last_stats = self.gateway.current_stats()
                state.update(_stats_changes(last_stats))
                if last_stats.has_active_input:
                    return self._save_error(
                        state,
                        "A generation became active while shutdown was being observed. "
                        "No container was terminated; verify the job before trying again.",
                        status="Unknown",
                        stats=last_stats,
                        billing_risk=True,
                        event="stop-observed-active-input",
                    )
                if last_stats.live_containers == 0:
                    stopped = dict(state)
                    stopped.update(
                        {
                            "status": "Off",
                            "operation": None,
                            "deadline_at_utc": None,
                            "off_observed_at_utc": utc_now(),
                            "message": (
                                "No live L4 container remains and the original autoscaler "
                                "settings are restored."
                            ),
                            "billing_risk": False,
                        }
                    )
                    stopped.update(_stats_changes(last_stats))
                    return self.store.write(stopped, event="gpu-off")
                if self.monotonic() >= deadline:
                    break
                self.sleep(min(self.poll_seconds, max(0.0, deadline - self.monotonic())))
        except Exception as error:
            return self._save_error(
                state,
                f"Shutdown observation failed: {type(error).__name__}. Billing may continue.",
                status="Unknown",
                stats=last_stats,
                billing_risk=True,
                event="stop-observation-failed",
            )
        return self._save_error(
            state,
            "No active job was found, but the L4 container did not disappear within "
            "five minutes. Status is unknown and billing may continue.",
            status="Unknown",
            stats=last_stats,
            billing_risk=True,
            event="stop-timeout",
        )


def observe_session(
    store: GpuSessionStore,
    gateway: GpuControlGateway,
) -> dict[str, Any]:
    """Refresh display state without changing any autoscaler setting."""

    state = store.read()
    try:
        stats = gateway.current_stats()
    except Exception as error:
        unknown = dict(state)
        unknown.update(
            {
                "status": "Unknown",
                "message": (
                    f"Live GPU status is unavailable: {type(error).__name__}. "
                    "No autoscaler setting was changed."
                ),
                "billing_risk": state.get("live_containers", 0) > 0,
            }
        )
        return store.write(unknown, event="status-unavailable")

    observed = dict(state)
    observed.update(_stats_changes(stats))
    if stats.has_active_input:
        observed.update(
            {
                "status": "Ready" if stats.live_containers else "Starting",
                "message": "A generation is Pending or Running. Stop is protected.",
                "billing_risk": stats.live_containers > 0,
            }
        )
    elif stats.live_containers == 0 and state.get("status") in {
        "Ready",
        "Stopping",
        "Unknown",
    }:
        observed.update(
            {
                "status": "Off",
                "operation": None,
                "deadline_at_utc": None,
                "off_observed_at_utc": utc_now(),
                "message": (
                    "No live L4 container is visible. Automatic idle shutdown has been "
                    "observed. Use Stop GPU to restore the recorded baseline if needed."
                ),
                "billing_risk": False,
            }
        )
    elif stats.live_containers > 0 and state.get("status") == "Off":
        observed.update(
            {
                "status": "Unknown",
                "message": (
                    "A live backend container exists outside the recorded managed session. "
                    "No setting was changed."
                ),
                "billing_risk": True,
            }
        )
    else:
        observed["billing_risk"] = stats.live_containers > 0
    return store.write(observed, event="status-observed")


def _elapsed_seconds(start: datetime | None, end: datetime | None) -> float | None:
    if start is None or end is None or end < start:
        return None
    return round((end - start).total_seconds(), 3)


def estimated_usage(
    state: Mapping[str, Any], *, observed_at_utc: str | None = None
) -> dict[str, Any]:
    """Summarize one verified session without treating it as a billing record.

    `session_id` and `startup_requested_at_utc` were introduced after the
    original session manager.  Older state records lack a reliable link between
    their ready timestamp and the start operation, so their cost is deliberately
    unavailable instead of estimated from potentially stale data.
    """

    observed = _parse_utc(observed_at_utc or utc_now())
    session_id = state.get("session_id")
    request = _parse_utc(state.get("startup_requested_at_utc"))
    ready = _parse_utc(state.get("ready_at_utc"))
    failure = _parse_utc(state.get("startup_failed_at_utc"))
    off = _parse_utc(state.get("off_observed_at_utc"))

    has_session_identity = OPERATION_ID_RE.fullmatch(str(session_id or "")) is not None
    ready_wait = _elapsed_seconds(request, ready) if has_session_identity else None
    failed_wait = _elapsed_seconds(request, failure) if has_session_identity else None
    if ready_wait is not None:
        startup_wait_seconds = ready_wait
        startup_wait_outcome = "ready"
    elif failed_wait is not None:
        startup_wait_seconds = failed_wait
        startup_wait_outcome = "failed"
    elif has_session_identity and state.get("status") == "Starting":
        startup_wait_seconds = _elapsed_seconds(request, observed)
        startup_wait_outcome = (
            "in_progress" if startup_wait_seconds is not None else "unavailable"
        )
    else:
        startup_wait_seconds = None
        startup_wait_outcome = "unavailable"

    # A running interval is valid only for a session which reached a verified
    # Ready state after its own Start request.  Error/Unknown states have no
    # cost estimate, even if an obsolete timestamp is present.
    running_end: datetime | None = None
    if ready_wait is not None and state.get("status") in {"Ready", "Stopping"}:
        running_end = observed
    elif ready_wait is not None and state.get("status") == "Off":
        running_end = off
    running_seconds = _elapsed_seconds(ready, running_end)
    cost = (
        None
        if running_seconds is None
        else round(running_seconds * ESTIMATED_BACKEND_USD_PER_SECOND, 6)
    )
    return {
        "session_id": session_id if has_session_identity else None,
        "startup_requested_at_utc": state.get("startup_requested_at_utc"),
        "ready_at_utc": state.get("ready_at_utc"),
        "startup_failed_at_utc": state.get("startup_failed_at_utc"),
        "off_observed_at_utc": state.get("off_observed_at_utc"),
        "startup_wait_seconds": startup_wait_seconds,
        "startup_wait_outcome": startup_wait_outcome,
        "startup_ready_seconds": ready_wait,
        "startup_failure_seconds": failed_wait,
        "observed_running_seconds": running_seconds,
        # Kept for existing consumers; it now has the stricter meaning above.
        "ready_to_observation_seconds": running_seconds,
        "estimated_usd": cost,
        "rate_usd_per_hour": round(ESTIMATED_BACKEND_USD_PER_SECOND * 3600, 6),
        "pricing_checked_date": PRICING_CHECKED_DATE,
        "is_billing_record": False,
    }


def session_status_text(state: Mapping[str, Any]) -> str:
    usage = estimated_usage(state)
    startup_seconds = usage["startup_wait_seconds"]
    running_seconds = usage["observed_running_seconds"]
    cost = usage["estimated_usd"]
    startup_text = (
        "unavailable"
        if startup_seconds is None
        else f"{startup_seconds:.1f} seconds ({usage['startup_wait_outcome']})"
    )
    duration_text = (
        "unavailable" if running_seconds is None else f"{running_seconds:.1f} seconds"
    )
    cost_text = "unavailable" if cost is None else f"USD {cost:.4f}"
    risk = "YES" if state.get("billing_risk") else "NO"
    return "\n".join(
        [
            "### GPU session",
            f"- Status: {state.get('status', 'Unknown')}",
            f"- Live L4 containers: {int(state.get('live_containers', 0) or 0)}",
            f"- Pending inputs: {int(state.get('pending_inputs', 0) or 0)}",
            f"- Running inputs: {int(state.get('running_inputs', 0) or 0)}",
            f"- Billing risk visible now: {risk}",
            f"- Startup wait: {startup_text}",
            f"- Observed running duration: {duration_text}",
            f"- Estimated compute from this session only: {cost_text}",
            "",
            str(state.get("message", "No verified status message is available.")),
            "",
            "The estimate is not a Modal invoice. It uses the public L4, two-core, "
            f"and 8 GiB rates checked on {PRICING_CHECKED_DATE}.",
        ]
    )

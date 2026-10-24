"""Pure validation, identifiers, status records, and safe error messages."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import re
from typing import Any
from uuid import uuid4

from .config import (
    ALLOWED_CATEGORIES,
    ALLOWED_PHOTO_TYPES,
    BACKEND_RESPONSE_KEYS,
    MAX_IMAGE_BYTES,
    MAX_SEED,
    MAX_STEPS,
    MIN_SEED,
    MIN_STEPS,
    STEP_INCREMENT,
)


TEST_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{7,63}$")
SECRET_PATTERNS = (
    re.compile(r"\bak-[A-Za-z0-9_-]+\b"),
    re.compile(r"\bhf_[A-Za-z0-9_-]+\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]+\b"),
    re.compile(r"(?i)(password|token|secret)\s*[=:]\s*\S+"),
)


class RequestValidationError(ValueError):
    """An input problem that should be shown to the Studio user."""


class ModelAssetError(RuntimeError):
    """A missing persistent model asset that blocks inference."""


class BackendContractError(RuntimeError):
    """A Studio/backend version mismatch that must stop the request."""


@dataclass(frozen=True)
class GenerationConfig:
    category: str
    photo_type: str
    steps: int
    seed: int
    guidance_scale: float = 1.5
    segmentation_free: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_test_id() -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ").lower()
    return f"test-{timestamp}-{uuid4().hex[:10]}"


def validate_test_id(test_id: str) -> str:
    candidate = str(test_id or "").strip().lower()
    if not TEST_ID_RE.fullmatch(candidate):
        raise RequestValidationError("Test ID is invalid.")
    return candidate


def _whole_number(value: Any, label: str) -> int:
    try:
        converted = float(value)
    except (TypeError, ValueError) as exc:
        raise RequestValidationError(f"{label} must be a whole number.") from exc
    if not converted.is_integer():
        raise RequestValidationError(f"{label} must be a whole number.")
    return int(converted)


def validate_generation_config(
    category: str,
    photo_type: str,
    steps: Any,
    seed: Any,
) -> GenerationConfig:
    if category not in ALLOWED_CATEGORIES:
        raise RequestValidationError(
            f"Category must be one of: {', '.join(ALLOWED_CATEGORIES)}."
        )
    if photo_type not in ALLOWED_PHOTO_TYPES:
        raise RequestValidationError(
            f"Garment photo type must be one of: {', '.join(ALLOWED_PHOTO_TYPES)}."
        )

    normalized_steps = _whole_number(steps, "Diffusion steps")
    if not MIN_STEPS <= normalized_steps <= MAX_STEPS:
        raise RequestValidationError(
            f"Diffusion steps must be between {MIN_STEPS} and {MAX_STEPS}."
        )
    if normalized_steps % STEP_INCREMENT:
        raise RequestValidationError(
            f"Diffusion steps must use increments of {STEP_INCREMENT}."
        )

    normalized_seed = _whole_number(seed, "Seed")
    if not MIN_SEED <= normalized_seed <= MAX_SEED:
        raise RequestValidationError(
            f"Seed must be between {MIN_SEED} and {MAX_SEED}."
        )

    return GenerationConfig(
        category=category,
        photo_type=photo_type,
        steps=normalized_steps,
        seed=normalized_seed,
    )


def validate_image_payload(payload: bytes, label: str) -> bytes:
    if not isinstance(payload, (bytes, bytearray)):
        raise RequestValidationError(f"{label} must be an uploaded image.")
    normalized = bytes(payload)
    if not normalized:
        raise RequestValidationError(f"{label} is empty.")
    if len(normalized) > MAX_IMAGE_BYTES:
        limit_mb = MAX_IMAGE_BYTES / 1_000_000
        raise RequestValidationError(f"{label} exceeds the {limit_mb:g} MB limit.")
    return normalized


def validate_backend_response(response: Any) -> dict[str, Any]:
    """Validate the Studio v3 dictionary contract returned by its canary backend."""

    if not isinstance(response, dict):
        raise BackendContractError(
            "Studio v3 requires the canary backend dictionary response."
        )

    actual_keys = set(response)
    if actual_keys != BACKEND_RESPONSE_KEYS:
        missing = sorted(BACKEND_RESPONSE_KEYS - actual_keys)
        unexpected = sorted(actual_keys - BACKEND_RESPONSE_KEYS)
        details = []
        if missing:
            details.append("missing: " + ", ".join(missing))
        if unexpected:
            details.append("unexpected: " + ", ".join(unexpected))
        raise BackendContractError(
            "Backend response fields do not match (" + "; ".join(details) + ")."
        )

    test_id = validate_test_id(response["test_id"])
    for key in ("result_png", "comparison_png", "bundle_zip"):
        if not isinstance(response[key], (bytes, bytearray)) or not response[key]:
            raise BackendContractError(f"Backend response field {key} must contain bytes.")

    metadata = response["metadata"]
    if not isinstance(metadata, dict):
        raise BackendContractError("Backend response metadata must be a dictionary.")
    if metadata.get("test_id") != test_id:
        raise BackendContractError("Backend response test IDs do not match.")

    return {
        "test_id": test_id,
        "result_png": bytes(response["result_png"]),
        "comparison_png": bytes(response["comparison_png"]),
        "bundle_zip": bytes(response["bundle_zip"]),
        "metadata": dict(metadata),
    }


def redact_secrets(message: str) -> str:
    redacted = str(message)
    for pattern in SECRET_PATTERNS:
        redacted = pattern.sub("[REDACTED]", redacted)
    return redacted


def safe_error_summary(error: BaseException, limit: int = 300) -> str:
    message = redact_secrets(" ".join(str(error).split()))
    summary = f"{type(error).__name__}: {message}" if message else type(error).__name__
    return summary[:limit]


def friendly_error_message(error: BaseException, test_id: str | None = None) -> str:
    text = f"{type(error).__name__} {error}".lower()
    reference = f" Reference: {test_id}." if test_id else ""
    if "out of memory" in text or "cuda oom" in text:
        return "The GPU ran out of memory. No automatic retry was attempted." + reference
    if "timeout" in text or "timed out" in text:
        return "Generation timed out. Check the backend log before retrying." + reference
    if isinstance(error, BackendContractError):
        return (
            "Studio and backend versions do not match. "
            "Stop and inspect the canary deployment names."
            + reference
        )
    if isinstance(error, ModelAssetError) or (
        "not found" in text and any(word in text for word in ("weight", "asset", "model"))
    ):
        return "Required model assets are missing from persistent storage." + reference
    if any(word in text for word in ("authentication", "unauthorized", "permission denied")):
        return "The Studio could not authenticate with the backend." + reference
    if isinstance(error, RequestValidationError):
        return str(error)
    return "Generation failed. Review the backend log before retrying." + reference


def status_event(test_id: str, status: str, next_action: str, **details: Any) -> dict[str, Any]:
    event = {
        "utc": utc_now(),
        "test_id": validate_test_id(test_id),
        "status": status,
        "next_action": next_action,
    }
    event.update(details)
    return event


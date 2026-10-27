"""Read-only recovery helpers for completed legacy Studio v2 results."""

from __future__ import annotations

import json
from io import BytesIO
import math
from pathlib import Path
import re
from typing import Any, Mapping
import warnings

from .config import (
    ALLOWED_CATEGORIES,
    MAX_RECOVERY_METADATA_BYTES,
    MAX_RECOVERY_RESULT_BYTES,
    MAX_STEPS,
    MIN_STEPS,
    RECOVERY_RESPONSE_KEYS,
)
from .core import BackendContractError, RequestValidationError


LEGACY_TEST_ID_RE = re.compile(r"^[0-9a-f]{32}$")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
RECOVERY_METADATA_FIELDS = ("test_id", "category", "steps", "duration_seconds")


class RecoveryRecordError(RuntimeError):
    """A known, user-facing problem with a durable legacy test record."""


def validate_legacy_test_id(test_id: Any) -> str:
    """Accept only the lowercase UUID hex identifiers emitted by Studio v2."""

    candidate = str(test_id or "").strip()
    if not LEGACY_TEST_ID_RE.fullmatch(candidate):
        raise RequestValidationError(
            "Enter the 32-character lowercase hexadecimal test ID shown by Studio v2."
        )
    return candidate


def _safe_record_directory(root: Path, test_id: str) -> Path:
    root_path = Path(root)
    if root_path.is_symlink():
        raise RecoveryRecordError("The result storage location is not safe to read.")

    resolved_root = root_path.resolve(strict=False)
    record_path = root_path / test_id
    if record_path.is_symlink():
        raise RecoveryRecordError("The saved test record is not safe to read.")

    resolved_record = record_path.resolve(strict=False)
    if resolved_record.parent != resolved_root:
        raise RecoveryRecordError("The saved test record is outside the allowed storage area.")
    return record_path


def _read_fixed_file(path: Path, maximum_bytes: int, label: str) -> bytes:
    if path.is_symlink():
        raise RecoveryRecordError(f"The saved {label} is not safe to read.")
    if not path.is_file():
        raise RecoveryRecordError(f"The saved test does not contain {label}.")

    size = path.stat().st_size
    if size <= 0:
        raise RecoveryRecordError(f"The saved {label} is empty.")
    if size > maximum_bytes:
        raise RecoveryRecordError(f"The saved {label} is unexpectedly large.")
    return path.read_bytes()


def _metadata_for_display(
    metadata_path: Path,
    test_id: str,
) -> tuple[dict[str, Any], str]:
    display = {"test_id": test_id}
    if metadata_path.is_symlink():
        return display, "Metadata was ignored because its path is not safe."
    if not metadata_path.exists():
        return display, "metadata.json is missing; the image can still be recovered."
    if not metadata_path.is_file():
        return display, "metadata.json is not a regular file and was ignored."

    try:
        if metadata_path.stat().st_size > MAX_RECOVERY_METADATA_BYTES:
            return display, "metadata.json is unexpectedly large and was ignored."
        parsed = json.loads(metadata_path.read_text(encoding="utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("metadata root is not an object")
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError):
        return display, "metadata.json is malformed; the image can still be recovered."

    warnings: list[str] = []
    recorded_id = parsed.get("test_id")
    if recorded_id not in (None, test_id):
        warnings.append("The metadata test ID did not match and was ignored.")

    category = parsed.get("category")
    if category in ALLOWED_CATEGORIES:
        display["category"] = category

    steps = parsed.get("steps")
    if (
        isinstance(steps, (int, float))
        and not isinstance(steps, bool)
        and math.isfinite(float(steps))
        and float(steps).is_integer()
        and MIN_STEPS <= int(steps) <= MAX_STEPS
    ):
        display["steps"] = int(steps)

    duration = parsed.get("duration_seconds")
    if (
        isinstance(duration, (int, float))
        and not isinstance(duration, bool)
        and math.isfinite(float(duration))
        and 0 <= float(duration) <= 86_400
    ):
        display["duration_seconds"] = duration

    missing = [field for field in RECOVERY_METADATA_FIELDS[1:] if field not in display]
    if missing:
        warnings.append("Metadata fields unavailable: " + ", ".join(missing) + ".")
    return display, " ".join(warnings)


def load_legacy_result(root: Path, test_id: Any) -> dict[str, Any]:
    """Return one legacy result without writing to the persistent record."""

    safe_id = validate_legacy_test_id(test_id)
    record_path = _safe_record_directory(Path(root), safe_id)
    if not record_path.is_dir():
        raise RecoveryRecordError(f"No saved test record exists for {safe_id}.")

    result_payload = _read_fixed_file(
        record_path / "result.png",
        MAX_RECOVERY_RESULT_BYTES,
        "result.png",
    )
    if not result_payload.startswith(PNG_SIGNATURE):
        raise RecoveryRecordError("The saved result.png is not a valid PNG file.")
    try:
        from PIL import Image

        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(result_payload)) as image:
                if image.format != "PNG":
                    raise RecoveryRecordError(
                        "The saved result.png is not a valid PNG file."
                    )
                image.verify()
    except RecoveryRecordError:
        raise
    except Exception as error:
        raise RecoveryRecordError(
            "The saved result.png is not a valid PNG file."
        ) from error

    metadata, warning = _metadata_for_display(record_path / "metadata.json", safe_id)
    return validate_recovery_response(
        {
            "test_id": safe_id,
            "result_png": result_payload,
            "metadata": metadata,
            "metadata_warning": warning,
        }
    )


def validate_recovery_response(response: Any) -> dict[str, Any]:
    """Validate the fixed CPU recovery contract consumed by the canary Studio."""

    if not isinstance(response, Mapping):
        raise BackendContractError("Recovery returned an incompatible response.")
    actual_keys = set(response)
    if actual_keys != RECOVERY_RESPONSE_KEYS:
        raise BackendContractError("Recovery response fields do not match the canary contract.")

    safe_id = validate_legacy_test_id(response["test_id"])
    payload = response["result_png"]
    if not isinstance(payload, (bytes, bytearray)) or not payload:
        raise BackendContractError("Recovery response does not contain result image bytes.")
    if not bytes(payload).startswith(PNG_SIGNATURE):
        raise BackendContractError("Recovery response image is not a PNG file.")

    metadata = response["metadata"]
    if not isinstance(metadata, Mapping) or metadata.get("test_id") != safe_id:
        raise BackendContractError("Recovery metadata does not match the requested test ID.")
    sanitized_metadata = {
        field: metadata[field]
        for field in RECOVERY_METADATA_FIELDS
        if field in metadata
    }

    warning = response["metadata_warning"]
    if not isinstance(warning, str):
        raise BackendContractError("Recovery metadata warning must be text.")
    return {
        "test_id": safe_id,
        "result_png": bytes(payload),
        "metadata": sanitized_metadata,
        "metadata_warning": warning,
    }


def recovery_status(response: Mapping[str, Any]) -> str:
    """Build the friendly Studio status using only approved metadata fields."""

    validated = validate_recovery_response(response)
    metadata = validated["metadata"]
    parts = [f"RECOVERED | Test {validated['test_id']}"]
    if "category" in metadata:
        parts.append(f"Category {metadata['category']}")
    if "steps" in metadata:
        parts.append(f"Steps {metadata['steps']}")
    if "duration_seconds" in metadata:
        parts.append(f"Execution {metadata['duration_seconds']} seconds")
    status = " | ".join(parts) + "."
    if validated["metadata_warning"]:
        status += " " + validated["metadata_warning"]
    return status


def friendly_recovery_error(error: BaseException) -> str:
    """Convert local or Modal-wrapped recovery failures to safe Studio messages."""

    message = " ".join(str(error).split()).lower()
    if "no saved test record" in message:
        return "No saved result was found for that test ID."
    if "does not contain result.png" in message or "result.png is empty" in message:
        return "That test record exists, but its generated result is incomplete."
    if "not safe to read" in message or "outside the allowed storage area" in message:
        return "That saved record cannot be accessed safely."
    if "not a valid png" in message or "unexpectedly large" in message:
        return "The saved result is not a valid recoverable image."
    return "The saved result could not be recovered. Check the test ID and recovery logs."

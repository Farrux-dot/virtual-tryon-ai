"""Small, CPU-only helpers for the reviewed Studio v2 session mitigation."""

from __future__ import annotations

from dataclasses import dataclass
import hmac


REAUTHENTICATION_MESSAGE = (
    "If this Studio shut down after inactivity or was restarted, refresh the "
    "page and sign in again before generating. An expired login is rejected "
    "before the GPU backend is called."
)


@dataclass(frozen=True)
class StudioV2SessionPolicy:
    """Cost-efficient policy that permits idle shutdown after twenty minutes."""

    min_containers: int = 0
    max_containers: int = 1
    scaledown_window_seconds: int = 1_200


SESSION_POLICY = StudioV2SessionPolicy()


def credentials_match(
    submitted_username: str,
    submitted_password: str,
    expected_username: str,
    expected_password: str,
) -> bool:
    """Compare both credential fields without logging or returning their values."""

    if not all(
        isinstance(value, str)
        for value in (
            submitted_username,
            submitted_password,
            expected_username,
            expected_password,
        )
    ):
        return False
    return hmac.compare_digest(submitted_username, expected_username) and hmac.compare_digest(
        submitted_password,
        expected_password,
    )


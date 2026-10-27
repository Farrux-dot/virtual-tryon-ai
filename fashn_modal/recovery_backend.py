"""CPU-only Modal service for read-only recovery of legacy Studio v2 results."""

from __future__ import annotations

import modal

from fashn_modal.config import (
    LEGACY_TESTS_DIR,
    PYTHON_VERSION,
    RECOVERY_APP_NAME,
    RECOVERY_PACKAGES,
    VOLUME_MOUNT,
    VOLUME_NAME,
)


recovery_image = (
    modal.Image.debian_slim(python_version=PYTHON_VERSION)
    .pip_install(*RECOVERY_PACKAGES)
    .add_local_python_source("fashn_modal")
)
recovery_app = modal.App(RECOVERY_APP_NAME)
app = recovery_app
recovery_volume = modal.Volume.from_name(VOLUME_NAME)


@recovery_app.function(
    image=recovery_image,
    volumes={str(VOLUME_MOUNT): recovery_volume},
    cpu=0.25,
    memory=512,
    timeout=60,
    max_containers=1,
)
def recover_result(test_id: str) -> dict:
    """Read one durable v2 result; this function has no GPU allocation."""

    from pathlib import Path

    from fashn_modal.recovery import load_legacy_result

    recovery_volume.reload()
    return load_legacy_result(Path(LEGACY_TESTS_DIR), test_id)


if __name__ == "__main__":
    raise SystemExit(
        "This is a Modal deployment module. Use "
        "'modal deploy -m fashn_modal.recovery_backend' only after deployment approval."
    )

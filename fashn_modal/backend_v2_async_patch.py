"""Backward-compatible async-tracking patch for the deployed Studio v2 backend.

The first six arguments and the tuple return contract are unchanged.  A final,
optional ``test_id`` lets the CPU Studio know the persistent result path before
an L4 is scheduled.  Importing this module defines Modal objects only; it never
deploys or invokes the function.
"""

from __future__ import annotations

import modal

from fashn_modal.config import (
    GPU_PACKAGES,
    HF_CACHE_DIR,
    ONNXRUNTIME_RUNTIME_VERSION,
    PYTHON_VERSION,
    PYTORCH_INDEX_URL,
    SOURCE_REVISION,
    TORCH_VERSION,
    TORCHVISION_VERSION,
    VOLUME_MOUNT,
    VOLUME_NAME,
    WEIGHTS_DIR,
)


APP_NAME = "fashn-vton-backend"
FUNCTION_NAME = "generate_tryon"
GPU_TYPE = "L4"
RESULT_NAMESPACE = "studio_tests"


gpu_image = (
    modal.Image.debian_slim(python_version=PYTHON_VERSION)
    .apt_install("git", "libglib2.0-0", "libgl1")
    .pip_install(
        f"torch=={TORCH_VERSION}",
        f"torchvision=={TORCHVISION_VERSION}",
        index_url=PYTORCH_INDEX_URL,
    )
    .pip_install(*GPU_PACKAGES)
    .run_commands(
        "python -m pip install --no-cache-dir --force-reinstall --no-deps "
        f"onnxruntime-gpu=={ONNXRUNTIME_RUNTIME_VERSION}",
        "git clone https://github.com/fashn-AI/fashn-vton-1.5.git /opt/fashn-vton",
        f"git -C /opt/fashn-vton checkout --detach {SOURCE_REVISION}",
        "python -m pip install --no-deps /opt/fashn-vton",
        "python -m pip check",
        "python -c \"import cv2, fashn_human_parser, fashn_vton, "
        "huggingface_hub, numpy, onnx, onnxruntime, PIL, torch, torchvision, "
        "transformers; print('CPU-only package imports: PASS')\"",
        "python -c \"from importlib.metadata import version; "
        "names=('torch','torchvision','transformers','huggingface-hub','numpy',"
        "'opencv-python','onnx','onnxruntime-gpu','fashn-human-parser','fashn-vton'); "
        "print('Resolved package versions:'); "
        "[print(f'{name}=={version(name)}') for name in names]\"",
        "python -m pip freeze --all",
    )
    .add_local_python_source("fashn_modal")
)

gpu_app = modal.App(APP_NAME)
app = gpu_app
volume = modal.Volume.from_name(VOLUME_NAME)


@gpu_app.function(
    image=gpu_image,
    gpu=GPU_TYPE,
    cpu=2,
    memory=8192,
    volumes={str(VOLUME_MOUNT): volume},
    timeout=600,
    max_containers=1,
)
def generate_tryon(
    person_bytes: bytes,
    garment_bytes: bytes,
    category: str = "tops",
    photo_type: str = "flat-lay",
    steps: int = 20,
    seed: int = 42,
    test_id: str | None = None,
):
    """Run the unchanged official inference and persist verified state changes."""

    import io
    import json
    import os
    from pathlib import Path
    import re
    import tempfile
    import time
    import uuid

    from PIL import Image

    def now_utc() -> str:
        from datetime import datetime, timezone

        return datetime.now(timezone.utc).isoformat()

    def atomic_json(path: Path, value: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        handle, temporary_name = tempfile.mkstemp(
            prefix=f".{path.name}-", suffix=".tmp", dir=path.parent
        )
        temporary = Path(temporary_name)
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                json.dump(value, stream, indent=2, sort_keys=True)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise

    if category not in ("tops", "bottoms", "one-pieces"):
        raise ValueError("Invalid garment category")
    if photo_type not in ("flat-lay", "model"):
        raise ValueError("Invalid garment photo type")
    if not isinstance(steps, int) or isinstance(steps, bool) or not 10 <= steps <= 50:
        raise ValueError("Steps must be between 10 and 50")
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed <= 2**32 - 1:
        raise ValueError("Seed is outside the supported range")
    if not isinstance(person_bytes, bytes) or not isinstance(garment_bytes, bytes):
        raise ValueError("Both images must be byte payloads")
    if not person_bytes or not garment_bytes:
        raise ValueError("Both image payloads are required")
    if len(person_bytes) > 10_000_000 or len(garment_bytes) > 10_000_000:
        raise ValueError("Image exceeds 10 MB limit")

    run_id = str(test_id).strip().lower() if test_id is not None else uuid.uuid4().hex
    if re.fullmatch(r"[0-9a-f]{32}", run_id) is None:
        raise ValueError("Invalid test ID")

    os.environ["HF_HOME"] = str(HF_CACHE_DIR)
    os.environ["HF_HUB_CACHE"] = str(HF_CACHE_DIR / "hub")
    os.environ["HF_HUB_OFFLINE"] = "1"

    test_dir = Path(VOLUME_MOUNT) / RESULT_NAMESPACE / run_id
    test_dir.mkdir(parents=True, exist_ok=False)
    metadata_path = test_dir / "metadata.json"
    metadata = {
        "test_id": run_id,
        "status": "running",
        "started_at_utc": now_utc(),
        "category": category,
        "photo_type": photo_type,
        "steps": steps,
        "seed": seed,
        "guidance_scale": 1.5,
        "segmentation_free": True,
        "source_revision": SOURCE_REVISION,
        "gpu_requested": GPU_TYPE,
    }
    atomic_json(metadata_path, metadata)
    volume.commit()

    try:
        person = Image.open(io.BytesIO(person_bytes)).convert("RGB")
        garment = Image.open(io.BytesIO(garment_bytes)).convert("RGB")
        person.save(test_dir / "person.png")
        garment.save(test_dir / "garment.png")

        from fashn_vton import TryOnPipeline

        start = time.perf_counter()
        pipeline = TryOnPipeline(weights_dir=str(WEIGHTS_DIR), device="cuda")
        result = pipeline(
            person_image=person,
            garment_image=garment,
            category=category,
            garment_photo_type=photo_type,
            num_samples=1,
            num_timesteps=steps,
            guidance_scale=1.5,
            seed=seed,
            segmentation_free=True,
        )
        duration = round(time.perf_counter() - start, 2)
        if not getattr(result, "images", None):
            raise RuntimeError("The pipeline returned no generated image")

        output = result.images[0]
        output.save(test_dir / "result.png")
        metadata.update(
            {
                "status": "completed",
                "completed_at_utc": now_utc(),
                "duration_seconds": duration,
            }
        )
        atomic_json(metadata_path, metadata)
        volume.commit()

        buffer = io.BytesIO()
        output.save(buffer, format="PNG")
        return buffer.getvalue(), metadata
    except Exception as error:
        metadata.update(
            {
                "status": "failed",
                "failed_at_utc": now_utc(),
                "error": f"{type(error).__name__}: backend inference failed",
            }
        )
        atomic_json(metadata_path, metadata)
        volume.commit()
        print(json.dumps({"test_id": run_id, "status": "failed", "error_type": type(error).__name__}))
        raise


if __name__ == "__main__":
    raise SystemExit(
        "This patch targets the existing v2 backend. Deploy only after explicit "
        "approval and after reconciling every pending or running call."
    )

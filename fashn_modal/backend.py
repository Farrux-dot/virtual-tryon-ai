"""Modal GPU backend extracted from the working development notebook.

This module defines deployable objects but never calls ``deploy`` or ``remote``.
Running or importing it locally must not allocate a GPU.
"""

from __future__ import annotations

import modal

from fashn_modal.config import (
    BACKEND_APP_NAME,
    DEPLOYMENT_CHANNEL,
    GPU_PACKAGES,
    GPU_TYPE,
    HF_CACHE_DIR,
    ONNXRUNTIME_RUNTIME_VERSION,
    PYTHON_VERSION,
    PYTORCH_INDEX_URL,
    REQUIRED_WEIGHT_FILES,
    SOURCE_REVISION,
    TESTS_DIR,
    TEST_STORAGE_NAMESPACE,
    TORCH_VERSION,
    TORCHVISION_VERSION,
    VOLUME_MOUNT,
    VOLUME_NAME,
    WEIGHTS_DIR,
)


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
    )
    .add_local_python_source("fashn_modal")
)

support_image = (
    modal.Image.debian_slim(python_version=PYTHON_VERSION)
    .add_local_python_source("fashn_modal")
)

gpu_app = modal.App(BACKEND_APP_NAME)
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
) -> dict:
    """Run one official FASHN inference and persist a complete test record."""

    import io
    import json
    import os
    from pathlib import Path
    import time
    import traceback

    from PIL import Image
    import torch

    from fashn_modal.artifacts import (
        comparison_png,
        result_bundle,
        write_bytes_atomic,
        write_json_atomic,
    )
    from fashn_modal.core import (
        RequestValidationError,
        ModelAssetError,
        new_test_id,
        safe_error_summary,
        status_event,
        utc_now,
        redact_secrets,
        validate_generation_config,
        validate_backend_response,
        validate_image_payload,
        validate_test_id,
    )
    from fashn_modal.preprocessing import (
        artifact_filenames,
        build_preprocessing_record,
        preprocess_image,
        validate_preprocessing_record,
    )

    config = validate_generation_config(category, photo_type, steps, seed)
    person_payload = validate_image_payload(person_bytes, "Person image")
    garment_payload = validate_image_payload(garment_bytes, "Garment image")
    person_preprocessed = preprocess_image(person_payload, "Person image")
    garment_preprocessed = preprocess_image(garment_payload, "Garment image")
    run_id = validate_test_id(test_id) if test_id else new_test_id()
    test_dir = Path(TESTS_DIR) / run_id
    metadata_path = test_dir / "metadata.json"
    preprocessing_path = test_dir / "preprocessing.json"

    def emit(status: str, next_action: str, **details) -> None:
        print(json.dumps(status_event(run_id, status, next_action, **details), sort_keys=True))

    person_image = person_preprocessed.image.convert("RGB")
    garment_image = garment_preprocessed.image.convert("RGB")

    if metadata_path.exists():
        raise RequestValidationError(f"Test {run_id} already has a metadata record.")

    if preprocessing_path.is_file():
        try:
            preprocessing_record = json.loads(preprocessing_path.read_text(encoding="utf-8"))
            validate_preprocessing_record(
                preprocessing_record,
                person_preprocessed,
                garment_preprocessed,
            )
        except (KeyError, OSError, ValueError, json.JSONDecodeError) as exc:
            raise RequestValidationError(
                "The staged preprocessing record does not match the uploaded images."
            ) from exc
    else:
        person_names = artifact_filenames("person", person_preprocessed)
        garment_names = artifact_filenames("garment", garment_preprocessed)
        preprocessing_record = build_preprocessing_record(
            person_preprocessed,
            garment_preprocessed,
        )
        test_dir.mkdir(parents=True, exist_ok=False)
        write_bytes_atomic(
            test_dir / person_names["original"], person_preprocessed.original_bytes
        )
        write_bytes_atomic(
            test_dir / person_names["inference"], person_preprocessed.inference_bytes
        )
        write_bytes_atomic(
            test_dir / garment_names["original"], garment_preprocessed.original_bytes
        )
        write_bytes_atomic(
            test_dir / garment_names["inference"], garment_preprocessed.inference_bytes
        )
        write_json_atomic(preprocessing_path, preprocessing_record)

    metadata = {
        "test_id": run_id,
        "status": "started",
        "created_at_utc": utc_now(),
        **config.to_dict(),
        "source_revision": SOURCE_REVISION,
        "gpu_requested": GPU_TYPE,
        "deployment_channel": DEPLOYMENT_CHANNEL,
        "storage_namespace": TEST_STORAGE_NAMESPACE,
        "preprocessing": preprocessing_record["inputs"],
        "person_size": list(person_image.size),
        "garment_size": list(garment_image.size),
    }

    test_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(metadata_path, metadata)
    emit("started", "Save validated inputs and initialize the official pipeline")

    try:
        os.environ["HF_HOME"] = str(HF_CACHE_DIR)
        os.environ["HF_HUB_CACHE"] = str(HF_CACHE_DIR / "hub")
        os.environ["HF_HUB_OFFLINE"] = "1"

        person_path = test_dir / "person.png"
        garment_path = test_dir / "garment.png"
        person_image.save(person_path)
        garment_image.save(garment_path)
        metadata["status"] = "checkpointed"
        metadata["checkpointed_at_utc"] = utc_now()
        write_json_atomic(metadata_path, metadata)
        volume.commit()
        emit("checkpointed", "Load FASHN VTON and run one inference")

        missing_assets = [
            str(Path(WEIGHTS_DIR) / relative)
            for relative in REQUIRED_WEIGHT_FILES
            if not (Path(WEIGHTS_DIR) / relative).is_file()
        ]
        if not Path(HF_CACHE_DIR).is_dir():
            missing_assets.append(str(HF_CACHE_DIR))
        if missing_assets:
            raise ModelAssetError(
                "Required model asset not found: " + ", ".join(missing_assets)
            )
        metadata["asset_files"] = {
            relative: (Path(WEIGHTS_DIR) / relative).stat().st_size
            for relative in REQUIRED_WEIGHT_FILES
        }
        metadata["human_parser_cache_present"] = True
        write_json_atomic(metadata_path, metadata)

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        total_start = time.perf_counter()

        from fashn_vton import TryOnPipeline

        load_start = time.perf_counter()
        pipeline = TryOnPipeline(weights_dir=str(WEIGHTS_DIR), device="cuda")
        torch.cuda.synchronize()
        load_seconds = time.perf_counter() - load_start

        inference_start = time.perf_counter()
        result = pipeline(
            person_image=person_image,
            garment_image=garment_image,
            category=config.category,
            garment_photo_type=config.photo_type,
            num_samples=1,
            num_timesteps=config.steps,
            guidance_scale=config.guidance_scale,
            seed=config.seed,
            segmentation_free=config.segmentation_free,
        )
        torch.cuda.synchronize()
        inference_seconds = time.perf_counter() - inference_start
        total_seconds = time.perf_counter() - total_start

        if not getattr(result, "images", None):
            raise RuntimeError("The pipeline returned no generated image.")
        output_image = result.images[0].convert("RGB")

        output_buffer = io.BytesIO()
        output_image.save(output_buffer, format="PNG")
        output_payload = output_buffer.getvalue()
        comparison_payload = comparison_png(person_image, garment_image, output_image)

        metadata.update(
            {
                "status": "completed",
                "completed_at_utc": utc_now(),
                "load_seconds": round(load_seconds, 2),
                "inference_seconds": round(inference_seconds, 2),
                "duration_seconds": round(total_seconds, 2),
                "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
                "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 1024**3, 3),
                "gpu_name": torch.cuda.get_device_name(0),
                "torch_version": torch.__version__,
                "cuda_version": torch.version.cuda,
                "pipeline_dtype": str(pipeline.inference_dtype),
                "output_size": list(output_image.size),
            }
        )

        person_png = person_path.read_bytes()
        garment_png = garment_path.read_bytes()
        input_artifacts = {
            path.name: path.read_bytes()
            for pattern in (
                "person-original.*",
                "person-inference.*",
                "garment-original.*",
                "garment-inference.*",
            )
            for path in test_dir.glob(pattern)
            if path.is_file()
        }
        bundle_payload = result_bundle(
            {
                "person.png": person_png,
                "garment.png": garment_png,
                "result.png": output_payload,
                "comparison.png": comparison_payload,
                **input_artifacts,
            },
            metadata,
        )

        write_bytes_atomic(test_dir / "result.png", output_payload)
        write_bytes_atomic(test_dir / "comparison.png", comparison_payload)
        write_bytes_atomic(test_dir / "bundle.zip", bundle_payload)
        write_json_atomic(metadata_path, metadata)
        volume.commit()
        emit("completed", "Review the result and comparison before judging quality")

        return validate_backend_response(
            {
                "test_id": run_id,
                "result_png": output_payload,
                "comparison_png": comparison_payload,
                "bundle_zip": bundle_payload,
                "metadata": metadata,
            }
        )
    except Exception as error:
        summary = safe_error_summary(error)
        final_status = "blocked" if isinstance(error, ModelAssetError) else "failed"
        metadata.update(
            {
                "status": final_status,
                "failed_at_utc": utc_now(),
                "error_summary": summary,
            }
        )
        write_json_atomic(metadata_path, metadata)
        safe_traceback = redact_secrets(traceback.format_exc())[:30_000]
        write_bytes_atomic(test_dir / "error.log", safe_traceback.encode("utf-8"))
        try:
            volume.commit()
        except Exception as commit_error:
            print(f"Failure artifacts could not be committed: {safe_error_summary(commit_error)}")
        next_action = (
            "Restore the verified model assets before a separately approved retry"
            if final_status == "blocked"
            else "Inspect metadata.json and error.log; do not retry automatically"
        )
        emit(final_status, next_action, error=summary)
        raise RuntimeError(f"Test {run_id} failed: {summary}") from error


@gpu_app.function(
    image=support_image,
    volumes={str(VOLUME_MOUNT): volume},
    cpu=0.25,
    memory=512,
    timeout=60,
    max_containers=1,
)
def list_test_history(limit: int = 20) -> list[dict]:
    """Return recent durable test metadata without allocating a GPU."""

    from pathlib import Path

    from fashn_modal.artifacts import load_history

    volume.reload()
    return load_history(Path(TESTS_DIR), limit=limit)


@gpu_app.function(
    image=support_image,
    volumes={str(VOLUME_MOUNT): volume},
    cpu=0.25,
    memory=512,
    timeout=60,
    max_containers=1,
)
def get_test_bundle(test_id: str) -> bytes:
    """Return one existing result bundle without allocating a GPU."""

    from pathlib import Path

    from fashn_modal.artifacts import load_test_bundle

    volume.reload()
    return load_test_bundle(Path(TESTS_DIR), test_id)


if __name__ == "__main__":
    raise SystemExit(
        "This is a Modal deployment module. Use 'modal deploy -m fashn_modal.backend' "
        "only after deployment approval."
    )


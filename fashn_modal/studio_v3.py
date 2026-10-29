"""Authenticated Gradio Testing Studio v3 for the FASHN Modal backend.

The module defines a deployable ASGI application but performs no deployment or
remote call when imported.
"""

from __future__ import annotations

import modal

from fashn_modal.config import (
    ALLOWED_CATEGORIES,
    ALLOWED_PHOTO_TYPES,
    BACKEND_APP_NAME,
    BACKEND_FUNCTION_NAME,
    BUNDLE_FUNCTION_NAME,
    DOWNLOAD_NAMESPACE,
    HISTORY_FUNCTION_NAME,
    MAX_RECOVERY_RESULT_BYTES,
    MAX_STEPS,
    MIN_STEPS,
    PYTHON_VERSION,
    RECOVERY_APP_NAME,
    RECOVERY_DOWNLOAD_SUBDIRECTORY,
    RECOVERY_DOWNLOAD_TTL_SECONDS,
    RECOVERY_FUNCTION_NAME,
    STEP_INCREMENT,
    STUDIO_APP_NAME,
    STUDIO_DOWNLOAD_WINDOW_SECONDS,
    STUDIO_PACKAGES,
    STUDIO_SECRET_NAME,
    TESTS_DIR,
    VOLUME_MOUNT,
    VOLUME_NAME,
)


studio_image = (
    modal.Image.debian_slim(python_version=PYTHON_VERSION)
    .pip_install(*STUDIO_PACKAGES)
    .add_local_python_source("fashn_modal")
)
studio_app = modal.App(STUDIO_APP_NAME)
app = studio_app
studio_auth = modal.Secret.from_name(STUDIO_SECRET_NAME)
studio_volume = modal.Volume.from_name(VOLUME_NAME)


@studio_app.function(
    image=studio_image,
    secrets=[studio_auth],
    volumes={str(VOLUME_MOUNT): studio_volume},
    cpu=0.5,
    memory=1024,
    timeout=600,
    max_containers=1,
    min_containers=0,
    scaledown_window=STUDIO_DOWNLOAD_WINDOW_SECONDS,
)
@modal.asgi_app()
def web_studio():
    import io
    import json
    import os
    from pathlib import Path
    import tempfile

    download_root = Path(tempfile.gettempdir()) / DOWNLOAD_NAMESPACE
    recovery_download_root = download_root / RECOVERY_DOWNLOAD_SUBDIRECTORY
    gradio_cache_root = download_root / "gradio-cache"
    recovery_download_root.mkdir(parents=True, exist_ok=True)
    gradio_cache_root.mkdir(parents=True, exist_ok=True)
    os.environ["GRADIO_TEMP_DIR"] = str(gradio_cache_root)

    from fastapi import FastAPI
    import gradio as gr
    from PIL import Image

    from fashn_modal.artifacts import (
        history_rows,
        write_bytes_atomic,
        write_json_atomic,
    )
    from fashn_modal.core import (
        RequestValidationError,
        friendly_error_message,
        new_test_id,
        safe_error_summary,
        status_event,
        validate_generation_config,
        validate_backend_response,
        validate_test_id,
    )
    from fashn_modal.download_staging import (
        DownloadStagingError,
        cleanup_expired_recovery_downloads,
        stage_recovery_download,
    )
    from fashn_modal.preprocessing import (
        artifact_filenames,
        build_preprocessing_record,
        preprocessing_summary,
        read_upload,
    )
    from fashn_modal.recovery import (
        RecoveryRecordError,
        friendly_recovery_error,
        recovery_status,
        validate_legacy_test_id,
        validate_recovery_response,
    )

    username = os.environ.get("FASHN_TEST_USER", "")
    password = os.environ.get("FASHN_TEST_PASSWORD", "")
    if not username or not password:
        raise RuntimeError("Studio authentication secret is incomplete.")

    backend = modal.Function.from_name(BACKEND_APP_NAME, BACKEND_FUNCTION_NAME)
    history_backend = modal.Function.from_name(BACKEND_APP_NAME, HISTORY_FUNCTION_NAME)
    bundle_backend = modal.Function.from_name(BACKEND_APP_NAME, BUNDLE_FUNCTION_NAME)
    recovery_backend = modal.Function.from_name(
        RECOVERY_APP_NAME,
        RECOVERY_FUNCTION_NAME,
    )
    download_root.mkdir(parents=True, exist_ok=True)

    def prepare_inputs(person_upload, garment_upload, category, photo_type, steps, seed):
        config = validate_generation_config(category, photo_type, steps, seed)
        person_preprocessed = read_upload(person_upload, "Person image")
        garment_preprocessed = read_upload(garment_upload, "Garment image")
        return config, person_preprocessed, garment_preprocessed

    def stage_inputs(test_id, person_preprocessed, garment_preprocessed):
        person_names = artifact_filenames("person", person_preprocessed)
        garment_names = artifact_filenames("garment", garment_preprocessed)
        record = build_preprocessing_record(
            person_preprocessed,
            garment_preprocessed,
            created_at_utc=status_event(
                test_id,
                "validated",
                "Stage originals and inference-ready copies",
            )["utc"],
        )
        test_dir = Path(TESTS_DIR) / test_id
        studio_volume.reload()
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
        write_json_atomic(test_dir / "preprocessing.json", record)
        studio_volume.commit()
        return record

    def validate_inputs(person_image, garment_image, category, photo_type, steps, seed):
        try:
            config, person_preprocessed, garment_preprocessed = prepare_inputs(
                person_image,
                garment_image,
                category,
                photo_type,
                steps,
                seed,
            )
        except RequestValidationError as error:
            return f"NOT READY | {error}"

        return (
            "READY | "
            f"{preprocessing_summary('Person', person_preprocessed)} | "
            f"{preprocessing_summary('Garment', garment_preprocessed)} | "
            f"{config.category}, {config.photo_type}, {config.steps} steps, seed {config.seed}. "
            "This validation did not allocate a GPU."
        )

    def save_download(test_id: str, filename: str, payload: bytes) -> str:
        safe_id = validate_test_id(test_id)
        target_dir = download_root / safe_id
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / filename
        target.write_bytes(payload)
        return str(target)

    def generate(person_image, garment_image, category, photo_type, steps, seed):
        test_id = new_test_id()
        try:
            config, person_preprocessed, garment_preprocessed = prepare_inputs(
                person_image,
                garment_image,
                category,
                photo_type,
                steps,
                seed,
            )
            stage_inputs(test_id, person_preprocessed, garment_preprocessed)
            print(
                json.dumps(
                    status_event(
                        test_id,
                        "queued",
                        "Wait for the single GPU backend container",
                    ),
                    sort_keys=True,
                )
            )

            response = validate_backend_response(
                backend.remote(
                    person_preprocessed.inference_bytes,
                    garment_preprocessed.inference_bytes,
                    config.category,
                    config.photo_type,
                    config.steps,
                    config.seed,
                    test_id,
                )
            )
            metadata = response["metadata"]
            result_image = Image.open(io.BytesIO(response["result_png"])).convert("RGB")
            comparison_image = Image.open(io.BytesIO(response["comparison_png"])).convert("RGB")
            comparison_file = save_download(
                test_id,
                f"{test_id}-comparison.png",
                response["comparison_png"],
            )
            bundle_file = save_download(
                test_id,
                f"{test_id}-results.zip",
                response["bundle_zip"],
            )
            status = (
                f"SUCCESS | Test {test_id} | "
                f"Load {metadata['load_seconds']}s | "
                f"Inference {metadata['inference_seconds']}s | "
                f"Peak allocated {metadata['peak_allocated_gib']} GiB. "
                "Review the comparison before judging quality."
            )
            return result_image, comparison_image, comparison_file, bundle_file, status
        except RequestValidationError as error:
            raise gr.Error(str(error)) from error
        except Exception as error:
            print(f"Backend call failed for {test_id}: {safe_error_summary(error)}")
            raise gr.Error(friendly_error_message(error, test_id)) from error

    def refresh_history():
        try:
            records = history_backend.remote(25)
            return history_rows(records), f"Loaded {len(records)} recent tests."
        except Exception as error:
            print(f"History refresh failed: {safe_error_summary(error)}")
            raise gr.Error("Test history could not be loaded. Check the backend logs.") from error

    def download_existing(test_id: str):
        try:
            safe_id = validate_test_id(test_id)
            payload = bundle_backend.remote(safe_id)
            path = save_download(safe_id, f"{safe_id}-results.zip", payload)
            return path, f"Bundle ready for {safe_id}."
        except RequestValidationError as error:
            raise gr.Error(str(error)) from error
        except Exception as error:
            print(f"Bundle download failed: {safe_error_summary(error)}")
            raise gr.Error("That result bundle could not be loaded.") from error

    def recover_saved_result(test_id: str):
        """Recover a durable v2 result through the CPU-only recovery service."""

        try:
            safe_id = validate_legacy_test_id(test_id)
            response = validate_recovery_response(recovery_backend.remote(safe_id))
            result_image = Image.open(io.BytesIO(response["result_png"]))
            result_image.load()
            result_image = result_image.convert("RGB")
            cleanup_expired_recovery_downloads(
                recovery_download_root,
                max_age_seconds=RECOVERY_DOWNLOAD_TTL_SECONDS,
            )
            staged_download = stage_recovery_download(
                recovery_download_root,
                safe_id,
                response["result_png"],
                max_bytes=MAX_RECOVERY_RESULT_BYTES,
            )
            return (
                result_image,
                str(staged_download.path),
                response["metadata"],
                recovery_status(response)
                + f" Download SHA256: {staged_download.sha256}."
                + " Download promptly; if the link expires, sign in and click "
                "Recover Result again. This never reruns inference.",
            )
        except RequestValidationError as error:
            raise gr.Error(str(error)) from error
        except RecoveryRecordError as error:
            raise gr.Error(str(error)) from error
        except DownloadStagingError as error:
            raise gr.Error(str(error)) from error
        except Exception as error:
            print(f"Result recovery failed: {safe_error_summary(error)}")
            raise gr.Error(friendly_recovery_error(error)) from error

    with gr.Blocks(title="FASHN Virtual Try-On Testing Studio v3") as demo:
        gr.Markdown("# FASHN Virtual Try-On Testing Studio v3")
        gr.Markdown(
            "Validate authorized evaluation photographs, run one controlled test, "
            "and download the comparison and complete evidence bundle."
        )

        with gr.Tab("Generate"):
            with gr.Row():
                person = gr.Image(
                    label="Person Image",
                    type="filepath",
                    image_mode=None,
                    sources=["upload"],
                    height=360,
                )
                garment = gr.Image(
                    label="Garment Image",
                    type="filepath",
                    image_mode=None,
                    sources=["upload"],
                    height=360,
                )
                result = gr.Image(
                    label="Generated Result",
                    type="pil",
                    height=360,
                    interactive=False,
                )

            with gr.Row():
                category = gr.Dropdown(
                    choices=list(ALLOWED_CATEGORIES),
                    value="tops",
                    label="Garment Category",
                )
                photo_type = gr.Dropdown(
                    choices=list(ALLOWED_PHOTO_TYPES),
                    value="flat-lay",
                    label="Garment Photo Type",
                )
                steps = gr.Slider(
                    minimum=MIN_STEPS,
                    maximum=MAX_STEPS,
                    value=20,
                    step=STEP_INCREMENT,
                    label="Diffusion Steps",
                )
                seed = gr.Number(value=42, precision=0, label="Random Seed")

            with gr.Row():
                validate_button = gr.Button("Validate Inputs")
                generate_button = gr.Button("Generate Try-On", variant="primary")

            status = gr.Textbox(label="Status", interactive=False)
            comparison = gr.Image(
                label="Person Garment Result Comparison",
                type="pil",
                interactive=False,
            )
            with gr.Row():
                comparison_download = gr.File(label="Download Comparison")
                bundle_download = gr.File(label="Download Complete Test Bundle")

            gr.Markdown("## Recover Saved Result")
            gr.Markdown(
                "Enter the 32-character test ID from Studio v2. Recovery reads the "
                "saved result from persistent storage and does not start a GPU generation."
            )
            with gr.Row():
                recovery_test_id = gr.Textbox(
                    label="Recover Result Test ID",
                    placeholder="0123456789abcdef0123456789abcdef",
                )
                recovery_button = gr.Button("Recover Result")
            with gr.Row():
                recovered_download = gr.File(label="Download Recovered Result")
                recovered_metadata = gr.JSON(label="Recovered Test Metadata")

            inputs = [person, garment, category, photo_type, steps, seed]
            validate_button.click(
                fn=validate_inputs,
                inputs=inputs,
                outputs=status,
                queue=False,
            )
            generate_button.click(
                fn=generate,
                inputs=inputs,
                outputs=[
                    result,
                    comparison,
                    comparison_download,
                    bundle_download,
                    status,
                ],
                queue=False,
                concurrency_limit=1,
            )
            recovery_button.click(
                fn=recover_saved_result,
                inputs=recovery_test_id,
                outputs=[result, recovered_download, recovered_metadata, status],
                queue=False,
            )

        with gr.Tab("Test History"):
            refresh_button = gr.Button("Refresh Test History")
            history_status = gr.Textbox(label="History Status", interactive=False)
            history = gr.Dataframe(
                headers=[
                    "Test ID",
                    "Status",
                    "Created UTC",
                    "Category",
                    "Photo Type",
                    "Steps",
                    "Seed",
                    "Seconds",
                ],
                datatype=["str", "str", "str", "str", "str", "number", "number", "number"],
                interactive=False,
                wrap=True,
            )
            refresh_button.click(
                fn=refresh_history,
                outputs=[history, history_status],
                queue=False,
            )

            selected_test_id = gr.Textbox(label="Test ID to Download")
            download_button = gr.Button("Prepare Existing Test Bundle")
            existing_bundle = gr.File(label="Existing Test Bundle")
            download_button.click(
                fn=download_existing,
                inputs=selected_test_id,
                outputs=[existing_bundle, history_status],
                queue=False,
            )

    api = FastAPI()
    return gr.mount_gradio_app(
        api,
        demo,
        path="/",
        auth=(username, password),
        show_api=False,
        show_error=False,
        max_file_size="10mb",
        allowed_paths=[str(download_root.resolve())],
    )


if __name__ == "__main__":
    raise SystemExit(
        "This is a Modal deployment module. Use 'modal deploy -m fashn_modal.studio_v3' "
        "only after deployment approval."
    )


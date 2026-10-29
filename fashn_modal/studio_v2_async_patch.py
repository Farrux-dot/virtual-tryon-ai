"""CPU-only asynchronous Studio patch targeting the existing Studio v2 app.

The web container validates and persists uploads, submits one Modal Function
Call with ``spawn``, and returns immediately.  Status refresh, cancellation,
and result recovery are explicit user actions.  This module defines deployable
objects but never deploys or invokes them at import time.
"""

from __future__ import annotations

import modal

from fashn_modal.async_jobs import ASYNC_JOB_NAMESPACE
from fashn_modal.config import (
    MAX_RECOVERY_RESULT_BYTES,
    STUDIO_PACKAGES,
    VOLUME_MOUNT,
    VOLUME_NAME,
)
from fashn_modal.studio_v2_session import (
    REAUTHENTICATION_MESSAGE,
    SESSION_POLICY,
)


STUDIO_APP_NAME = "fashn-testing-studio"
BACKEND_APP_NAME = "fashn-vton-backend"
BACKEND_FUNCTION_NAME = "generate_tryon"
AUTH_SECRET_NAME = "fashn-testing-auth"
DOWNLOAD_ROOT = "/tmp/fashn-studio-v2-async-downloads"


studio_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(*STUDIO_PACKAGES)
    .add_local_python_source("fashn_modal")
)

studio_app = modal.App(STUDIO_APP_NAME)
app = studio_app
volume = modal.Volume.from_name(VOLUME_NAME)
studio_auth = modal.Secret.from_name(AUTH_SECRET_NAME)


@studio_app.function(
    image=studio_image,
    secrets=[studio_auth],
    cpu=0.5,
    memory=1024,
    volumes={str(VOLUME_MOUNT): volume},
    timeout=600,
    max_containers=SESSION_POLICY.max_containers,
    min_containers=SESSION_POLICY.min_containers,
    scaledown_window=SESSION_POLICY.scaledown_window_seconds,
)
@modal.asgi_app()
def web_studio():
    import io
    import os
    from pathlib import Path

    from fastapi import FastAPI
    import gradio as gr
    from PIL import Image

    from fashn_modal.async_jobs import (
        AsyncJobService,
        CallPoll,
        JobStore,
        LEGACY_RESULT_NAMESPACE,
        status_text,
        validate_job_id,
    )
    from fashn_modal.core import (
        RequestValidationError,
        safe_error_summary,
        validate_generation_config,
    )
    from fashn_modal.download_staging import (
        cleanup_expired_recovery_downloads,
        stage_recovery_download,
    )
    from fashn_modal.preprocessing import read_upload
    from fashn_modal.recovery import (
        RecoveryRecordError,
        load_legacy_result,
    )
    from fashn_modal.studio_v2_session import credentials_match

    username = os.environ.get("FASHN_TEST_USER", "")
    password = os.environ.get("FASHN_TEST_PASSWORD", "")
    if not username or not password:
        raise RuntimeError("Studio authentication secret is incomplete.")

    backend = modal.Function.from_name(BACKEND_APP_NAME, BACKEND_FUNCTION_NAME)
    job_root = Path(VOLUME_MOUNT) / ASYNC_JOB_NAMESPACE
    legacy_root = Path(VOLUME_MOUNT) / LEGACY_RESULT_NAMESPACE
    download_root = Path(DOWNLOAD_ROOT)

    class ModalGateway:
        def spawn(self, *args):
            call = backend.spawn(*args)
            return call.object_id

        def poll(self, call_id: str) -> CallPoll:
            call = modal.FunctionCall.from_id(call_id)
            try:
                return CallPoll("completed", response=call.get(timeout=0))
            except TimeoutError:
                return CallPoll("pending")
            except modal.exception.InputCancellation:
                return CallPoll("cancelled")
            except modal.exception.NotFoundError:
                return CallPoll("not_found")
            except modal.exception.OutputExpiredError:
                return CallPoll("output_expired")
            except Exception as error:
                return CallPoll(
                    "failed",
                    detail=f"{type(error).__name__}: backend execution failed",
                )

        def cancel(self, call_id: str) -> None:
            modal.FunctionCall.from_id(call_id).cancel(terminate_containers=False)

    def authenticate(submitted_username: str, submitted_password: str) -> bool:
        return credentials_match(
            submitted_username,
            submitted_password,
            username,
            password,
        )

    def current_service() -> tuple[JobStore, AsyncJobService]:
        volume.reload()
        store = JobStore(job_root)
        return store, AsyncJobService(store, ModalGateway(), legacy_root)

    def commit_record() -> None:
        volume.commit()

    def submit_job(person_upload, garment_upload, category, photo_type, steps, seed):
        try:
            # Validation is intentionally complete before ``spawn`` can run.
            person = read_upload(person_upload, "Person image")
            garment = read_upload(garment_upload, "Garment image")
            config = validate_generation_config(category, photo_type, steps, seed)
            _, service = current_service()
            submission = service.submit(
                person,
                garment,
                config,
                before_spawn=commit_record,
            )
            commit_record()
            record = submission.record
            prefix = "SUBMITTED" if submission.created else "EXISTING JOB REUSED"
            return record["job_id"], f"{prefix}. {status_text(record)}", None, None
        except RequestValidationError as error:
            raise gr.Error(str(error)) from error
        except Exception as error:
            print("Async submission failed:", type(error).__name__)
            raise gr.Error(
                "The job could not be submitted. No automatic retry was attempted. "
                + safe_error_summary(error)
            ) from error

    def _recover(record: dict):
        if record.get("state") != "Completed":
            return None, None, status_text(record)
        recovered = load_legacy_result(legacy_root, record["job_id"])
        cleanup_expired_recovery_downloads(
            download_root,
            max_age_seconds=3_600,
        )
        staged = stage_recovery_download(
            download_root,
            record["job_id"],
            recovered["result_png"],
            max_bytes=MAX_RECOVERY_RESULT_BYTES,
        )
        image = Image.open(io.BytesIO(recovered["result_png"])).convert("RGB")
        return image, str(staged.path), status_text(record)

    def refresh_job(job_id):
        try:
            safe_id = validate_job_id(job_id)
            _, service = current_service()
            record = service.refresh(safe_id)
            commit_record()
            image, download, message = _recover(record)
            return image, download, message
        except (RequestValidationError, RecoveryRecordError) as error:
            raise gr.Error(str(error)) from error
        except Exception as error:
            print("Async refresh failed:", type(error).__name__)
            raise gr.Error("The job status could not be refreshed safely.") from error

    def cancel_job(job_id):
        try:
            safe_id = validate_job_id(job_id)
            _, service = current_service()
            record = service.cancel(safe_id)
            commit_record()
            return status_text(record)
        except RequestValidationError as error:
            raise gr.Error(str(error)) from error
        except Exception as error:
            print("Async cancellation failed:", type(error).__name__)
            raise gr.Error(
                "Cancellation was not confirmed. The job was not marked cancelled."
            ) from error

    def recover_job(job_id):
        try:
            safe_id = validate_job_id(job_id)
            _, service = current_service()
            record = service.refresh(safe_id)
            commit_record()
            image, download, message = _recover(record)
            if image is None:
                raise gr.Error("This job does not have a verified saved result yet.")
            return image, download, message
        except gr.Error:
            raise
        except (RequestValidationError, RecoveryRecordError) as error:
            raise gr.Error(str(error)) from error
        except Exception as error:
            print("Async recovery failed:", type(error).__name__)
            raise gr.Error("The saved result could not be recovered safely.") from error

    with gr.Blocks(title="FASHN Virtual Try-On - Asynchronous Studio v2") as demo:
        gr.Markdown("# FASHN Virtual Try-On - Asynchronous Testing Studio")
        gr.Markdown(
            "Submit once, keep the Job ID, and refresh status without holding a "
            "browser request open while an NVIDIA L4 is being scheduled."
        )
        gr.Markdown(f"**Session notice:** {REAUTHENTICATION_MESSAGE}")

        with gr.Row():
            person = gr.File(
                label="Person Image (JPEG, PNG, or WebP)",
                file_types=["image"],
                type="filepath",
            )
            garment = gr.File(
                label="Garment Image (JPEG, PNG, or WebP)",
                file_types=["image"],
                type="filepath",
            )
            result = gr.Image(
                label="Generated Result",
                type="pil",
                height=400,
                interactive=False,
            )

        with gr.Row():
            category = gr.Dropdown(
                choices=["tops", "bottoms", "one-pieces"],
                value="tops",
                label="Garment Category",
            )
            photo_type = gr.Dropdown(
                choices=["flat-lay", "model"],
                value="flat-lay",
                label="Garment Photo Type",
            )
            steps = gr.Slider(
                minimum=10,
                maximum=50,
                step=5,
                value=20,
                label="Diffusion Steps",
            )
            seed = gr.Number(value=42, precision=0, label="Random Seed")

        submit = gr.Button("Submit Generation Job", variant="primary")
        job_id = gr.Textbox(
            label="Job ID",
            placeholder="A successful submission returns a 32-character Job ID.",
        )
        with gr.Row():
            refresh = gr.Button("Refresh Status")
            recover = gr.Button("Recover Result")
            cancel = gr.Button("Cancel This Job", variant="stop")
        status = gr.Textbox(label="Verified Job Status", interactive=False, lines=3)
        download = gr.File(label="Download Generated PNG", interactive=False)

        submit.click(
            fn=submit_job,
            inputs=[person, garment, category, photo_type, steps, seed],
            outputs=[job_id, status, result, download],
            queue=False,
            concurrency_limit=1,
        )
        refresh.click(
            fn=refresh_job,
            inputs=[job_id],
            outputs=[result, download, status],
            queue=False,
            concurrency_limit=1,
        )
        recover.click(
            fn=recover_job,
            inputs=[job_id],
            outputs=[result, download, status],
            queue=False,
            concurrency_limit=1,
        )
        cancel.click(
            fn=cancel_job,
            inputs=[job_id],
            outputs=[status],
            queue=False,
            concurrency_limit=1,
        )

    api = FastAPI()
    return gr.mount_gradio_app(
        api,
        demo,
        path="/",
        auth=authenticate,
        auth_message=REAUTHENTICATION_MESSAGE,
        show_api=False,
        max_file_size="50mb",
        allowed_paths=[str(download_root.resolve())],
    )


if __name__ == "__main__":
    raise SystemExit(
        "This patch targets the existing Studio v2 application. Deploy only after "
        "explicit approval and after recording the current deployment version."
    )

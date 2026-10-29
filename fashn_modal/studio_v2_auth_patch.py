"""Reviewed Studio v2 authentication reliability patch.

This module is intentionally not deployed by local tests. It preserves the
existing Studio v2 interface and backend contract while allowing its CPU web
container to shut down after twenty minutes of inactivity. When a shutdown or
other replacement discards Gradio's process-local login state, the browser must
refresh and sign in again before generating.
"""

from __future__ import annotations

import modal

from fashn_modal.studio_v2_session import (
    REAUTHENTICATION_MESSAGE,
    SESSION_POLICY,
    credentials_match,
)


STUDIO_V2_APP_NAME = "fashn-testing-studio"
STUDIO_V2_BACKEND_APP_NAME = "fashn-vton-backend"
STUDIO_V2_BACKEND_FUNCTION_NAME = "generate_tryon"
STUDIO_V2_SECRET_NAME = "fashn-testing-auth"


studio_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "gradio==5.50.0",
        "fastapi==0.116.1",
        "pillow",
    )
    .add_local_python_source("fashn_modal")
)

studio_app = modal.App(STUDIO_V2_APP_NAME)
app = studio_app
studio_auth = modal.Secret.from_name(STUDIO_V2_SECRET_NAME)


@studio_app.function(
    image=studio_image,
    secrets=[studio_auth],
    cpu=0.5,
    memory=1024,
    timeout=600,
    max_containers=SESSION_POLICY.max_containers,
    min_containers=SESSION_POLICY.min_containers,
    scaledown_window=SESSION_POLICY.scaledown_window_seconds,
)
@modal.asgi_app()
def web_studio():
    import io
    import os

    from fastapi import FastAPI
    import gradio as gr
    from PIL import Image

    username = os.environ.get("FASHN_TEST_USER", "")
    password = os.environ.get("FASHN_TEST_PASSWORD", "")
    if not username or not password:
        raise RuntimeError("Studio authentication secret is incomplete.")

    backend = modal.Function.from_name(
        STUDIO_V2_BACKEND_APP_NAME,
        STUDIO_V2_BACKEND_FUNCTION_NAME,
    )

    def authenticate(submitted_username: str, submitted_password: str) -> bool:
        return credentials_match(
            submitted_username,
            submitted_password,
            username,
            password,
        )

    def generate(person_img, garment_img, category, photo_type, steps, seed):
        if person_img is None or garment_img is None:
            raise gr.Error("Upload both images first.")

        def encode(img):
            buffer = io.BytesIO()
            img.convert("RGB").save(buffer, format="PNG")
            return buffer.getvalue()

        person_bytes = encode(person_img)
        garment_bytes = encode(garment_img)

        if max(len(person_bytes), len(garment_bytes)) > 10_000_000:
            raise gr.Error("Image exceeds 10 MB limit.")

        try:
            output_bytes, metadata = backend.remote(
                person_bytes,
                garment_bytes,
                category,
                photo_type,
                int(steps),
                int(seed),
            )
        except Exception as error:
            print("Backend call failed:", type(error).__name__)
            raise gr.Error("Generation failed. Check the Modal backend logs.") from error

        result_img = Image.open(io.BytesIO(output_bytes)).convert("RGB")
        message = (
            f"SUCCESS | Test: {metadata['test_id']} | "
            f"Time: {metadata['duration_seconds']}s | "
            f"Steps: {metadata['steps']}"
        )
        return result_img, message

    with gr.Blocks(title="FASHN Virtual Try-On Testing Studio") as demo:
        gr.Markdown("# FASHN Virtual Try-On - Testing Studio")
        gr.Markdown("Upload a person and garment, then generate a try-on image.")
        gr.Markdown(f"**Session notice:** {REAUTHENTICATION_MESSAGE}")

        with gr.Row():
            person = gr.Image(label="Person Image", type="pil", height=400)
            garment = gr.Image(label="Garment Image", type="pil", height=400)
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

        with gr.Row():
            steps = gr.Slider(
                minimum=10,
                maximum=50,
                step=5,
                value=20,
                label="Diffusion Steps",
            )
            seed = gr.Number(value=42, precision=0, label="Random Seed")

        button = gr.Button("Generate Try-On", variant="primary")
        status = gr.Textbox(label="Generation Status", interactive=False)
        button.click(
            fn=generate,
            inputs=[person, garment, category, photo_type, steps, seed],
            outputs=[result, status],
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
        max_file_size="10mb",
    )


if __name__ == "__main__":
    raise SystemExit(
        "This patch targets the existing Studio v2 application. Deploy only after "
        "explicit approval and after recording the current deployment version."
    )


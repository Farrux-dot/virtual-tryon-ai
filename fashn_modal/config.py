"""Shared, side-effect-free configuration for the Modal backend and Studio."""

from pathlib import PurePosixPath


SOURCE_REVISION = "7c0f10af3f91ad4048fe9729c470a13ef905d25a"

DEPLOYMENT_CHANNEL = "v3-canary"

BACKEND_APP_NAME = "fashn-vton-backend-v3-canary"
BACKEND_FUNCTION_NAME = "generate_tryon"
HISTORY_FUNCTION_NAME = "list_test_history"
BUNDLE_FUNCTION_NAME = "get_test_bundle"

RECOVERY_APP_NAME = "fashn-result-recovery-v3-canary"
RECOVERY_FUNCTION_NAME = "recover_result"

STUDIO_APP_NAME = "fashn-testing-studio-v3-canary"
STUDIO_FUNCTION_NAME = "web_studio"
STUDIO_SECRET_NAME = "fashn-testing-auth"

VOLUME_NAME = "fashn-vton-storage"
VOLUME_MOUNT = PurePosixPath("/mnt/fashn")
WEIGHTS_DIR = VOLUME_MOUNT / "weights"
HF_CACHE_DIR = VOLUME_MOUNT / "huggingface-cache"
TEST_STORAGE_NAMESPACE = "studio_tests_v3_canary"
TESTS_DIR = VOLUME_MOUNT / TEST_STORAGE_NAMESPACE
LEGACY_TEST_STORAGE_NAMESPACE = "studio_tests"
LEGACY_TESTS_DIR = VOLUME_MOUNT / LEGACY_TEST_STORAGE_NAMESPACE
DOWNLOAD_NAMESPACE = "fashn-studio-v3-canary-downloads"
RECOVERY_DOWNLOAD_SUBDIRECTORY = "recovery"
RECOVERY_DOWNLOAD_TTL_SECONDS = 3_600
STUDIO_DOWNLOAD_WINDOW_SECONDS = 600
REQUIRED_WEIGHT_FILES = (
    "model.safetensors",
    "dwpose/yolox_l.onnx",
    "dwpose/dw-ll_ucoco_384.onnx",
)

GPU_TYPE = "L4"
MAX_IMAGE_BYTES = 10_000_000
MAX_ORIGINAL_IMAGE_BYTES = 50_000_000
MAX_IMAGE_PIXELS = 40_000_000
MAX_IMAGE_SIDE = 8_192
JPEG_QUALITY_STEPS = (95, 92, 88, 85, 80)
MAX_HISTORY_ROWS = 100
MAX_RECOVERY_RESULT_BYTES = 50_000_000
MAX_RECOVERY_METADATA_BYTES = 128_000

ALLOWED_CATEGORIES = ("tops", "bottoms", "one-pieces")
ALLOWED_PHOTO_TYPES = ("flat-lay", "model")
MIN_STEPS = 10
MAX_STEPS = 50
STEP_INCREMENT = 5
MIN_SEED = 0
MAX_SEED = 2**32 - 1

PYTHON_VERSION = "3.12"
MODAL_CLIENT_VERSION = "1.6.2"
TORCH_VERSION = "2.8.0"
TORCHVISION_VERSION = "0.23.0"
PYTORCH_INDEX_URL = "https://download.pytorch.org/whl/cu128"
ONNXRUNTIME_BUILD_VERSION = "1.31.0"
ONNXRUNTIME_RUNTIME_VERSION = "1.26.0"

GPU_PACKAGES = (
    "transformers==4.56.0",
    "einops==0.8.2",
    "fashn-human-parser==0.1.1",
    "onnx==1.19.1",
    f"onnxruntime-gpu=={ONNXRUNTIME_BUILD_VERSION}",
    "opencv-python==5.0.0.93",
    "safetensors==0.4.5",
    "huggingface_hub==0.26.2",
    "pillow==11.0.0",
    "numpy==1.26.4",
    "matplotlib==3.9.2",
    "tqdm==4.66.6",
)

STUDIO_PACKAGES = (
    "gradio==5.50.0",
    "fastapi==0.116.1",
    "pillow==11.0.0",
)

RECOVERY_PACKAGES = (
    "pillow==11.0.0",
)

BACKEND_RESPONSE_KEYS = frozenset(
    {
        "test_id",
        "result_png",
        "comparison_png",
        "bundle_zip",
        "metadata",
    }
)

RECOVERY_RESPONSE_KEYS = frozenset(
    {
        "test_id",
        "result_png",
        "metadata",
        "metadata_warning",
    }
)


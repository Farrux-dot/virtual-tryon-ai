"""CPU-only validation and preprocessing for Studio image uploads."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from io import BytesIO
from pathlib import Path
from typing import Any
import warnings

from PIL import Image, ImageOps, UnidentifiedImageError

from .config import (
    JPEG_QUALITY_STEPS,
    MAX_IMAGE_BYTES,
    MAX_IMAGE_PIXELS,
    MAX_IMAGE_SIDE,
    MAX_ORIGINAL_IMAGE_BYTES,
)
from .core import RequestValidationError


ALLOWED_IMAGE_FORMATS = frozenset({"JPEG", "PNG", "WEBP"})
FORMAT_EXTENSIONS = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}
EXIF_ORIENTATION_TAG = 274


@dataclass(frozen=True)
class PreprocessedImage:
    """One validated upload and the byte payload prepared for inference."""

    original_bytes: bytes
    inference_bytes: bytes
    image: Image.Image
    metadata: dict[str, Any]

    @property
    def original_extension(self) -> str:
        return FORMAT_EXTENSIONS[self.metadata["original_format"]]

    @property
    def inference_extension(self) -> str:
        return FORMAT_EXTENSIONS[self.metadata["inference_format"]]


def _read_image(payload: bytes, label: str) -> tuple[Image.Image, str, int]:
    if not isinstance(payload, (bytes, bytearray)):
        raise RequestValidationError(f"{label} must be an uploaded image.")
    normalized = bytes(payload)
    if not normalized:
        raise RequestValidationError(f"{label} is empty.")
    if len(normalized) > MAX_ORIGINAL_IMAGE_BYTES:
        limit_mb = MAX_ORIGINAL_IMAGE_BYTES / 1_000_000
        raise RequestValidationError(
            f"{label} exceeds the {limit_mb:g} MB upload safety limit."
        )

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(normalized)) as candidate:
                detected_format = str(candidate.format or "").upper()
                if detected_format not in ALLOWED_IMAGE_FORMATS:
                    raise RequestValidationError(
                        f"{label} must be a JPEG, PNG, or WebP image."
                    )
                candidate.verify()

            with Image.open(BytesIO(normalized)) as reopened:
                if getattr(reopened, "n_frames", 1) != 1:
                    raise RequestValidationError(
                        f"{label} must be a still image; animations are not supported."
                    )
                orientation = int(reopened.getexif().get(EXIF_ORIENTATION_TAG, 1))
                width, height = reopened.size
                if width <= 0 or height <= 0:
                    raise RequestValidationError(f"{label} has invalid dimensions.")
                if width * height > MAX_IMAGE_PIXELS:
                    raise RequestValidationError(
                        f"{label} has too many pixels; the limit is "
                        f"{MAX_IMAGE_PIXELS:,} pixels."
                    )
                reopened.load()
                image = reopened.copy()
    except RequestValidationError:
        raise
    except (
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
        UnidentifiedImageError,
        OSError,
        SyntaxError,
        ValueError,
    ) as exc:
        raise RequestValidationError(
            f"{label} is corrupted or is not a readable JPEG, PNG, or WebP image."
        ) from exc

    return image, detected_format, orientation


def _has_alpha(image: Image.Image) -> bool:
    return image.mode in {"RGBA", "LA"} or (
        image.mode == "P" and "transparency" in image.info
    )


def _encode_png(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="PNG", optimize=True, compress_level=9)
    return buffer.getvalue()


def _encode_webp(image: Image.Image, *, lossless: bool, quality: int = 95) -> bytes:
    buffer = BytesIO()
    image.save(
        buffer,
        format="WEBP",
        lossless=lossless,
        quality=quality,
        method=6,
    )
    return buffer.getvalue()


def _encode_jpeg(image: Image.Image, quality: int) -> bytes:
    buffer = BytesIO()
    image.convert("RGB").save(
        buffer,
        format="JPEG",
        quality=quality,
        optimize=True,
        progressive=True,
        subsampling=0,
    )
    return buffer.getvalue()


def _resized_copy(image: Image.Image, max_side: int) -> Image.Image:
    resized = image.copy()
    resized.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return resized


def _fit_lossy(
    image: Image.Image,
    *,
    use_webp: bool,
) -> tuple[bytes, Image.Image, str, dict[str, Any]]:
    working = image
    for attempt in range(8):
        for quality in JPEG_QUALITY_STEPS:
            if use_webp:
                payload = _encode_webp(working, lossless=False, quality=quality)
                output_format = "WEBP"
                method = "webp-lossy"
            else:
                payload = _encode_jpeg(working, quality)
                output_format = "JPEG"
                method = "jpeg"
            if len(payload) <= MAX_IMAGE_BYTES:
                return payload, working, output_format, {
                    "method": method,
                    "lossless": False,
                    "quality": quality,
                    "optimize": True,
                }

        ratio = (MAX_IMAGE_BYTES * 0.92 / max(len(payload), 1)) ** 0.5
        next_side = max(256, int(max(working.size) * min(0.9, ratio)))
        if next_side >= max(working.size):
            next_side = max(256, int(max(working.size) * 0.85))
        if next_side >= max(working.size):
            break
        working = _resized_copy(working, next_side)

    raise RequestValidationError(
        "The image could not be prepared within the 10 MB inference limit without "
        "excessive compression. Use a smaller photograph."
    )


def preprocess_image(payload: bytes, label: str) -> PreprocessedImage:
    """Validate, orient, and size one upload without upscaling it."""

    original_bytes = bytes(payload) if isinstance(payload, (bytes, bytearray)) else payload
    image, original_format, orientation = _read_image(original_bytes, label)
    original_dimensions = list(image.size)
    orientation_applied = orientation not in (0, 1)
    oriented = ImageOps.exif_transpose(image)
    oriented_dimensions = list(oriented.size)
    alpha = _has_alpha(oriented)
    normalized = oriented.convert("RGBA" if alpha else "RGB")
    if max(normalized.size) > MAX_IMAGE_SIDE:
        normalized = _resized_copy(normalized, MAX_IMAGE_SIDE)

    requires_reencode = (
        orientation_applied
        or normalized.size != tuple(original_dimensions)
        or len(original_bytes) > MAX_IMAGE_BYTES
    )
    if not requires_reencode:
        inference_bytes = original_bytes
        inference_format = original_format
        inference_image = normalized
        compression = {
            "method": "original-passthrough",
            "lossless": None,
            "quality": None,
            "optimize": False,
        }
    else:
        inference_bytes = b""
        inference_format = original_format
        inference_image = normalized
        compression: dict[str, Any]

        if original_format == "PNG":
            inference_bytes = _encode_png(normalized)
            compression = {
                "method": "png-optimize",
                "lossless": True,
                "quality": None,
                "optimize": True,
            }
            inference_format = "PNG"
        elif original_format == "WEBP":
            inference_bytes = _encode_webp(normalized, lossless=True)
            compression = {
                "method": "webp-lossless",
                "lossless": True,
                "quality": 100,
                "optimize": True,
            }
            inference_format = "WEBP"
        else:
            inference_bytes = _encode_jpeg(normalized, JPEG_QUALITY_STEPS[0])
            compression = {
                "method": "jpeg",
                "lossless": False,
                "quality": JPEG_QUALITY_STEPS[0],
                "optimize": True,
            }
            inference_format = "JPEG"

        if len(inference_bytes) > MAX_IMAGE_BYTES:
            inference_bytes, inference_image, inference_format, compression = _fit_lossy(
                normalized,
                use_webp=alpha,
            )

    metadata = {
        "original_format": original_format,
        "original_dimensions": original_dimensions,
        "original_bytes": len(original_bytes),
        "original_sha256": hashlib.sha256(original_bytes).hexdigest(),
        "exif_orientation": orientation,
        "orientation_applied": orientation_applied,
        "oriented_dimensions": oriented_dimensions,
        "inference_format": inference_format,
        "inference_dimensions": list(inference_image.size),
        "inference_bytes": len(inference_bytes),
        "inference_sha256": hashlib.sha256(inference_bytes).hexdigest(),
        "resized": inference_image.size != tuple(oriented_dimensions),
        "scale": round(max(inference_image.size) / max(oriented_dimensions), 6),
        "has_alpha": alpha,
        "reencoded": inference_bytes != original_bytes,
        "compression": compression,
    }
    return PreprocessedImage(
        original_bytes=original_bytes,
        inference_bytes=inference_bytes,
        image=inference_image.copy(),
        metadata=metadata,
    )


def read_upload(upload: Any, label: str) -> PreprocessedImage:
    """Read a Gradio filepath or bytes value and preprocess its exact contents."""

    if upload is None:
        raise RequestValidationError(f"Upload the {label.lower()} first.")
    if isinstance(upload, (bytes, bytearray)):
        payload = bytes(upload)
    else:
        candidate = (
            upload
            if isinstance(upload, (str, Path))
            else getattr(upload, "name", upload)
        )
        try:
            path = Path(candidate)
        except TypeError as exc:
            raise RequestValidationError(f"{label} must be an uploaded image.") from exc
        if not path.is_file():
            raise RequestValidationError(f"{label} upload could not be read.")
        try:
            if path.stat().st_size > MAX_ORIGINAL_IMAGE_BYTES:
                limit_mb = MAX_ORIGINAL_IMAGE_BYTES / 1_000_000
                raise RequestValidationError(
                    f"{label} exceeds the {limit_mb:g} MB upload safety limit."
                )
            payload = path.read_bytes()
        except OSError as exc:
            raise RequestValidationError(f"{label} upload could not be read.") from exc
    return preprocess_image(payload, label)


def artifact_filenames(kind: str, result: PreprocessedImage) -> dict[str, str]:
    if kind not in {"person", "garment"}:
        raise ValueError("Artifact kind must be person or garment")
    return {
        "original": f"{kind}-original{result.original_extension}",
        "inference": f"{kind}-inference{result.inference_extension}",
    }


def build_preprocessing_record(
    person: PreprocessedImage,
    garment: PreprocessedImage,
    *,
    created_at_utc: str | None = None,
) -> dict[str, Any]:
    record: dict[str, Any] = {"version": 1, "inputs": {}}
    if created_at_utc:
        record["created_at_utc"] = created_at_utc
    for kind, result in (("person", person), ("garment", garment)):
        names = artifact_filenames(kind, result)
        record["inputs"][kind] = {
            **result.metadata,
            "original_filename": names["original"],
            "inference_filename": names["inference"],
        }
    return record


def validate_preprocessing_record(
    record: Any,
    person: PreprocessedImage,
    garment: PreprocessedImage,
) -> dict[str, Any]:
    try:
        if record["version"] != 1:
            raise ValueError("unsupported preprocessing record version")
        inputs = record["inputs"]
        for kind, result in (("person", person), ("garment", garment)):
            if inputs[kind]["inference_sha256"] != result.metadata["inference_sha256"]:
                raise ValueError(f"{kind} payload checksum mismatch")
            expected = artifact_filenames(kind, result)["inference"]
            if Path(inputs[kind]["inference_filename"]).name != expected:
                raise ValueError(f"{kind} inference filename mismatch")
    except (KeyError, TypeError) as exc:
        raise ValueError("invalid preprocessing record") from exc
    return record


def preprocessing_summary(label: str, result: PreprocessedImage) -> str:
    metadata = result.metadata
    change = "unchanged" if not metadata["reencoded"] else metadata["compression"]["method"]
    return (
        f"{label} {metadata['original_dimensions'][0]}x{metadata['original_dimensions'][1]} "
        f"{metadata['original_format']} -> "
        f"{metadata['inference_dimensions'][0]}x{metadata['inference_dimensions'][1]} "
        f"{metadata['inference_format']}, "
        f"{metadata['inference_bytes'] / 1_000_000:.2f} MB ({change})"
    )

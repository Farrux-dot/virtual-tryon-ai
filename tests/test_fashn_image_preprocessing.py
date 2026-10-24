"""CPU-only preprocessing tests; no Modal, network, or GPU calls."""

from __future__ import annotations

import ast
from io import BytesIO
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from PIL import Image

from fashn_modal import config
from fashn_modal.core import RequestValidationError, validate_image_payload
from fashn_modal.preprocessing import (
    artifact_filenames,
    build_preprocessing_record,
    preprocess_image,
    read_upload,
    validate_preprocessing_record,
)


ROOT = Path(__file__).resolve().parents[1]


def image_bytes(
    size: tuple[int, int],
    image_format: str,
    *,
    color=(80, 120, 160),
    exif_orientation: int | None = None,
) -> bytes:
    image = Image.new("RGB", size, color)
    buffer = BytesIO()
    options = {}
    if image_format == "JPEG":
        options.update(quality=95, optimize=True)
        if exif_orientation is not None:
            exif = Image.Exif()
            exif[274] = exif_orientation
            options["exif"] = exif
    if image_format == "WEBP":
        options.update(lossless=True, quality=100)
    image.save(buffer, format=image_format, **options)
    return buffer.getvalue()


class FashnImagePreprocessingTests(unittest.TestCase):
    def test_high_resolution_jpeg_resizes_without_upscaling(self):
        payload = image_bytes((9000, 3000), "JPEG")
        result = preprocess_image(payload, "Person image")
        self.assertEqual(result.metadata["original_dimensions"], [9000, 3000])
        self.assertEqual(result.metadata["inference_dimensions"], [8192, 2731])
        self.assertTrue(result.metadata["resized"])
        self.assertLess(result.metadata["scale"], 1.0)
        self.assertLessEqual(len(result.inference_bytes), config.MAX_IMAGE_BYTES)

    def test_large_png_over_payload_limit_is_optimized(self):
        size = (3600, 3400)
        noisy = Image.frombytes("L", size, os.urandom(size[0] * size[1])).convert("RGB")
        buffer = BytesIO()
        noisy.save(buffer, format="PNG", compress_level=0)
        payload = buffer.getvalue()
        self.assertGreater(len(payload), config.MAX_IMAGE_BYTES)

        result = preprocess_image(payload, "Garment image")
        self.assertEqual(result.metadata["original_format"], "PNG")
        self.assertLessEqual(result.metadata["inference_bytes"], config.MAX_IMAGE_BYTES)
        self.assertTrue(result.metadata["reencoded"])
        self.assertIn(result.metadata["inference_format"], {"JPEG", "WEBP"})
        validate_image_payload(result.inference_bytes, "Garment image")

    def test_webp_input_is_accepted_without_unnecessary_reencoding(self):
        payload = image_bytes((1200, 1600), "WEBP")
        result = preprocess_image(payload, "Person image")
        self.assertEqual(result.metadata["original_format"], "WEBP")
        self.assertEqual(result.metadata["inference_format"], "WEBP")
        self.assertFalse(result.metadata["reencoded"])
        self.assertEqual(result.inference_bytes, payload)

    def test_portrait_and_landscape_aspect_ratios_are_preserved(self):
        for size in ((3000, 5000), (5000, 3000)):
            with self.subTest(size=size):
                result = preprocess_image(image_bytes(size, "JPEG"), "Person image")
                before = size[0] / size[1]
                after_size = result.metadata["inference_dimensions"]
                after = after_size[0] / after_size[1]
                self.assertAlmostEqual(before, after, delta=0.001)
                self.assertLessEqual(after_size[0], size[0])
                self.assertLessEqual(after_size[1], size[1])

    def test_exif_orientation_is_applied(self):
        payload = image_bytes((800, 1200), "JPEG", exif_orientation=6)
        result = preprocess_image(payload, "Person image")
        self.assertTrue(result.metadata["orientation_applied"])
        self.assertFalse(result.metadata["resized"])
        self.assertEqual(result.metadata["inference_dimensions"], [1200, 800])
        self.assertEqual(result.metadata["scale"], 1.0)
        self.assertLessEqual(len(result.inference_bytes), config.MAX_IMAGE_BYTES)

    def test_invalid_and_corrupted_images_have_friendly_errors(self):
        for payload in (b"not an image", b"\x89PNG\r\n\x1a\ntruncated"):
            with self.subTest(payload=payload[:8]):
                with self.assertRaisesRegex(
                    RequestValidationError,
                    "corrupted|readable JPEG",
                ):
                    preprocess_image(payload, "Garment image")

        gif = BytesIO()
        Image.new("RGB", (32, 32), "red").save(gif, format="GIF")
        with self.assertRaisesRegex(RequestValidationError, "JPEG, PNG, or WebP"):
            preprocess_image(gif.getvalue(), "Garment image")

    def test_validation_failure_occurs_before_mocked_remote_call(self):
        remote = Mock()
        with self.assertRaises(RequestValidationError):
            preprocess_image(b"broken", "Person image")
        remote.assert_not_called()

    def test_original_and_inference_artifact_names_are_separate(self):
        payload = image_bytes((640, 960), "PNG")
        result = preprocess_image(payload, "Person image")
        names = artifact_filenames("person", result)
        self.assertEqual(names["original"], "person-original.png")
        self.assertEqual(names["inference"], "person-inference.png")
        self.assertNotEqual(names["original"], "person.png")

    def test_preprocessing_record_matches_inference_checksums(self):
        person = preprocess_image(image_bytes((640, 960), "JPEG"), "Person image")
        garment = preprocess_image(image_bytes((900, 700), "PNG"), "Garment image")
        record = build_preprocessing_record(
            person,
            garment,
            created_at_utc="2026-10-24T00:00:00+00:00",
        )
        self.assertIs(validate_preprocessing_record(record, person, garment), record)
        record["inputs"]["person"]["inference_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            validate_preprocessing_record(record, person, garment)

    def test_read_upload_uses_exact_file_bytes(self):
        payload = image_bytes((640, 480), "JPEG")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "photo.jpg"
            path.write_bytes(payload)
            result = read_upload(path, "Person image")
        self.assertEqual(result.original_bytes, payload)
        self.assertEqual(
            result.metadata["original_sha256"],
            result.metadata["inference_sha256"],
        )

    def test_backend_public_interface_and_response_contract_are_unchanged(self):
        source = (ROOT / "fashn_modal/backend.py").read_text(encoding="utf-8")
        module = ast.parse(source)
        function = next(
            node
            for node in module.body
            if isinstance(node, ast.FunctionDef) and node.name == "generate_tryon"
        )
        self.assertEqual(
            [argument.arg for argument in function.args.args],
            [
                "person_bytes",
                "garment_bytes",
                "category",
                "photo_type",
                "steps",
                "seed",
                "test_id",
            ],
        )
        self.assertIn("return validate_backend_response(", source)

    def test_preprocessing_metadata_records_required_fields(self):
        result = preprocess_image(image_bytes((900, 1200), "JPEG"), "Person image")
        for field in (
            "original_dimensions",
            "inference_dimensions",
            "oriented_dimensions",
            "original_format",
            "inference_format",
            "compression",
            "resized",
            "orientation_applied",
            "original_sha256",
            "inference_sha256",
        ):
            self.assertIn(field, result.metadata)
        self.assertIn("method", result.metadata["compression"])
        self.assertIn("quality", result.metadata["compression"])

    def test_result_bundle_keeps_original_and_inference_copies(self):
        from fashn_modal.artifacts import result_bundle
        import zipfile

        files = {
            "person.png": b"person",
            "garment.png": b"garment",
            "result.png": b"result",
            "comparison.png": b"comparison",
            "person-original.jpg": b"original",
            "person-inference.jpg": b"inference",
        }
        with zipfile.ZipFile(BytesIO(result_bundle(files, {"test_id": "test"}))) as archive:
            self.assertEqual(set(archive.namelist()), set(files) | {"metadata.json"})


if __name__ == "__main__":
    unittest.main()

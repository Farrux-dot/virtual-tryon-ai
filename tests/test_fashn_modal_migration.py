"""Offline migration tests: no Modal calls, installs, network, or GPU work."""

import ast
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from fashn_modal import artifacts, config, core


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "fashn_modal"


class FashnModalMigrationTests(unittest.TestCase):
    def test_all_python_modules_parse(self):
        paths = sorted(PACKAGE.glob("*.py")) + [Path(__file__)]
        for path in paths:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    def test_source_revision_and_environment_are_pinned(self):
        self.assertRegex(config.SOURCE_REVISION, r"^[0-9a-f]{40}$")
        self.assertEqual(config.PYTHON_VERSION, "3.12")
        self.assertEqual(config.MODAL_CLIENT_VERSION, "1.6.2")
        self.assertEqual(config.TORCH_VERSION, "2.8.0")
        self.assertEqual(config.TORCHVISION_VERSION, "0.23.0")
        self.assertIn("onnxruntime-gpu==1.31.0", config.GPU_PACKAGES)
        self.assertEqual(config.ONNXRUNTIME_RUNTIME_VERSION, "1.26.0")
        self.assertIn("gradio==5.50.0", config.STUDIO_PACKAGES)
        requirements = (PACKAGE / "requirements-deploy.txt").read_text(encoding="utf-8")
        self.assertEqual(requirements.strip(), "modal==1.6.2")

    def test_valid_generation_config_is_normalized(self):
        result = core.validate_generation_config("tops", "flat-lay", 20.0, 42.0)
        self.assertEqual(result.steps, 20)
        self.assertEqual(result.seed, 42)
        self.assertTrue(result.segmentation_free)

    def test_invalid_generation_settings_are_rejected(self):
        cases = [
            ("shirts", "flat-lay", 20, 42),
            ("tops", "hanger", 20, 42),
            ("tops", "flat-lay", 21, 42),
            ("tops", "flat-lay", 20, -1),
            ("tops", "flat-lay", 20.5, 42),
        ]
        for values in cases:
            with self.subTest(values=values):
                with self.assertRaises(core.RequestValidationError):
                    core.validate_generation_config(*values)

    def test_image_payload_limits(self):
        self.assertEqual(core.validate_image_payload(b"image", "Person image"), b"image")
        with self.assertRaisesRegex(core.RequestValidationError, "empty"):
            core.validate_image_payload(b"", "Person image")
        with self.assertRaisesRegex(core.RequestValidationError, "10 MB"):
            core.validate_image_payload(b"x" * (config.MAX_IMAGE_BYTES + 1), "Garment image")

    def test_test_id_validation_blocks_path_traversal(self):
        valid = core.new_test_id()
        self.assertEqual(core.validate_test_id(valid), valid)
        for value in ("../escape", "short", "UPPER CASE", "test/id"):
            with self.subTest(value=value):
                with self.assertRaises(core.RequestValidationError):
                    core.validate_test_id(value)

    def test_error_messages_redact_secrets_and_remain_friendly(self):
        summary = core.safe_error_summary(RuntimeError("token=ak-exampleSecret123"))
        self.assertNotIn("exampleSecret123", summary)
        oom = core.friendly_error_message(RuntimeError("CUDA out of memory"), "test-20261024t000000z-1234567890")
        self.assertIn("ran out of memory", oom)
        self.assertIn("Reference", oom)
        missing = core.friendly_error_message(
            core.ModelAssetError("Required model asset not found: model.safetensors"),
            "test-20261024t000000z-1234567890",
        )
        self.assertIn("missing from persistent storage", missing)

    def test_result_bundle_contains_complete_evidence(self):
        files = {
            "person.png": b"person",
            "garment.png": b"garment",
            "result.png": b"result",
            "comparison.png": b"comparison",
        }
        payload = artifacts.result_bundle(files, {"test_id": "test-20261024t000000z-1234567890"})
        with zipfile.ZipFile(BytesIO(payload)) as archive:
            self.assertEqual(set(archive.namelist()), set(artifacts.BUNDLE_FILES))
            metadata = json.loads(archive.read("metadata.json"))
            self.assertEqual(metadata["test_id"], "test-20261024t000000z-1234567890")

    def test_history_skips_corrupt_records_and_sorts_recent_first(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            older = root / "test-20261023t000000z-1234567890"
            newer = root / "test-20261024t000000z-1234567890"
            broken = root / "test-20261024t010000z-1234567890"
            for path in (older, newer, broken):
                path.mkdir()
            (older / "metadata.json").write_text(
                json.dumps({"test_id": older.name, "created_at_utc": "2026-10-23T00:00:00+00:00"}),
                encoding="utf-8",
            )
            (newer / "metadata.json").write_text(
                json.dumps({"test_id": newer.name, "created_at_utc": "2026-10-24T00:00:00+00:00"}),
                encoding="utf-8",
            )
            (broken / "metadata.json").write_text("not json", encoding="utf-8")
            records = artifacts.load_history(root)
            self.assertEqual([item["test_id"] for item in records], [newer.name, older.name])

    def test_backend_preserves_official_workflow_without_deployment(self):
        source = (PACKAGE / "backend.py").read_text(encoding="utf-8")
        self.assertIn("from fashn_vton import TryOnPipeline", source)
        self.assertIn("segmentation_free=config.segmentation_free", source)
        self.assertIn("volume.commit()", source)
        self.assertIn("add_local_python_source", source)
        self.assertIn("--force-reinstall --no-deps", source)
        self.assertIn("onnxruntime-gpu=={ONNXRUNTIME_RUNTIME_VERSION}", source)
        self.assertIn('final_status = "blocked"', source)
        self.assertNotIn(".deploy(", source)
        self.assertNotIn(".remote(", source)

    def test_studio_v3_has_validation_downloads_history_and_safe_errors(self):
        source = (PACKAGE / "studio_v3.py").read_text(encoding="utf-8")
        for required in (
            "Validate Inputs",
            "Download Comparison",
            "Download Complete Test Bundle",
            "Test History",
            "friendly_error_message",
            "queue=False",
        ):
            self.assertIn(required, source)
        self.assertNotIn(".deploy(", source)

    def test_private_notebook_is_ignored_and_code_has_no_private_names(self):
        ignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
        self.assertIn("notebooks/fashn_modal_development_backup.ipynb.ipynb", ignore)
        combined = "\n".join(
            path.read_text(encoding="utf-8") for path in PACKAGE.glob("*.py")
        )
        self.assertNotIn("person_custom_test", combined)
        self.assertNotIn("cream_sweater", combined)
        self.assertNotRegex(combined, r"ak-[A-Za-z0-9]{8,}")


if __name__ == "__main__":
    unittest.main()


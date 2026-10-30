"""Offline migration tests: no Modal calls, installs, network, or GPU work."""

import ast
from io import BytesIO
import importlib
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import zipfile

from pip._vendor.packaging.requirements import Requirement
from pip._vendor.packaging.version import Version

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
        for requirement in (
            "safetensors==0.4.5",
            "huggingface_hub==0.34.4",
            "pillow==11.0.0",
            "numpy==2.1.2",
            "matplotlib==3.9.2",
            "tqdm==4.66.6",
        ):
            self.assertIn(requirement, config.GPU_PACKAGES)
        self.assertIn("pillow==11.0.0", config.STUDIO_PACKAGES)
        self.assertEqual(config.RECOVERY_PACKAGES, ("pillow==11.0.0",))
        requirements = (PACKAGE / "requirements-deploy.txt").read_text(encoding="utf-8")
        self.assertEqual(requirements.strip(), "modal==1.6.2")

    def test_modal_dependency_pins_match_successful_l4_notebook(self):
        self.assertIn("opencv-python==5.0.0.93", config.GPU_PACKAGES)
        self.assertIn("numpy==2.1.2", config.GPU_PACKAGES)
        self.assertIn("transformers==4.56.0", config.GPU_PACKAGES)
        self.assertIn("huggingface_hub==0.34.4", config.GPU_PACKAGES)

    def test_corrected_pins_satisfy_confirmed_upstream_constraints(self):
        pins = {
            requirement.name.lower().replace("-", "_"): Version(
                next(iter(requirement.specifier)).version
            )
            for value in config.GPU_PACKAGES
            if (requirement := Requirement(value)).specifier
        }
        pins["torch"] = Version(config.TORCH_VERSION)

        constraints = (
            # opencv-python 5.0.0.93 metadata for Python >= 3.9.
            "numpy>=2",
            # transformers 4.56.0 core metadata.
            "huggingface-hub>=0.34.0,<1.0",
            "numpy>=1.17",
            "safetensors>=0.4.3",
            "tqdm>=4.27",
            # fashn-human-parser 0.1.1 core metadata.
            "numpy>=1.20",
            "opencv-python>=4.8",
            "pillow>=9.0",
            "torch>=2.2",
            "transformers>=4.30",
        )
        for value in constraints:
            requirement = Requirement(value)
            name = requirement.name.lower().replace("-", "_")
            with self.subTest(requirement=value):
                self.assertIn(pins[name], requirement.specifier)

    def test_other_reused_dependency_pins_match_prepared_fashn_lock(self):
        def versions(requirements):
            parsed = {}
            for requirement in requirements:
                if "==" not in requirement or requirement.lstrip().startswith("#"):
                    continue
                name, version = requirement.strip().split("==", 1)
                parsed[name.lower().replace("-", "_")] = version
            return parsed

        modal_pins = versions(config.GPU_PACKAGES)
        runpod_pins = versions(
            (ROOT / "runpod/fashn_vton/requirements.runtime.txt")
            .read_text(encoding="utf-8")
            .splitlines()
        )
        for name in (
            "safetensors",
            "pillow",
            "matplotlib",
            "tqdm",
        ):
            self.assertEqual(modal_pins[name], runpod_pins[name])

    def test_canary_names_and_storage_are_isolated_from_v2(self):
        self.assertEqual(config.BACKEND_APP_NAME, "fashn-vton-backend-v3-canary")
        self.assertEqual(config.RECOVERY_APP_NAME, "fashn-result-recovery-v3-canary")
        self.assertEqual(config.STUDIO_APP_NAME, "fashn-testing-studio-v3-canary")
        self.assertNotEqual(config.BACKEND_APP_NAME, "fashn-vton-backend")
        self.assertNotEqual(config.RECOVERY_APP_NAME, "fashn-vton-backend")
        self.assertNotEqual(config.STUDIO_APP_NAME, "fashn-testing-studio")
        self.assertEqual(config.VOLUME_NAME, "fashn-vton-storage")
        self.assertEqual(config.STUDIO_SECRET_NAME, "fashn-testing-auth")
        self.assertEqual(str(config.TESTS_DIR), "/mnt/fashn/studio_tests_v3_canary")
        self.assertNotEqual(str(config.TESTS_DIR), "/mnt/fashn/studio_tests")
        self.assertEqual(str(config.LEGACY_TESTS_DIR), "/mnt/fashn/studio_tests")

    def test_backend_dictionary_contract_rejects_v2_tuple(self):
        test_id = "test-20261024t000000z-1234567890"
        response = core.validate_backend_response(
            {
                "test_id": test_id,
                "result_png": b"result",
                "comparison_png": b"comparison",
                "bundle_zip": b"bundle",
                "metadata": {"test_id": test_id},
            }
        )
        self.assertEqual(set(response), config.BACKEND_RESPONSE_KEYS)
        with self.assertRaises(core.BackendContractError):
            core.validate_backend_response((b"legacy-result", {"test_id": test_id}))
        with self.assertRaises(core.BackendContractError):
            core.validate_backend_response({"test_id": test_id})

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
        oom = core.friendly_error_message(
            RuntimeError("CUDA out of memory"),
            "test-20261024t000000z-1234567890",
        )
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
        self.assertIn("return validate_backend_response(", source)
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
            "response = validate_backend_response(",
        ):
            self.assertIn(required, source)
        self.assertNotIn(".deploy(", source)

    def test_canary_deployment_modules_export_modal_cli_app_aliases(self):
        recovery_source = (PACKAGE / "recovery_backend.py").read_text(encoding="utf-8")
        studio_source = (PACKAGE / "studio_v3.py").read_text(encoding="utf-8")

        self.assertIn("app = recovery_app", recovery_source)
        self.assertIn("app = studio_app", studio_source)

    def test_modal_definitions_import_with_canary_names_without_remote_calls(self):
        class FakeImage:
            def __init__(self, operation, *values, **options):
                self.operations = [(operation, values, options)]

            def _record(self, operation, *values, **options):
                self.operations.append((operation, values, options))
                return self

            def apt_install(self, *values, **options):
                return self._record("apt_install", *values, **options)

            def pip_install(self, *values, **options):
                return self._record("pip_install", *values, **options)

            def run_commands(self, *values, **options):
                return self._record("run_commands", *values, **options)

            def add_local_python_source(self, *values, **options):
                return self._record("add_local_python_source", *values, **options)

        class ImageFactory:
            @staticmethod
            def debian_slim(*values, **options):
                return FakeImage("debian_slim", *values, **options)

        class FakeApp:
            def __init__(self, name):
                self.name = name
                self.functions = []

            def function(self, **options):
                def decorate(function):
                    function._modal_options = options
                    self.functions.append(function.__name__)
                    return function

                return decorate

        class FakeNamedResource:
            def __init__(self, name):
                self.name = name

        class VolumeFactory:
            @staticmethod
            def from_name(name):
                return FakeNamedResource(name)

        class SecretFactory:
            @staticmethod
            def from_name(name):
                return FakeNamedResource(name)

        fake_modal = types.ModuleType("modal")
        fake_modal.Image = ImageFactory
        fake_modal.App = FakeApp
        fake_modal.Volume = VolumeFactory
        fake_modal.Secret = SecretFactory
        fake_modal.asgi_app = lambda: (lambda function: function)

        module_names = (
            "fashn_modal.backend",
            "fashn_modal.recovery_backend",
            "fashn_modal.studio_v3",
        )
        for name in module_names:
            sys.modules.pop(name, None)
        try:
            with patch.dict(sys.modules, {"modal": fake_modal}):
                backend = importlib.import_module("fashn_modal.backend")
                recovery_backend = importlib.import_module("fashn_modal.recovery_backend")
                studio = importlib.import_module("fashn_modal.studio_v3")
            self.assertEqual(backend.gpu_app.name, config.BACKEND_APP_NAME)
            self.assertEqual(backend.volume.name, "fashn-vton-storage")
            self.assertEqual(
                backend.gpu_app.functions,
                ["generate_tryon", "list_test_history", "get_test_bundle"],
            )
            self.assertEqual(studio.studio_app.name, config.STUDIO_APP_NAME)
            self.assertEqual(recovery_backend.recovery_app.name, config.RECOVERY_APP_NAME)
            self.assertIs(recovery_backend.app, recovery_backend.recovery_app)
            self.assertIs(studio.app, studio.studio_app)
            self.assertNotEqual(recovery_backend.app.name, "fashn-vton-backend")
            self.assertNotEqual(studio.app.name, "fashn-testing-studio")
            self.assertEqual(recovery_backend.recovery_volume.name, "fashn-vton-storage")
            self.assertEqual(
                recovery_backend.recovery_app.functions,
                ["recover_result"],
            )
            self.assertEqual(studio.studio_auth.name, "fashn-testing-auth")
            self.assertEqual(studio.studio_volume.name, "fashn-vton-storage")
            self.assertEqual(studio.studio_app.functions, ["web_studio"])
        finally:
            for name in module_names:
                sys.modules.pop(name, None)

    def test_private_notebook_is_ignored_and_code_has_no_private_names(self):
        ignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
        self.assertIn("notebooks/fashn_modal_development_backup.ipynb.ipynb", ignore)
        for pattern in (".env", ".env.*", "*.pem", "*.key", ".venv-*/", "*backup*.ipynb"):
            self.assertIn(pattern, ignore)
        combined = "\n".join(
            path.read_text(encoding="utf-8") for path in PACKAGE.glob("*.py")
        )
        self.assertNotIn("person_custom_test", combined)
        self.assertNotIn("cream_sweater", combined)
        self.assertNotRegex(combined, r"ak-[A-Za-z0-9]{8,}")

    def test_studio_preprocesses_before_remote_gpu_call(self):
        source = (PACKAGE / "studio_v3.py").read_text(encoding="utf-8")
        generate_start = source.index("    def generate(")
        generate_end = source.index("    def refresh_history", generate_start)
        generate_source = source[generate_start:generate_end]
        self.assertLess(
            generate_source.index("prepare_inputs("),
            generate_source.index("backend.remote("),
        )
        self.assertLess(
            generate_source.index("stage_inputs("),
            generate_source.index("backend.remote("),
        )
        self.assertIn('type="filepath"', source)
        self.assertIn("image_mode=None", source)
        self.assertNotIn("format=None", source)


if __name__ == "__main__":
    unittest.main()


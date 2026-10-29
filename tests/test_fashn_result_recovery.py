"""CPU-only tests for durable FASHN Studio v2 result recovery."""

from __future__ import annotations

import ast
import base64
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from fashn_modal import config, core, download_staging, recovery


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "fashn_modal"
TEST_ID = "0123456789abcdef0123456789abcdef"
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUB"
    "AScY42YAAAAASUVORK5CYII="
)


class FashnResultRecoveryTests(unittest.TestCase):
    def make_record(self, root: Path, metadata=None, result: bytes = PNG) -> Path:
        record = root / TEST_ID
        record.mkdir()
        if result is not None:
            (record / "result.png").write_bytes(result)
        if metadata is not None:
            if isinstance(metadata, str):
                (record / "metadata.json").write_text(metadata, encoding="utf-8")
            else:
                (record / "metadata.json").write_text(
                    json.dumps(metadata),
                    encoding="utf-8",
                )
        return record

    def test_successful_recovery_returns_image_and_allowed_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_record(
                root,
                {
                    "test_id": TEST_ID,
                    "category": "tops",
                    "steps": 20,
                    "duration_seconds": 42.5,
                    "private_note": "must not leave the service",
                },
            )
            response = recovery.load_legacy_result(root, TEST_ID)

        self.assertEqual(response["result_png"], PNG)
        self.assertEqual(
            response["metadata"],
            {
                "test_id": TEST_ID,
                "category": "tops",
                "steps": 20,
                "duration_seconds": 42.5,
            },
        )
        self.assertEqual(response["metadata_warning"], "")
        self.assertNotIn("private_note", response["metadata"])

    def test_invalid_ids_are_rejected_before_file_access(self):
        values = (
            "../" + TEST_ID,
            TEST_ID.upper(),
            "g" * 32,
            TEST_ID[:-1],
            TEST_ID + "0",
            "",
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            secret = root.parent / "outside-recovery-secret.txt"
            secret.write_text("not recoverable", encoding="utf-8")
            try:
                for value in values:
                    with self.subTest(value=value):
                        with self.assertRaises(core.RequestValidationError):
                            recovery.load_legacy_result(root, value)
            finally:
                secret.unlink(missing_ok=True)

    def test_missing_record_and_missing_result_are_friendly(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(recovery.RecoveryRecordError, "No saved test"):
                recovery.load_legacy_result(root, TEST_ID)
            self.make_record(root, {"test_id": TEST_ID}, result=None)
            with self.assertRaisesRegex(recovery.RecoveryRecordError, "result.png"):
                recovery.load_legacy_result(root, TEST_ID)

    def test_malformed_metadata_does_not_hide_valid_result(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_record(root, "{not-json")
            response = recovery.load_legacy_result(root, TEST_ID)

        self.assertEqual(response["result_png"], PNG)
        self.assertEqual(response["metadata"], {"test_id": TEST_ID})
        self.assertIn("malformed", response["metadata_warning"])
        self.assertIn("RECOVERED", recovery.recovery_status(response))

    def test_missing_metadata_and_incomplete_metadata_are_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_record(root)
            missing = recovery.load_legacy_result(root, TEST_ID)
            self.assertIn("missing", missing["metadata_warning"])

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_record(root, {"test_id": TEST_ID, "category": "tops"})
            incomplete = recovery.load_legacy_result(root, TEST_ID)
            self.assertIn("steps", incomplete["metadata_warning"])
            self.assertIn("duration_seconds", incomplete["metadata_warning"])

    def test_untrusted_metadata_values_are_not_displayed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_record(
                root,
                {
                    "test_id": TEST_ID,
                    "category": "../../private",
                    "steps": True,
                    "duration_seconds": float("inf"),
                },
            )
            response = recovery.load_legacy_result(root, TEST_ID)

        self.assertEqual(response["metadata"], {"test_id": TEST_ID})
        self.assertIn("category", response["metadata_warning"])
        self.assertIn("steps", response["metadata_warning"])
        self.assertIn("duration_seconds", response["metadata_warning"])

    def test_repeated_recovery_is_read_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            record = self.make_record(
                root,
                {
                    "test_id": TEST_ID,
                    "category": "tops",
                    "steps": 20,
                    "duration_seconds": 42.5,
                },
            )
            before = {
                path.name: (path.stat().st_mtime_ns, hashlib.sha256(path.read_bytes()).hexdigest())
                for path in record.iterdir()
            }
            first = recovery.load_legacy_result(root, TEST_ID)
            second = recovery.load_legacy_result(root, TEST_ID)
            after = {
                path.name: (path.stat().st_mtime_ns, hashlib.sha256(path.read_bytes()).hexdigest())
                for path in record.iterdir()
            }

        self.assertEqual(first, second)
        self.assertEqual(before, after)

    def test_result_symlink_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_record(root, {"test_id": TEST_ID})
            real_is_symlink = Path.is_symlink

            def pretend_result_is_symlink(path):
                return path.name == "result.png" or real_is_symlink(path)

            with patch.object(
                Path,
                "is_symlink",
                autospec=True,
                side_effect=pretend_result_is_symlink,
            ):
                with self.assertRaisesRegex(recovery.RecoveryRecordError, "not safe"):
                    recovery.load_legacy_result(root, TEST_ID)

    def test_response_contract_rejects_unexpected_fields(self):
        valid = {
            "test_id": TEST_ID,
            "result_png": PNG,
            "metadata": {"test_id": TEST_ID},
            "metadata_warning": "",
        }
        self.assertEqual(
            set(recovery.validate_recovery_response(valid)),
            config.RECOVERY_RESPONSE_KEYS,
        )
        with self.assertRaises(core.BackendContractError):
            recovery.validate_recovery_response({**valid, "path": "/mnt/fashn/secret"})

    def test_recovered_png_bytes_are_staged_unchanged_with_sha256(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "recovery"
            staged = download_staging.stage_recovery_download(
                root,
                TEST_ID,
                PNG,
                max_bytes=config.MAX_RECOVERY_RESULT_BYTES,
            )
            validated = download_staging.validate_staged_recovery_download(
                root,
                staged.path,
                hashlib.sha256(PNG).hexdigest(),
            )

            self.assertEqual(staged.path.read_bytes(), PNG)
            self.assertEqual(staged.sha256, hashlib.sha256(PNG).hexdigest())
            self.assertEqual(validated, staged)
            self.assertEqual(staged.path.parent.parent, root.resolve())
            self.assertEqual(
                staged.path.name,
                f"{TEST_ID}-recovered-result.png",
            )

    def test_recovery_download_staging_rejects_invalid_ids_and_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "recovery"
            for value in ("../" + TEST_ID, TEST_ID.upper(), "g" * 32, TEST_ID[:-1]):
                with self.subTest(value=value):
                    with self.assertRaises(download_staging.DownloadStagingError):
                        download_staging.stage_recovery_download(
                            root,
                            value,
                            PNG,
                            max_bytes=config.MAX_RECOVERY_RESULT_BYTES,
                        )
            self.assertFalse(root.exists())

            with self.assertRaisesRegex(
                download_staging.DownloadStagingError,
                "not a PNG",
            ):
                download_staging.stage_recovery_download(
                    root,
                    TEST_ID,
                    b"not-an-image",
                    max_bytes=config.MAX_RECOVERY_RESULT_BYTES,
                )

            staged = download_staging.stage_recovery_download(
                root,
                TEST_ID,
                PNG,
                max_bytes=config.MAX_RECOVERY_RESULT_BYTES,
            )
            outside = Path(directory) / staged.path.name
            outside.write_bytes(PNG)
            with self.assertRaisesRegex(
                download_staging.DownloadStagingError,
                "not allowed",
            ):
                download_staging.validate_staged_recovery_download(
                    root,
                    outside,
                    hashlib.sha256(PNG).hexdigest(),
                )

    def test_expired_download_cleanup_is_scoped_and_friendly(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "recovery"
            staged = download_staging.stage_recovery_download(
                root,
                TEST_ID,
                PNG,
                max_bytes=config.MAX_RECOVERY_RESULT_BYTES,
            )
            unrelated = root / "do-not-delete.txt"
            unrelated.write_text("keep", encoding="utf-8")
            expired_at = 1_000.0
            staged.path.touch()
            os.utime(staged.path, (expired_at, expired_at))
            removed = download_staging.cleanup_expired_recovery_downloads(
                root,
                max_age_seconds=60,
                now=expired_at + 61,
            )

            self.assertEqual(removed, 1)
            self.assertFalse(staged.path.exists())
            self.assertTrue(unrelated.exists())
            with self.assertRaisesRegex(
                download_staging.DownloadStagingError,
                "expired",
            ):
                download_staging.validate_staged_recovery_download(
                    root,
                    staged.path,
                    staged.sha256,
                )

    def test_container_restart_requires_restage_but_preserves_png_integrity(self):
        with tempfile.TemporaryDirectory() as first_directory:
            first = download_staging.stage_recovery_download(
                Path(first_directory) / "recovery",
                TEST_ID,
                PNG,
                max_bytes=config.MAX_RECOVERY_RESULT_BYTES,
            )
            first_digest = first.sha256

        self.assertFalse(first.path.exists())
        with tempfile.TemporaryDirectory() as second_directory:
            second = download_staging.stage_recovery_download(
                Path(second_directory) / "recovery",
                TEST_ID,
                PNG,
                max_bytes=config.MAX_RECOVERY_RESULT_BYTES,
            )
            self.assertEqual(second.sha256, first_digest)
            self.assertEqual(second.path.read_bytes(), PNG)

    def test_remote_errors_receive_friendly_messages(self):
        self.assertEqual(
            recovery.friendly_recovery_error(
                RuntimeError(f"RemoteError: No saved test record exists for {TEST_ID}.")
            ),
            "No saved result was found for that test ID.",
        )
        self.assertEqual(
            recovery.friendly_recovery_error(
                RuntimeError("RemoteError: saved test does not contain result.png")
            ),
            "That test record exists, but its generated result is incomplete.",
        )

    def test_cpu_only_modal_recovery_definition(self):
        class FakeImage:
            def pip_install(self, *values, **options):
                return self

            def add_local_python_source(self, *values, **options):
                return self

        class ImageFactory:
            @staticmethod
            def debian_slim(*values, **options):
                return FakeImage()

        class FakeApp:
            def __init__(self, name):
                self.name = name
                self.functions = []

            def function(self, **options):
                def decorate(function):
                    function._modal_options = options
                    self.functions.append(function)
                    return function

                return decorate

        class FakeVolume:
            def __init__(self, name):
                self.name = name

            def reload(self):
                raise AssertionError("Import must not make a Volume call")

        class VolumeFactory:
            @staticmethod
            def from_name(name):
                return FakeVolume(name)

        fake_modal = types.ModuleType("modal")
        fake_modal.Image = ImageFactory
        fake_modal.App = FakeApp
        fake_modal.Volume = VolumeFactory

        name = "fashn_modal.recovery_backend"
        sys.modules.pop(name, None)
        try:
            with patch.dict(sys.modules, {"modal": fake_modal}):
                module = importlib.import_module(name)
            self.assertEqual(module.recovery_app.name, config.RECOVERY_APP_NAME)
            self.assertEqual(module.recovery_volume.name, config.VOLUME_NAME)
            self.assertEqual([fn.__name__ for fn in module.recovery_app.functions], ["recover_result"])
            self.assertNotIn("gpu", module.recover_result._modal_options)
            self.assertEqual(module.recover_result._modal_options["cpu"], 0.25)
        finally:
            sys.modules.pop(name, None)

    def test_studio_recovery_path_cannot_call_generation(self):
        source = (PACKAGE / "studio_v3.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        nested = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "recover_saved_result"
        ]
        self.assertEqual(len(nested), 1)
        segment = ast.get_source_segment(source, nested[0])
        self.assertIn("recovery_backend.remote", segment)
        remote_receivers = [
            call.func.value.id
            for call in ast.walk(nested[0])
            if isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr == "remote"
            and isinstance(call.func.value, ast.Name)
        ]
        self.assertEqual(remote_receivers, ["recovery_backend"])
        self.assertNotIn("generate_tryon", segment)
        self.assertIn("Recover Result", source)
        self.assertIn("Generated Result", source)
        self.assertIn("Download Recovered Result", source)
        self.assertIn("Recovered Test Metadata", source)
        self.assertIn("auth=(username, password)", source)
        self.assertIn("allowed_paths=[str(download_root.resolve())]", source)
        self.assertIn('os.environ["GRADIO_TEMP_DIR"]', source)
        self.assertIn("scaledown_window=STUDIO_DOWNLOAD_WINDOW_SECONDS", source)
        self.assertIn("stage_recovery_download(", segment)
        self.assertIn("staged_download.sha256", segment)
        self.assertLess(
            source.index('os.environ["GRADIO_TEMP_DIR"]'),
            source.index("import gradio as gr"),
        )
        self.assertNotIn("auth=None", source)
        self.assertNotIn("auth=False", source)
        self.assertNotIn("@api.get", source)
        self.assertNotIn("@api.post", source)


if __name__ == "__main__":
    unittest.main()

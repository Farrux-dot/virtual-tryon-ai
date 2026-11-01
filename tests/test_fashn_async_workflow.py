from __future__ import annotations

from dataclasses import replace
from io import BytesIO
import importlib
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from PIL import Image

from fashn_modal.async_jobs import (
    AsyncJobService,
    CallPoll,
    JobStore,
    stable_request_key,
)
from fashn_modal.core import RequestValidationError, validate_generation_config
from fashn_modal.download_staging import (
    stage_recovery_download,
    validate_staged_recovery_download,
)
from fashn_modal.preprocessing import preprocess_image
from fashn_modal.recovery import load_legacy_result
from fashn_modal.studio_v2_session import credentials_match


def png_bytes(color: tuple[int, int, int], size=(32, 48)) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


class FakeGateway:
    def __init__(self):
        self.spawn_calls: list[tuple] = []
        self.cancel_calls: list[str] = []
        self.poll_value = CallPoll("pending")

    def spawn(self, *args):
        self.spawn_calls.append(args)
        return f"fc-test-{len(self.spawn_calls)}"

    def poll(self, call_id: str) -> CallPoll:
        return self.poll_value

    def cancel(self, call_id: str) -> None:
        self.cancel_calls.append(call_id)


class AsyncWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.job_root = self.root / "studio_jobs_v2_async"
        self.result_root = self.root / "studio_tests"
        self.result_root.mkdir()
        self.store = JobStore(self.job_root)
        self.gateway = FakeGateway()
        self.service = AsyncJobService(self.store, self.gateway, self.result_root)
        self.person_payload = png_bytes((50, 80, 120), (40, 60))
        self.garment_payload = png_bytes((240, 110, 20), (30, 50))
        self.person = preprocess_image(self.person_payload, "Person image")
        self.garment = preprocess_image(self.garment_payload, "Garment image")
        self.config = validate_generation_config("tops", "flat-lay", 20, 42)

    def tearDown(self):
        self.temporary.cleanup()

    def submit(self):
        return self.service.submit(self.person, self.garment, self.config)

    def test_successful_submission_returns_immediately_with_one_call(self):
        commits = []
        submission = self.service.submit(
            self.person,
            self.garment,
            self.config,
            before_spawn=lambda: commits.append("persistent-before-spawn"),
        )
        self.assertTrue(submission.created)
        self.assertEqual("Pending", submission.record["state"])
        self.assertEqual("fc-test-1", submission.record["modal_call_id"])
        self.assertEqual(1, len(self.gateway.spawn_calls))
        self.assertEqual(submission.record["job_id"], self.gateway.spawn_calls[0][-1])
        self.assertEqual(["persistent-before-spawn"], commits)

    def test_missing_or_empty_image_fails_before_spawn(self):
        with self.assertRaises(RequestValidationError):
            preprocess_image(b"", "Person image")
        self.assertEqual([], self.gateway.spawn_calls)

    def test_persistence_failure_prevents_gpu_submission(self):
        def fail_commit():
            raise OSError("simulated persistent storage failure")

        submission = self.service.submit(
            self.person,
            self.garment,
            self.config,
            before_spawn=fail_commit,
        )
        self.assertEqual("Failed", submission.record["state"])
        self.assertEqual([], self.gateway.spawn_calls)

    def test_duplicate_submission_reuses_job_and_never_spawns_twice(self):
        first = self.submit()
        second = self.submit()
        self.assertTrue(first.created)
        self.assertFalse(second.created)
        self.assertEqual(first.record["job_id"], second.record["job_id"])
        self.assertEqual(1, len(self.gateway.spawn_calls))

    def test_request_key_changes_when_inference_setting_changes(self):
        other = replace(self.config, seed=43)
        self.assertNotEqual(
            stable_request_key(self.person, self.garment, self.config),
            stable_request_key(self.person, self.garment, other),
        )

    def test_pending_scheduling_never_guesses_running(self):
        job_id = self.submit().record["job_id"]
        record = self.service.refresh(job_id)
        self.assertEqual("Pending", record["state"])
        self.assertIsNone(record["timing"]["scheduling_seconds"])
        self.assertIn("unfinished", record["state_reason"])

    def test_long_scheduling_and_browser_retries_do_not_submit_again(self):
        first = self.submit()
        for _ in range(20):
            self.assertEqual("Pending", self.service.refresh(first.record["job_id"])["state"])
            duplicate = self.submit()
            self.assertFalse(duplicate.created)
        self.assertEqual(1, len(self.gateway.spawn_calls))

    def test_job_survives_studio_container_restart(self):
        job_id = self.submit().record["job_id"]
        restarted_store = JobStore(self.job_root)
        restarted_gateway = FakeGateway()
        restarted = AsyncJobService(restarted_store, restarted_gateway, self.result_root)
        record = restarted.refresh(job_id)
        self.assertEqual("Pending", record["state"])
        self.assertEqual("fc-test-1", record["modal_call_id"])
        self.assertEqual([], restarted_gateway.spawn_calls)

    def test_durable_running_and_completed_states_supply_real_timings(self):
        job_id = self.submit().record["job_id"]
        self.store.update(job_id, submitted_at_utc="2026-10-29T10:00:00+00:00")
        record_dir = self.result_root / job_id
        record_dir.mkdir()
        metadata = {
            "test_id": job_id,
            "status": "running",
            "started_at_utc": "2026-10-29T10:10:00+00:00",
            "category": "tops",
            "steps": 20,
        }
        (record_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        running = self.service.refresh(job_id)
        self.assertEqual("Running", running["state"])
        self.assertIsNotNone(running["timing"]["scheduling_seconds"])

        metadata.update(
            {
                "status": "completed",
                "completed_at_utc": "2026-10-29T10:11:30+00:00",
                "duration_seconds": 90,
            }
        )
        (record_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        (record_dir / "result.png").write_bytes(png_bytes((1, 2, 3)))
        completed = self.service.refresh(job_id)
        self.assertEqual("Completed", completed["state"])
        self.assertEqual(90.0, completed["timing"]["execution_seconds"])

    def test_failed_inference_is_terminal(self):
        job_id = self.submit().record["job_id"]
        self.gateway.poll_value = CallPoll("failed", detail="RuntimeError: backend failed")
        record = self.service.refresh(job_id)
        self.assertEqual("Failed", record["state"])
        self.assertIn("backend failed", record["state_reason"])

    def test_cancel_is_call_specific_and_requires_confirmation(self):
        job_id = self.submit().record["job_id"]
        requested = self.service.cancel(job_id)
        self.assertEqual("Pending", requested["state"])
        self.assertEqual(["fc-test-1"], self.gateway.cancel_calls)
        self.assertIsNotNone(requested["cancel_requested_at_utc"])
        self.gateway.poll_value = CallPoll("cancelled")
        confirmed = self.service.refresh(job_id)
        self.assertEqual("Cancelled", confirmed["state"])

    def test_running_checkpoint_does_not_hide_modal_cancellation(self):
        job_id = self.submit().record["job_id"]
        record_dir = self.result_root / job_id
        record_dir.mkdir()
        (record_dir / "metadata.json").write_text(
            json.dumps(
                {
                    "test_id": job_id,
                    "status": "running",
                    "started_at_utc": "2026-10-29T10:00:00+00:00",
                }
            ),
            encoding="utf-8",
        )
        self.gateway.poll_value = CallPoll("cancelled")
        self.assertEqual("Cancelled", self.service.refresh(job_id)["state"])

    def test_not_found_is_stale_not_cancelled_failed_or_resubmitted(self):
        job_id = self.submit().record["job_id"]
        self.gateway.poll_value = CallPoll("not_found")
        record = self.service.refresh(job_id)
        self.assertEqual("Pending", record["state"])
        self.assertTrue(record["modal_call_stale"])
        self.assertEqual(1, len(self.gateway.spawn_calls))

    def test_result_recovery_and_download_preserve_png_sha256(self):
        import hashlib

        job_id = self.submit().record["job_id"]
        record_dir = self.result_root / job_id
        record_dir.mkdir()
        payload = png_bytes((120, 80, 40), (21, 34))
        (record_dir / "result.png").write_bytes(payload)
        (record_dir / "metadata.json").write_text(
            json.dumps(
                {
                    "test_id": job_id,
                    "status": "completed",
                    "category": "tops",
                    "steps": 20,
                    "duration_seconds": 10.5,
                }
            ),
            encoding="utf-8",
        )
        self.assertEqual("Completed", self.service.refresh(job_id)["state"])
        recovered = load_legacy_result(self.result_root, job_id)
        staged = stage_recovery_download(
            self.root / "downloads",
            job_id,
            recovered["result_png"],
            max_bytes=5_000_000,
        )
        expected = hashlib.sha256(payload).hexdigest()
        self.assertEqual(expected, staged.sha256)
        self.assertEqual(payload, staged.path.read_bytes())
        self.assertEqual(
            expected,
            validate_staged_recovery_download(
                self.root / "downloads", staged.path, expected
            ).sha256,
        )

    def test_original_uploaded_bytes_are_preserved_separately(self):
        job_id = self.submit().record["job_id"]
        job_dir = self.job_root / "jobs" / job_id
        self.assertEqual(
            self.person_payload,
            next(job_dir.glob("person-original.*")).read_bytes(),
        )
        self.assertEqual(
            self.garment_payload,
            next(job_dir.glob("garment-original.*")).read_bytes(),
        )
        self.assertTrue(next(job_dir.glob("person-inference.*")).is_file())
        self.assertTrue(next(job_dir.glob("garment-inference.*")).is_file())

    def test_authentication_rejects_wrong_credentials(self):
        self.assertTrue(credentials_match("user", "right", "user", "right"))
        self.assertFalse(credentials_match("user", "wrong", "user", "right"))
        self.assertFalse(credentials_match("wrong", "right", "user", "right"))

    def test_local_suite_uses_only_mock_gateway(self):
        self.submit()
        self.assertIsInstance(self.gateway, FakeGateway)
        self.assertEqual(1, len(self.gateway.spawn_calls))


class DeploymentSourceTests(unittest.TestCase):
    def test_studio_is_cpu_only_async_and_targets_existing_names(self):
        source = Path("fashn_modal/studio_v2_async_patch.py").read_text(encoding="utf-8")
        self.assertIn('STUDIO_APP_NAME = "fashn-testing-studio"', source)
        self.assertIn('BACKEND_APP_NAME = "fashn-vton-backend"', source)
        self.assertIn("backend.spawn(*args)", source)
        self.assertNotIn("backend.remote(", source)
        self.assertNotIn("gpu=", source)
        self.assertIn('AUTH_SECRET_NAME = "fashn-testing-auth"', source)

    def test_backend_preserves_l4_six_inputs_and_tuple_contract(self):
        source = Path("fashn_modal/backend_v2_async_patch.py").read_text(encoding="utf-8")
        self.assertIn('APP_NAME = "fashn-vton-backend"', source)
        self.assertIn('GPU_TYPE = "L4"', source)
        self.assertIn("test_id: str | None = None", source)
        self.assertIn("return buffer.getvalue(), metadata", source)
        self.assertIn("guidance_scale=1.5", source)
        self.assertIn("segmentation_free=True", source)
        self.assertNotIn(".remote(", source)
        self.assertNotIn(".deploy(", source)

    def test_backend_image_runs_cpu_only_dependency_validation(self):
        source = Path("fashn_modal/backend_v2_async_patch.py").read_text(encoding="utf-8")
        self.assertIn('"python -m pip check"', source)
        self.assertIn("CPU-only package imports: PASS", source)
        self.assertIn("Resolved package versions:", source)
        self.assertIn('"python -m pip freeze --all"', source)

    def test_modal_definitions_import_with_mocked_cpu_only_client(self):
        class FakeImage:
            def apt_install(self, *args, **kwargs):
                return self

            def pip_install(self, *args, **kwargs):
                return self

            def run_commands(self, *args, **kwargs):
                return self

            def add_local_python_source(self, *args, **kwargs):
                return self

        class ImageFactory:
            @staticmethod
            def debian_slim(*args, **kwargs):
                return FakeImage()

        class FakeApp:
            def __init__(self, name):
                self.name = name
                self.options = []

            def function(self, **options):
                self.options.append(options)
                return lambda function: function

        class NamedResource:
            def __init__(self, name):
                self.name = name

            @classmethod
            def from_name(cls, name):
                return cls(name)

        fake_modal = types.ModuleType("modal")
        fake_modal.Image = ImageFactory
        fake_modal.App = FakeApp
        fake_modal.Volume = NamedResource
        fake_modal.Secret = NamedResource
        fake_modal.asgi_app = lambda: (lambda function: function)

        names = (
            "fashn_modal.backend_v2_async_patch",
            "fashn_modal.studio_v2_async_patch",
        )
        for name in names:
            sys.modules.pop(name, None)
        try:
            with patch.dict(sys.modules, {"modal": fake_modal}):
                backend = importlib.import_module(names[0])
                studio = importlib.import_module(names[1])
            self.assertEqual("fashn-vton-backend", backend.app.name)
            self.assertEqual("L4", backend.gpu_app.options[0]["gpu"])
            self.assertEqual("fashn-testing-studio", studio.app.name)
            self.assertNotIn("gpu", studio.studio_app.options[0])
            self.assertEqual(0, studio.studio_app.options[0]["min_containers"])
            self.assertEqual(1, studio.studio_app.options[0]["max_containers"])
        finally:
            for name in names:
                sys.modules.pop(name, None)


if __name__ == "__main__":
    unittest.main()

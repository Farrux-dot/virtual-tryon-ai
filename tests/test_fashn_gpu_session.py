from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from fashn_modal.async_jobs import JobStore
from fashn_modal.gpu_session import (
    AutoscalerSettings,
    BackendInfo,
    ESTIMATED_BACKEND_USD_PER_SECOND,
    GpuSessionManager,
    GpuSessionStore,
    RuntimeStats,
    estimated_usage,
    observe_session,
    session_status_text,
)
from fashn_modal.gpu_session_modal import ModalGpuControlGateway


BASELINE = AutoscalerSettings(0, 1, 0, 60)
WARM = AutoscalerSettings(1, 1, 0, 300)
IDLE = AutoscalerSettings(0, 1, 0, 300)
ZERO = RuntimeStats(0, 0, 0)
LIVE = RuntimeStats(0, 1, 0)


class FakeClock:
    def __init__(self):
        self.value = 0.0

    def monotonic(self):
        return self.value

    def sleep(self, seconds):
        self.value += float(seconds)


class FakeGateway:
    def __init__(self, *, stats=None, info=None, settings=BASELINE):
        self.info_value = info or BackendInfo("L4", 1, 2.0, 8192)
        self.settings_value = settings
        self.stats_values = list(stats or [ZERO])
        self.update_calls: list[AutoscalerSettings] = []
        self.fail_update_number: int | None = None
        self.stats_exception_at: int | None = None
        self.stats_calls = 0

    def backend_info(self):
        return self.info_value

    def autoscaler_settings(self):
        return self.settings_value

    def update_autoscaler(self, settings):
        self.update_calls.append(settings)
        if self.fail_update_number == len(self.update_calls):
            raise RuntimeError("simulated autoscaler failure")
        self.settings_value = settings
        return settings

    def current_stats(self):
        self.stats_calls += 1
        if self.stats_exception_at == self.stats_calls:
            raise RuntimeError("simulated stale Modal status")
        if len(self.stats_values) > 1:
            return self.stats_values.pop(0)
        return self.stats_values[0]


class GpuSessionManagerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.session_root = self.root / "studio_gpu_sessions_v1"
        self.job_root = self.root / "studio_jobs_v2_async"
        self.store = GpuSessionStore(self.session_root)
        self.clock = FakeClock()

    def tearDown(self):
        self.temporary.cleanup()

    def manager(self, gateway):
        return GpuSessionManager(
            self.store,
            gateway,
            self.job_root,
            monotonic=self.clock.monotonic,
            sleep=self.clock.sleep,
            poll_seconds=60,
        )

    def request(self, operation):
        accepted, state = self.store.request(operation)
        self.assertTrue(accepted)
        return state

    def ready_state(self):
        state = self.store.read()
        state.update(
            {
                "status": "Ready",
                "operation": None,
                "operation_id": None,
                "session_id": "b" * 32,
                "startup_requested_at_utc": "2026-11-01T09:58:00+00:00",
                "startup_failed_at_utc": None,
                "stop_requested_at_utc": None,
                "original_autoscaler": {
                    "min_containers": 0,
                    "max_containers": 1,
                    "buffer_containers": 0,
                    "scaledown_window": 60,
                },
                "last_applied_autoscaler": {
                    "min_containers": 0,
                    "max_containers": 1,
                    "buffer_containers": 0,
                    "scaledown_window": 300,
                },
                "settings_restored": False,
                "ready_at_utc": "2026-11-01T10:00:00+00:00",
                "live_containers": 1,
                "billing_risk": True,
            }
        )
        return self.store.write(state, event="test-ready")

    def add_active_job(self, state="Pending"):
        job_store = JobStore(self.job_root)
        job_id = "a" * 32
        job_store._write({"job_id": job_id, "state": state})
        return job_id

    def test_successful_start_verifies_live_l4_and_releases_floor(self):
        gateway = FakeGateway(stats=[ZERO, ZERO, LIVE])
        requested = self.request("start")
        result = self.manager(gateway).run("start", requested["operation_id"])
        self.assertEqual("Ready", result["status"])
        self.assertEqual([WARM, IDLE], gateway.update_calls)
        self.assertEqual(1, result["live_containers"])
        self.assertTrue(result["billing_risk"])
        self.assertIn("No inference was submitted", result["message"])

    def test_start_timeout_restores_exact_original_settings(self):
        gateway = FakeGateway(stats=[ZERO])
        requested = self.request("start")
        result = self.manager(gateway).run("start", requested["operation_id"])
        self.assertEqual("Error", result["status"])
        self.assertEqual([WARM, BASELINE], gateway.update_calls)
        self.assertTrue(result["settings_restored"])
        self.assertFalse(result["billing_risk"])
        self.assertGreaterEqual(self.clock.value, 300)

    def test_failed_initial_autoscaler_update_changes_nothing_else(self):
        gateway = FakeGateway(stats=[ZERO])
        gateway.fail_update_number = 1
        requested = self.request("start")
        result = self.manager(gateway).run("start", requested["operation_id"])
        self.assertEqual("Error", result["status"])
        self.assertEqual([WARM], gateway.update_calls)
        self.assertEqual(BASELINE, gateway.settings_value)
        self.assertFalse(result["billing_risk"])

    def test_wrong_gpu_blocks_start_before_autoscaler_update(self):
        gateway = FakeGateway(info=BackendInfo("A10", 1), stats=[ZERO])
        requested = self.request("start")
        result = self.manager(gateway).run("start", requested["operation_id"])
        self.assertEqual("Unknown", result["status"])
        self.assertEqual([], gateway.update_calls)

    def test_changed_backend_cpu_or_memory_blocks_costed_start(self):
        gateway = FakeGateway(info=BackendInfo("L4", 1, 4.0, 16384), stats=[ZERO])
        requested = self.request("start")
        result = self.manager(gateway).run("start", requested["operation_id"])
        self.assertEqual("Unknown", result["status"])
        self.assertEqual([], gateway.update_calls)

    def test_active_cloud_input_blocks_start(self):
        gateway = FakeGateway(stats=[RuntimeStats(1, 0, 0)])
        requested = self.request("start")
        result = self.manager(gateway).run("start", requested["operation_id"])
        self.assertEqual("Unknown", result["status"])
        self.assertEqual([], gateway.update_calls)

    def test_successful_stop_restores_baseline_and_waits_for_zero(self):
        self.ready_state()
        gateway = FakeGateway(stats=[LIVE, LIVE, ZERO], settings=IDLE)
        requested = self.request("stop")
        result = self.manager(gateway).run("stop", requested["operation_id"])
        self.assertEqual("Off", result["status"])
        self.assertEqual([BASELINE], gateway.update_calls)
        self.assertTrue(result["settings_restored"])
        self.assertFalse(result["billing_risk"])

    def test_stop_is_blocked_by_persisted_active_job(self):
        self.ready_state()
        job_id = self.add_active_job("Pending")
        gateway = FakeGateway(stats=[LIVE], settings=IDLE)
        requested = self.request("stop")
        result = self.manager(gateway).run("stop", requested["operation_id"])
        self.assertEqual("Ready", result["status"])
        self.assertIn(job_id, result["message"])
        self.assertEqual([], gateway.update_calls)

    def test_stop_is_blocked_by_running_cloud_input(self):
        self.ready_state()
        gateway = FakeGateway(stats=[RuntimeStats(0, 1, 1)], settings=IDLE)
        requested = self.request("stop")
        result = self.manager(gateway).run("stop", requested["operation_id"])
        self.assertIn(result["status"], {"Ready", "Unknown"})
        self.assertEqual([], gateway.update_calls)

    def test_failed_shutdown_observation_reports_unknown_and_billing_risk(self):
        self.ready_state()
        gateway = FakeGateway(stats=[LIVE], settings=IDLE)
        requested = self.request("stop")
        result = self.manager(gateway).run("stop", requested["operation_id"])
        self.assertEqual("Unknown", result["status"])
        self.assertTrue(result["billing_risk"])
        self.assertEqual([BASELINE], gateway.update_calls)

    def test_idle_shutdown_is_observed_without_an_autoscaler_mutation(self):
        self.ready_state()
        gateway = FakeGateway(stats=[ZERO], settings=IDLE)
        result = observe_session(self.store, gateway)
        self.assertEqual("Off", result["status"])
        self.assertFalse(result["billing_risk"])
        self.assertEqual([], gateway.update_calls)
        self.assertFalse(result["settings_restored"])

    def test_browser_closure_does_not_own_the_start_worker(self):
        gateway = FakeGateway(stats=[ZERO, LIVE])
        requested = self.request("start")
        restarted_store = GpuSessionStore(self.session_root)
        restarted_manager = GpuSessionManager(
            restarted_store,
            gateway,
            self.job_root,
            monotonic=self.clock.monotonic,
            sleep=self.clock.sleep,
            poll_seconds=60,
        )
        result = restarted_manager.run("start", requested["operation_id"])
        self.assertEqual("Ready", result["status"])

    def test_studio_restart_preserves_ready_state(self):
        self.ready_state()
        restarted = GpuSessionStore(self.session_root)
        self.assertEqual("Ready", restarted.read()["status"])

    def test_duplicate_start_click_reuses_the_existing_operation(self):
        accepted, first = self.store.request("start")
        duplicate_accepted, second = self.store.request("start")
        self.assertTrue(accepted)
        self.assertFalse(duplicate_accepted)
        self.assertEqual(first["operation_id"], second["operation_id"])

    def test_conflicting_stop_during_start_is_not_queued(self):
        self.store.request("start")
        accepted, state = self.store.request("stop")
        self.assertFalse(accepted)
        self.assertEqual("Starting", state["status"])

    def test_stale_modal_status_restores_settings_and_reports_unknown(self):
        gateway = FakeGateway(stats=[ZERO])
        gateway.stats_exception_at = 2
        requested = self.request("start")
        result = self.manager(gateway).run("start", requested["operation_id"])
        self.assertEqual("Unknown", result["status"])
        self.assertEqual([WARM, BASELINE], gateway.update_calls)
        self.assertTrue(result["settings_restored"])

    def test_missing_stop_baseline_does_not_guess_settings(self):
        state = self.store.read()
        state.update(
            {
                "status": "Unknown",
                "live_containers": 1,
                "billing_risk": True,
                "settings_restored": False,
            }
        )
        self.store.write(state, event="test-unmanaged-live")
        gateway = FakeGateway(stats=[LIVE], settings=IDLE)
        requested = self.request("stop")
        result = self.manager(gateway).run("stop", requested["operation_id"])
        self.assertEqual("Unknown", result["status"])
        self.assertEqual([], gateway.update_calls)

    def test_observation_failure_never_updates_autoscaler(self):
        gateway = FakeGateway(stats=[ZERO])
        gateway.stats_exception_at = 1
        result = observe_session(self.store, gateway)
        self.assertEqual("Unknown", result["status"])
        self.assertEqual([], gateway.update_calls)

    def test_cost_is_explicitly_an_estimate(self):
        state = self.ready_state()
        state["status"] = "Off"
        state["off_observed_at_utc"] = "2026-11-01T10:05:00+00:00"
        usage = estimated_usage(state, observed_at_utc="2026-11-01T10:10:00+00:00")
        self.assertEqual(120.0, usage["startup_ready_seconds"])
        self.assertEqual(300.0, usage["observed_running_seconds"])
        self.assertEqual(300.0, usage["ready_to_observation_seconds"])
        self.assertAlmostEqual(300 * ESTIMATED_BACKEND_USD_PER_SECOND, usage["estimated_usd"])
        self.assertFalse(usage["is_billing_record"])
        status_text = session_status_text(state)
        self.assertIn("- Startup wait:", status_text)
        self.assertIn("- Observed running duration:", status_text)
        self.assertIn("- Estimated compute from this session only:", status_text)
        self.assertIn("not a Modal invoice", status_text)

    def test_new_start_clears_the_prior_session_timestamps_and_cost(self):
        previous = self.ready_state()
        previous.update(
            {
                "status": "Off",
                "off_observed_at_utc": "2026-11-01T10:05:00+00:00",
                "settings_restored": True,
                "live_containers": 0,
                "billing_risk": False,
            }
        )
        self.store.write(previous, event="test-prior-session-off")

        requested = self.request("start")

        self.assertNotEqual("b" * 32, requested["session_id"])
        self.assertEqual(requested["operation_id"], requested["session_id"])
        self.assertIsNotNone(requested["startup_requested_at_utc"])
        self.assertIsNone(requested["ready_at_utc"])
        self.assertIsNone(requested["startup_failed_at_utc"])
        self.assertIsNone(requested["off_observed_at_utc"])
        usage = estimated_usage(requested, observed_at_utc=requested["startup_requested_at_utc"])
        self.assertEqual("in_progress", usage["startup_wait_outcome"])
        self.assertEqual(0.0, usage["startup_wait_seconds"])
        self.assertIsNone(usage["observed_running_seconds"])
        self.assertIsNone(usage["estimated_usd"])

    def test_successful_session_followed_by_timeout_has_no_stale_ready_or_cost(self):
        previous = self.ready_state()
        previous.update(
            {
                "status": "Off",
                "off_observed_at_utc": "2026-11-01T10:05:00+00:00",
                "settings_restored": True,
                "live_containers": 0,
                "billing_risk": False,
            }
        )
        self.store.write(previous, event="test-successful-session-off")
        requested = self.request("start")

        result = self.manager(FakeGateway(stats=[ZERO])).run("start", requested["operation_id"])

        self.assertEqual("Error", result["status"])
        self.assertIsNone(result["ready_at_utc"])
        self.assertIsNotNone(result["startup_failed_at_utc"])
        usage = estimated_usage(result)
        self.assertEqual("failed", usage["startup_wait_outcome"])
        self.assertIsNone(usage["observed_running_seconds"])
        self.assertIsNone(usage["estimated_usd"])

    def test_two_consecutive_failed_starts_do_not_share_timing_or_cost(self):
        first = self.request("start")
        first_result = self.manager(FakeGateway(stats=[ZERO])).run("start", first["operation_id"])
        second = self.request("start")
        second_result = self.manager(FakeGateway(stats=[ZERO])).run("start", second["operation_id"])

        self.assertEqual("Error", first_result["status"])
        self.assertEqual("Error", second_result["status"])
        self.assertNotEqual(first_result["session_id"], second_result["session_id"])
        self.assertIsNone(second_result["ready_at_utc"])
        self.assertNotEqual(
            first_result["startup_failed_at_utc"], second_result["startup_failed_at_utc"]
        )
        self.assertIsNone(estimated_usage(second_result)["estimated_usd"])

    def test_invalid_or_incomplete_timestamps_never_create_a_cost_estimate(self):
        invalid = {
            "status": "Off",
            "session_id": "c" * 32,
            "startup_requested_at_utc": "2026-11-01T10:00:00+00:00",
            "ready_at_utc": "2026-11-01T09:59:59+00:00",
            "off_observed_at_utc": "2026-11-01T10:05:00+00:00",
        }
        incomplete = {
            "status": "Starting",
            "session_id": "d" * 32,
            "startup_requested_at_utc": "not-a-timestamp",
            "ready_at_utc": None,
            "off_observed_at_utc": None,
        }

        invalid_usage = estimated_usage(invalid)
        incomplete_usage = estimated_usage(incomplete, observed_at_utc="not-a-timestamp")

        self.assertIsNone(invalid_usage["startup_ready_seconds"])
        self.assertIsNone(invalid_usage["observed_running_seconds"])
        self.assertIsNone(invalid_usage["estimated_usd"])
        self.assertEqual("unavailable", incomplete_usage["startup_wait_outcome"])
        self.assertIsNone(incomplete_usage["estimated_usd"])

    def test_error_state_rejects_even_valid_looking_previous_ready_timestamps(self):
        state = self.ready_state()
        state.update(
            {
                "status": "Error",
                "startup_failed_at_utc": "2026-11-01T10:01:00+00:00",
                "off_observed_at_utc": "2026-11-01T10:05:00+00:00",
            }
        )

        usage = estimated_usage(state, observed_at_utc="2026-11-01T10:10:00+00:00")

        self.assertEqual(120.0, usage["startup_ready_seconds"])
        self.assertIsNone(usage["observed_running_seconds"])
        self.assertIsNone(usage["estimated_usd"])

    def test_state_contains_no_credentials_or_private_payloads(self):
        requested = self.request("start")
        serialized = json.dumps(requested).lower()
        self.assertNotIn("password", serialized)
        self.assertNotIn("token", serialized)
        self.assertNotIn("person", serialized)
        self.assertNotIn("garment", serialized)


class ModalGatewayAdapterTests(unittest.TestCase):
    class Value:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class Autoscaler:
        def __init__(self, parent):
            self.parent = parent

        def settings(self):
            return ModalGatewayAdapterTests.Value(
                min_containers=0,
                max_containers=1,
                buffer_containers=0,
                scaledown_window=60,
            )

        def update(self, **kwargs):
            self.parent.updates.append(kwargs)
            return ModalGatewayAdapterTests.Value(**kwargs)

    class Function:
        def __init__(self):
            self.updates = []
            self.autoscaler = ModalGatewayAdapterTests.Autoscaler(self)

        def info(self, refresh=False):
            return ModalGatewayAdapterTests.Value(
                gpus=[("L4", 1)], cpu=2.0, memory_mib=8192
            )

        def get_current_stats(self):
            return ModalGatewayAdapterTests.Value(
                backlog=0, num_total_runners=1, num_running_inputs=0
            )

    def test_adapter_uses_documented_info_autoscaler_and_current_stats(self):
        function = self.Function()
        gateway = ModalGpuControlGateway(function)
        self.assertEqual(BackendInfo("L4", 1, 2.0, 8192), gateway.backend_info())
        self.assertEqual(BASELINE, gateway.autoscaler_settings())
        self.assertEqual(LIVE, gateway.current_stats())
        self.assertEqual(IDLE, gateway.update_autoscaler(IDLE))
        self.assertEqual(
            [
                {
                    "min_containers": 0,
                    "max_containers": 1,
                    "buffer_containers": 0,
                    "scaledown_window": 300,
                }
            ],
            function.updates,
        )


class StudioGpuControlSourceTests(unittest.TestCase):
    def test_studio_controls_are_authenticated_cpu_only_and_do_not_submit_inference(self):
        source = Path("fashn_modal/studio_v2_async_patch.py").read_text(encoding="utf-8")
        manager = Path("fashn_modal/gpu_session.py").read_text(encoding="utf-8")
        self.assertIn('auth=authenticate', source)
        self.assertIn('gr.Button("Start GPU"', source)
        self.assertIn('gr.Button("Stop GPU"', source)
        self.assertIn('gr.Button("Refresh GPU Status"', source)
        self.assertIn("gpu_session_operation.spawn(operation", source)
        self.assertNotIn("gpu=", source)
        self.assertNotIn("generate_tryon", manager)
        self.assertNotIn("FunctionCall", manager)
        self.assertNotIn(".cancel(", manager)

    def test_existing_backend_and_studio_names_are_preserved(self):
        source = Path("fashn_modal/studio_v2_async_patch.py").read_text(encoding="utf-8")
        self.assertIn('STUDIO_APP_NAME = "fashn-testing-studio"', source)
        self.assertIn('BACKEND_APP_NAME = "fashn-vton-backend"', source)
        self.assertIn('BACKEND_FUNCTION_NAME = "generate_tryon"', source)
        self.assertIn('AUTH_SECRET_NAME = "fashn-testing-auth"', source)


if __name__ == "__main__":
    unittest.main()

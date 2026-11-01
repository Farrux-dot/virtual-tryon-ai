import json
from pathlib import Path
import tempfile
import unittest

from fashn_modal.performance import (
    DEFAULT_DELAY_THRESHOLDS,
    PERFORMANCE_HISTORY_NAMESPACE,
    DelayThresholds,
    PerformanceHistoryStore,
    PerformanceRecordError,
    alternative_execution_text,
    build_performance_snapshot,
    parse_delay_thresholds,
    performance_status_text,
)


JOB_ID = "d9d8da43f87e4ff1a841ac4a8cbe6668"


def completed_record():
    return {
        "job_id": JOB_ID,
        "state": "Completed",
        "submitted_at_utc": "2026-11-01T10:44:12.214154+00:00",
        "started_at_utc": "2026-11-01T11:00:56.977678+00:00",
        "finished_at_utc": "2026-11-01T11:01:31.781653+00:00",
        "timing": {
            "scheduling_seconds": 1004.764,
            "execution_seconds": 34.804,
        },
        "backend_metadata": {"duration_seconds": 21.72},
        "modal_call_stale": False,
    }


class PerformanceCalculationTests(unittest.TestCase):
    def test_completed_job_uses_verified_persisted_timings(self):
        snapshot = build_performance_snapshot(completed_record())
        measurements = snapshot["measurements"]
        self.assertEqual(1004.764, measurements["scheduling_seconds"])
        self.assertEqual(34.804, measurements["execution_seconds"])
        self.assertEqual(1039.567, measurements["total_elapsed_seconds"])
        self.assertEqual(21.72, measurements["pipeline_seconds"])
        self.assertIsNone(measurements["backend_startup_seconds"])
        self.assertIsNone(measurements["recovery_seconds"])
        self.assertEqual("critical", snapshot["delay_warning"]["level"])

    def test_missing_timestamps_remain_unavailable(self):
        snapshot = build_performance_snapshot(
            {"job_id": JOB_ID, "state": "Completed", "timing": {}},
            observed_at_utc="2026-11-01T12:00:00+00:00",
        )
        measurements = snapshot["measurements"]
        self.assertTrue(all(value is None for value in measurements.values()))
        self.assertEqual("unavailable", snapshot["delay_warning"]["level"])
        text = performance_status_text(snapshot)
        self.assertIn("Scheduling wait: unavailable", text)
        self.assertIn("Backend startup: unavailable", text)

    def test_pending_delay_crosses_2_5_and_15_minute_thresholds(self):
        record = {
            "job_id": JOB_ID,
            "state": "Pending",
            "submitted_at_utc": "2026-11-01T10:00:00+00:00",
            "timing": {},
        }
        cases = (
            ("2026-11-01T10:01:59+00:00", "normal"),
            ("2026-11-01T10:02:00+00:00", "notice"),
            ("2026-11-01T10:05:00+00:00", "warning"),
            ("2026-11-01T10:15:00+00:00", "critical"),
        )
        for observed, expected in cases:
            with self.subTest(observed=observed):
                snapshot = build_performance_snapshot(
                    record,
                    observed_at_utc=observed,
                )
                self.assertEqual(expected, snapshot["delay_warning"]["level"])
                self.assertEqual(
                    "elapsed wait at observation time",
                    snapshot["delay_warning"]["basis"],
                )

    def test_custom_thresholds_are_validated(self):
        thresholds = parse_delay_thresholds("1,3,10")
        self.assertEqual(60.0, thresholds.notice_seconds)
        self.assertEqual(180.0, thresholds.warning_seconds)
        self.assertEqual(600.0, thresholds.critical_seconds)
        with self.assertRaises(PerformanceRecordError):
            parse_delay_thresholds("5,2,15")
        with self.assertRaises(PerformanceRecordError):
            parse_delay_thresholds("2,5")

    def test_stale_modal_status_is_visible_without_state_guessing(self):
        record = completed_record()
        record["state"] = "Pending"
        record.pop("finished_at_utc")
        record["timing"]["execution_seconds"] = None
        record["modal_call_stale"] = True
        snapshot = build_performance_snapshot(record)
        self.assertTrue(snapshot["modal_call_stale"])
        self.assertIn("Modal status is stale", performance_status_text(snapshot))
        self.assertEqual("Pending", snapshot["state"])

    def test_recovery_duration_is_recorded_only_when_measured(self):
        without_recovery = build_performance_snapshot(completed_record())
        with_recovery = build_performance_snapshot(
            completed_record(), recovery_duration_seconds=0.417
        )
        self.assertIsNone(without_recovery["measurements"]["recovery_seconds"])
        self.assertEqual(0.417, with_recovery["measurements"]["recovery_seconds"])
        self.assertEqual(
            "Studio recovery timer", with_recovery["sources"]["recovery_seconds"]
        )

    def test_execution_options_are_read_only(self):
        snapshot = build_performance_snapshot(completed_record())
        text = alternative_execution_text(snapshot)
        self.assertIn("read-only", text)
        self.assertIn("never switches GPUs", text)
        self.assertIn("L4 warm-container", text)


class PerformanceHistoryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.history_root = self.root / PERFORMANCE_HISTORY_NAMESPACE

    def tearDown(self):
        self.temporary.cleanup()

    def test_history_survives_container_restart(self):
        snapshot = build_performance_snapshot(completed_record())
        created, path = PerformanceHistoryStore(self.history_root).record(
            snapshot, source="refresh"
        )
        self.assertTrue(created)
        self.assertTrue(path.is_file())
        restarted = PerformanceHistoryStore(self.history_root)
        events = restarted.list_events(JOB_ID)
        self.assertEqual(1, len(events))
        self.assertEqual(JOB_ID, events[0]["snapshot"]["job_id"])

    def test_duplicate_completed_refresh_does_not_create_another_event(self):
        store = PerformanceHistoryStore(self.history_root)
        first = build_performance_snapshot(
            completed_record(), observed_at_utc="2026-11-01T12:00:00+00:00"
        )
        second = build_performance_snapshot(
            completed_record(), observed_at_utc="2026-11-01T13:00:00+00:00"
        )
        self.assertTrue(store.record(first, source="refresh")[0])
        self.assertFalse(store.record(second, source="refresh")[0])
        self.assertEqual(1, len(store.list_events(JOB_ID)))

    def test_warning_transition_creates_one_new_pending_event(self):
        store = PerformanceHistoryStore(self.history_root)
        record = {
            "job_id": JOB_ID,
            "state": "Pending",
            "submitted_at_utc": "2026-11-01T10:00:00+00:00",
            "timing": {},
        }
        notice = build_performance_snapshot(
            record, observed_at_utc="2026-11-01T10:02:00+00:00"
        )
        warning = build_performance_snapshot(
            record, observed_at_utc="2026-11-01T10:05:00+00:00"
        )
        self.assertTrue(store.record(notice, source="refresh")[0])
        self.assertTrue(store.record(warning, source="refresh")[0])
        self.assertEqual(2, len(store.list_events(JOB_ID)))

    def test_history_does_not_modify_existing_job_record(self):
        job_record = self.root / "studio_jobs_v2_async" / "jobs" / JOB_ID / "job.json"
        job_record.parent.mkdir(parents=True)
        original = b'{"sentinel":"unchanged"}\n'
        job_record.write_bytes(original)
        snapshot = build_performance_snapshot(completed_record())
        PerformanceHistoryStore(self.history_root).record(snapshot, source="refresh")
        self.assertEqual(original, job_record.read_bytes())

    def test_repeated_recovery_keeps_first_append_only_event(self):
        store = PerformanceHistoryStore(self.history_root)
        first = build_performance_snapshot(
            completed_record(), recovery_duration_seconds=0.3
        )
        second = build_performance_snapshot(
            completed_record(), recovery_duration_seconds=0.5
        )
        self.assertTrue(store.record(first, source="recover")[0])
        self.assertFalse(store.record(second, source="recover")[0])
        event = store.list_events(JOB_ID)[0]
        self.assertEqual(0.3, event["snapshot"]["measurements"]["recovery_seconds"])

    def test_invalid_history_source_is_rejected(self):
        snapshot = build_performance_snapshot(completed_record())
        with self.assertRaises(PerformanceRecordError):
            PerformanceHistoryStore(self.history_root).record(
                snapshot, source="../escape"
            )


class PerformanceDeploymentSourceTests(unittest.TestCase):
    def test_monitoring_module_is_cpu_only(self):
        source = Path("fashn_modal/performance.py").read_text(encoding="utf-8")
        self.assertNotIn("import modal", source)
        self.assertNotIn(".spawn(", source)
        self.assertNotIn(".remote(", source)
        self.assertNotIn("gpu=", source)

    def test_studio_keeps_v6_targets_and_adds_read_only_panels(self):
        source = Path("fashn_modal/studio_v2_async_patch.py").read_text(
            encoding="utf-8"
        )
        self.assertIn('STUDIO_APP_NAME = "fashn-testing-studio"', source)
        self.assertIn('BACKEND_APP_NAME = "fashn-vton-backend"', source)
        self.assertIn("PERFORMANCE_HISTORY_NAMESPACE", source)
        self.assertIn("Verified performance", source)
        self.assertIn("Execution options", source)
        self.assertNotIn("gpu=", source)

    def test_default_thresholds_are_2_5_and_15_minutes(self):
        self.assertEqual(120.0, DEFAULT_DELAY_THRESHOLDS.notice_seconds)
        self.assertEqual(300.0, DEFAULT_DELAY_THRESHOLDS.warning_seconds)
        self.assertEqual(900.0, DEFAULT_DELAY_THRESHOLDS.critical_seconds)


if __name__ == "__main__":
    unittest.main()

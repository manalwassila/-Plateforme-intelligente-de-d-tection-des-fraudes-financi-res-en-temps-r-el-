import tempfile
import unittest
from pathlib import Path

import fraudshield.history as history
from fraudshield import event_store


class StreamEventStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.old_path = history.DB_PATH
        history.DB_PATH = Path(self.temp.name) / "fraudshield.sqlite"

    def tearDown(self):
        history.DB_PATH = self.old_path
        self.temp.cleanup()

    def test_records_run_events_and_completion(self):
        event_store.start_run("run-1", "silver-1", "model-1", 2, 0)
        event_store.record_event(
            "run-1", 0, 120.5, 12.5, 0.8, 1, 0.6
        )
        event_store.record_event(
            "run-1", 1, 121.5, 8.0, 0.1, 0, 0.6
        )

        run = event_store.latest_run()
        self.assertEqual(run["simulation_run_id"], "run-1")
        self.assertEqual(run["status"], "running")
        self.assertEqual(run["processed_count"], 2)

        event_store.complete_run("run-1")
        run = event_store.latest_run()
        events = event_store.list_events("run-1")
        self.assertEqual(run["status"], "completed")
        self.assertEqual(run["processed_count"], 2)
        self.assertEqual([row["transaction_index"] for row in events], [0, 1])
        self.assertEqual(events[0]["training_run_id"], "model-1")
        self.assertEqual(events[0]["prediction"], 1)
        self.assertNotIn("Class", events[0])

    def test_persists_manual_review_for_predicted_alerts(self):
        event_store.start_run("review-run", "silver-1", "model-1", 1, 0)
        event_store.record_event(
            "review-run", 0, 120.5, 12.5, 0.8, 1, 0.6
        )
        alert = event_store.list_alerts()[0]

        event_store.update_event_investigation(
            alert["event_id"], "False positive", "Reviewed for the demo"
        )

        updated = event_store.list_alerts()[0]
        self.assertEqual(updated["investigation_status"], "False positive")
        self.assertEqual(updated["analyst_notes"], "Reviewed for the demo")

    def test_review_history_keeps_each_status_transition(self):
        event_store.start_run("audit-run", "silver-1", "model-1", 1, 0)
        event_store.record_event(
            "audit-run", 0, 120.5, 12.5, 0.8, 1, 0.6
        )
        event_id = event_store.list_alerts()[0]["event_id"]
        event_store.update_event_investigation(
            event_id, "Reviewed", "Initial review"
        )
        event_store.update_event_investigation(
            event_id, "False positive", "Final review"
        )

        reviews = event_store.list_event_reviews(event_id)

        self.assertEqual(
            [row["previous_status"] for row in reviews],
            ["Reviewed", "New"],
        )
        self.assertEqual(
            [row["new_status"] for row in reviews],
            ["False positive", "Reviewed"],
        )
        self.assertEqual(
            [row["analyst_notes"] for row in reviews],
            ["Final review", "Initial review"],
        )

    def test_rejects_review_for_unknown_or_non_alert_event(self):
        event_store.start_run("normal-run", "silver-1", "model-1", 1, 0)
        event_store.record_event(
            "normal-run", 0, 120.5, 12.5, 0.1, 0, 0.6
        )

        with self.assertRaisesRegex(ValueError, "introuvable"):
            event_store.update_event_investigation(
                "normal-run:0", "Reviewed"
            )

        with self.assertRaisesRegex(ValueError, "Statut"):
            event_store.update_event_investigation(
                "normal-run:0", "Unknown"
            )

    def test_migrates_existing_stream_event_table(self):
        with history.database() as db:
            db.execute(
                """CREATE TABLE simulation_runs (
                    simulation_run_id TEXT PRIMARY KEY,
                    silver_run_id TEXT NOT NULL,
                    training_run_id TEXT NOT NULL,
                    started_at_utc TEXT NOT NULL,
                    completed_at_utc TEXT,
                    requested_limit INTEGER NOT NULL,
                    interval_seconds REAL NOT NULL,
                    processed_count INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    error_message TEXT
                )"""
            )
            db.execute(
                """CREATE TABLE stream_events (
                    event_id TEXT PRIMARY KEY,
                    simulation_run_id TEXT NOT NULL,
                    silver_run_id TEXT NOT NULL,
                    training_run_id TEXT NOT NULL,
                    transaction_index INTEGER NOT NULL,
                    transaction_time REAL NOT NULL,
                    amount REAL NOT NULL,
                    risk_score REAL NOT NULL,
                    prediction INTEGER NOT NULL,
                    threshold REAL NOT NULL,
                    received_at_utc TEXT NOT NULL
                )"""
            )
            db.execute(
                """INSERT INTO stream_events VALUES (
                    'legacy-run:0', 'legacy-run', 'silver-1', 'model-1',
                    0, 120.5, 12.5, 0.8, 1, 0.6, '2026-12-22T12:00:00Z'
                )"""
            )

        alert = event_store.list_alerts()[0]

        self.assertEqual(alert["investigation_status"], "New")
        self.assertEqual(alert["analyst_notes"], "")

    def test_rejects_invalid_scores_without_storing_event(self):
        event_store.start_run("run-2", "silver-1", "model-1", 1, 0)

        with self.assertRaisesRegex(ValueError, "risk_score"):
            event_store.record_event(
                "run-2", 0, 120.5, 12.5, 1.2, 1, 0.6
            )

        self.assertEqual(event_store.list_events("run-2"), [])
        self.assertEqual(event_store.latest_run()["processed_count"], 0)

    def test_latest_run_uses_precise_start_time(self):
        event_store.start_run("run-first", "silver-1", "model-1", 1, 0)
        event_store.start_run("run-second", "silver-1", "model-1", 1, 0)

        self.assertEqual(event_store.latest_run()["simulation_run_id"], "run-second")

    def test_failed_run_keeps_durable_partial_count(self):
        event_store.start_run("run-3", "silver-1", "model-1", 2, 0)
        event_store.record_event(
            "run-3", 0, 120.5, 12.5, 0.8, 1, 0.6
        )
        event_store.fail_run("run-3", "Stopped by user")

        run = event_store.latest_run()
        self.assertEqual(run["status"], "failed")
        self.assertEqual(run["processed_count"], 1)
        self.assertEqual(run["error_message"], "Stopped by user")


if __name__ == "__main__":
    unittest.main()

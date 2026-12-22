import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd

from fraudshield import event_store
import fraudshield.history as history
import dashboard.app as webapp
from fraudshield.inference import REQUIRED_FEATURES


class FraudShieldWebTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.old_db_path = history.DB_PATH
        history.DB_PATH = Path(self.temp.name) / "fraudshield.sqlite"
        webapp.app.config.update(TESTING=True)
        self.client = webapp.app.test_client()

    def tearDown(self):
        history.DB_PATH = self.old_db_path
        webapp.app.config.update(TESTING=False)
        self.temp.cleanup()

    def test_homepage_serves_custom_frontend_assets(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"FraudShield", response.data)
        self.assertIn(b"app.css", response.data)
        self.assertIn(b"app.js", response.data)
        self.assertIn(b"Stabilit", response.data)
        self.assertIn(b'id="sidebar-backdrop"', response.data)
        self.assertIn(b'aria-expanded="false"', response.data)
        self.assertIn(b'<svg viewBox="0 0 24 24">', response.data)
        with self.client.get("/static/css/app.css") as css_response:
            self.assertEqual(css_response.status_code, 200)
        with self.client.get("/static/js/app.js") as js_response:
            self.assertEqual(js_response.status_code, 200)

    def test_api_predictions_never_returns_target_label(self):
        history.save_prediction(
            12.5,
            {
                "probability": 0.8,
                "threshold": 0.4,
                "prediction": 1,
                "model_name": "Random Forest",
                "model_version": "test-v1",
            },
            "Manual Input",
        )

        response = self.client.get("/api/predictions")

        self.assertEqual(response.status_code, 200)
        row = response.get_json()["rows"][0]
        self.assertIn("prediction_id", row)
        self.assertNotIn("Class", row)
        self.assertNotIn("label", row)

    def test_prediction_review_api_appends_audit_history(self):
        prediction_id = history.save_prediction(
            12.5,
            {
                "probability": 0.8,
                "threshold": 0.4,
                "prediction": 1,
                "model_name": "Random Forest",
                "model_version": "test-v1",
            },
            "Manual Input",
        )

        response = self.client.post(
            f"/api/predictions/{prediction_id}/review",
            json={"status": "Reviewed", "notes": "Vérifiée manuellement"},
        )

        self.assertEqual(response.status_code, 200)
        review = response.get_json()["reviews"][0]
        self.assertEqual(review["previous_status"], "New")
        self.assertEqual(review["new_status"], "Reviewed")
        self.assertEqual(review["analyst_notes"], "Vérifiée manuellement")
        self.assertEqual(history.list_predictions()[0]["investigation_status"], "Reviewed")

    def test_prediction_review_rejects_unknown_status(self):
        prediction_id = history.save_prediction(
            12.5,
            {
                "probability": 0.8,
                "threshold": 0.4,
                "prediction": 1,
                "model_name": "Random Forest",
                "model_version": "test-v1",
            },
            "Manual Input",
        )

        response = self.client.post(
            f"/api/predictions/{prediction_id}/review",
            json={"status": "Unknown", "notes": ""},
        )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(history.list_prediction_reviews(prediction_id), [])

    def test_sample_endpoint_never_returns_class(self):
        sample_path = Path(self.temp.name) / "transactions.csv"
        metadata_path = Path(self.temp.name) / "metadata.json"
        values = {feature: 0.0 for feature in REQUIRED_FEATURES}
        values.update({"Amount": 17.5, "label": 1})
        pd.DataFrame([values]).to_csv(sample_path, index=False)
        metadata_path.write_text(
            json.dumps({"source_file": "creditcard.csv", "source_type": "public_dataset"}),
            encoding="utf-8",
        )
        with patch.object(webapp, "SILVER_PATH", sample_path), patch.object(
            webapp, "METADATA_PATH", metadata_path
        ):
            response = self.client.get("/api/samples")

        self.assertEqual(response.status_code, 200)
        sample = response.get_json()["rows"][0]["values"]
        self.assertEqual(sample["Amount"], 17.5)
        self.assertNotIn("label", sample)
        self.assertNotIn("Class", sample)

    def test_overview_exposes_uncertainty_bounds_for_legacy_metrics(self):
        silver = {
            "source_file": "creditcard.csv",
            "source_type": "public_dataset",
            "row_count": 283726,
            "feature_count": 30,
            "silver_run_id": "silver-test",
        }
        result = {
            "model": "Random Forest",
            "threshold": 0.6,
            "validation_f1": 0.8485,
            "precision": 37 / 41,
            "recall": 37 / 52,
            "f1": 0.7957,
            "accuracy": 0.9996,
            "roc_auc": 0.9395,
            "pr_auc": 0.7229,
            "true_positives": 37,
            "false_positives": 4,
            "false_negatives": 15,
            "true_negatives": 42501,
        }
        metrics = {
            "results": [result],
            "chosen": "Random Forest",
            "chosen_threshold": 0.6,
            "train_rows": 198609,
            "validation_rows": 42560,
            "test_rows": 42557,
            "training_run_id": "training-test",
        }
        with patch.object(
            webapp, "_current_state", return_value=(silver, metrics, True, True)
        ), patch.object(webapp, "_overview_simulation", return_value=None):
            response = self.client.get("/api/overview")

        self.assertEqual(response.status_code, 200)
        chosen = response.get_json()["metrics"]["chosen_result"]
        self.assertAlmostEqual(chosen["precision_ci95"][0], 0.7745, places=4)
        self.assertAlmostEqual(chosen["precision_ci95"][1], 0.9614, places=4)
        self.assertAlmostEqual(chosen["recall_ci95"][0], 0.5773, places=4)
        self.assertAlmostEqual(chosen["recall_ci95"][1], 0.8167, places=4)

    def test_overview_marks_backtest_from_old_silver_as_stale(self):
        silver = {"silver_run_id": "current-silver", "source_sha256": "current-hash"}
        backtest = {"silver_run_id": "old-silver", "source_sha256": "old-hash"}
        with patch.object(webapp, "_read_json", return_value=backtest):
            payload = webapp._overview_backtest(silver, True)

        self.assertFalse(payload["current"])
        self.assertIn("ne correspond plus", payload["error"])

    def test_overview_includes_backtest_matching_current_silver(self):
        silver = {"silver_run_id": "silver-v1", "source_sha256": "hash-v1"}
        backtest = {
            "silver_run_id": "silver-v1",
            "source_sha256": "hash-v1",
            "folds": 3,
        }
        with patch.object(webapp, "_read_json", return_value=backtest):
            payload = webapp._overview_backtest(silver, True)

        self.assertTrue(payload["current"])
        self.assertEqual(payload["folds"], 3)

    def test_invalid_inference_is_rejected_before_loading_model(self):
        with patch.object(webapp, "load_inference_engine") as load_model:
            response = self.client.post(
                "/api/infer",
                json={"mode": "Manual Input", "values": {"Time": 1, "Amount": 2}},
            )

        self.assertEqual(response.status_code, 400)
        load_model.assert_not_called()

    def test_simulation_api_reports_model_loading_as_starting(self):
        process = Mock()
        process.poll.return_value = None
        with patch.object(webapp, "_simulation_process", process), patch.object(
            webapp, "_simulation_run_id", "new-run"
        ), patch.object(event_store, "latest_run", return_value=None):
            response = self.client.get("/api/simulation")

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.get_json()["starting"])

    def test_simulation_api_stops_polling_after_completed_run(self):
        process = Mock()
        process.poll.return_value = 0
        process.returncode = 0
        run = {"simulation_run_id": "completed-run", "status": "completed"}
        with patch.object(webapp, "_simulation_process", process), patch.object(
            webapp, "_simulation_run_id", "completed-run"
        ), patch.object(event_store, "latest_run", return_value=run), patch.object(
            event_store, "list_events", return_value=[]
        ):
            response = self.client.get("/api/simulation")
            self.assertIsNone(webapp._simulation_process)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["run"]["status"], "completed")


if __name__ == "__main__":
    unittest.main()

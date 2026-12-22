import tempfile
import unittest
from pathlib import Path
import fraudshield.history as history

class PredictionHistoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.old_path = history.DB_PATH
        history.DB_PATH = Path(self.temp.name) / "history.sqlite"

    def tearDown(self):
        history.DB_PATH = self.old_path
        self.temp.cleanup()

    def test_prediction_history_and_investigation_status(self):
        prediction_id = history.save_prediction(12.5, {
            "probability": 0.8, "threshold": 0.4, "prediction": 1,
            "model_name": "Random Forest", "model_version": "test-v1",
        }, "Manual Input")
        history.update_investigation(prediction_id, "Reviewed", "Checked by analyst")
        row = history.list_predictions()[0]
        self.assertEqual(row["prediction_id"], prediction_id)
        self.assertEqual(row["investigation_status"], "Reviewed")
        self.assertNotIn("Class", row)

    def test_prediction_review_history_is_append_only(self):
        prediction_id = history.save_prediction(12.5, {
            "probability": 0.8, "threshold": 0.4, "prediction": 1,
            "model_name": "Random Forest", "model_version": "test-v1",
        }, "Manual Input")
        history.update_investigation(prediction_id, "Reviewed", "Initial review")
        history.update_investigation(prediction_id, "False positive", "Final review")

        reviews = history.list_prediction_reviews(prediction_id)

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

    def test_update_investigation_rejects_unknown_prediction(self):
        with self.assertRaisesRegex(ValueError, "introuvable"):
            history.update_investigation("missing-id", "Reviewed")

if __name__ == "__main__":
    unittest.main()

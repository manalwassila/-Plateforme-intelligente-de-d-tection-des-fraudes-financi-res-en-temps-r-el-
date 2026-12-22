import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
from fraudshield.inference import REQUIRED_FEATURES, prediction_matches_model_version, validate_transaction
import fraudshield.inference as inference

class TransactionValidationTests(unittest.TestCase):
    def sample(self):
        return {name: 0.0 for name in REQUIRED_FEATURES} | {"Amount": 2500.0, "Time": 120.0}

    def test_keeps_expected_feature_order_and_values(self):
        clean = validate_transaction(self.sample())
        self.assertEqual(list(clean), REQUIRED_FEATURES)
        self.assertEqual(len(clean), 30)

    def test_missing_pca_value_is_rejected(self):
        values = self.sample()
        values["V28"] = None
        with self.assertRaisesRegex(ValueError, "Manquants"):
            validate_transaction(values)

    def test_extra_target_class_is_rejected(self):
        values = self.sample() | {"Class": 1}
        with self.assertRaisesRegex(ValueError, "inattendus"):
            validate_transaction(values)

    def test_negative_amount_and_nonfinite_value_are_rejected(self):
        values = self.sample() | {"Amount": -1}
        with self.assertRaisesRegex(ValueError, "positifs"):
            validate_transaction(values)
        values = self.sample() | {"V1": float("nan")}
        with self.assertRaisesRegex(ValueError, "finie"):
            validate_transaction(values)

    def test_missing_saved_model_fails_without_training(self):
        with tempfile.TemporaryDirectory() as temp:
            with patch.object(inference, "ROOT", Path(temp)):
                with self.assertRaisesRegex(FileNotFoundError, "Aucun modèle entraîné"):
                    inference.load_inference_engine()

    def test_target_columns_are_not_allowed_at_inference(self):
        values = self.sample()
        for target in ("Class", "label", "classWeight"):
            with self.subTest(target=target):
                with self.assertRaisesRegex(ValueError, "inattendus"):
                    validate_transaction(values | {target: 1.0})

    def test_cached_prediction_must_match_current_model_version(self):
        current = {"model_version": "run-current"}
        self.assertTrue(prediction_matches_model_version(current, "run-current"))
        self.assertFalse(prediction_matches_model_version(current, "run-previous"))
        self.assertFalse(prediction_matches_model_version({}, "run-current"))
        self.assertFalse(prediction_matches_model_version(current, ""))

if __name__ == "__main__":
    unittest.main()

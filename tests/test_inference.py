import unittest
from fraudshield.inference import REQUIRED_FEATURES, validate_transaction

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

if __name__ == "__main__":
    unittest.main()

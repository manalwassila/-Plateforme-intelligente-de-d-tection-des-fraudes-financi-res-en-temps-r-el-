import unittest

from fraudshield.common import spark_session
from fraudshield.modeling import (
    add_class_weights,
    choose_f1_threshold,
    feature_columns,
    stratified_train_test_split,
)


class FraudModelingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spark = spark_session()

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def test_feature_selection_excludes_target_and_training_weight(self):
        frame = self.spark.createDataFrame(
            [(0.0, 0.0, 10.0, 1.0)],
            ["Class", "label", "Amount", "classWeight"],
        )

        self.assertEqual(feature_columns(frame), ["Amount"])

    def test_split_keeps_both_classes_and_disjoint_rows(self):
        rows = [(index, 0.0) for index in range(100)]
        rows.extend((100 + index, 1.0) for index in range(20))
        frame = self.spark.createDataFrame(rows, ["transaction_id", "label"])

        train, test = stratified_train_test_split(frame)
        self.assertEqual(
            {int(row.label) for row in train.select("label").distinct().collect()},
            {0, 1},
        )
        self.assertEqual(
            {int(row.label) for row in test.select("label").distinct().collect()},
            {0, 1},
        )
        train_ids = {row.transaction_id for row in train.select("transaction_id").collect()}
        test_ids = {row.transaction_id for row in test.select("transaction_id").collect()}
        self.assertFalse(train_ids & test_ids)

    def test_split_rejects_too_few_fraud_examples(self):
        frame = self.spark.createDataFrame(
            [(index, 0.0) for index in range(5)] + [(5, 1.0)],
            ["transaction_id", "label"],
        )

        with self.assertRaisesRegex(ValueError, "au moins deux exemples de chaque classe"):
            stratified_train_test_split(frame)

    def test_class_weight_scales_the_minority_class(self):
        frame = self.spark.createDataFrame(
            [(index, 0.0) for index in range(10)]
            + [(10 + index, 1.0) for index in range(2)],
            ["transaction_id", "label"],
        )

        weighted, fraud_weight, _ = add_class_weights(frame)
        self.assertEqual(fraud_weight, 5.0)
        weights = {
            int(row.label): row.classWeight
            for row in weighted.select("label", "classWeight").distinct().collect()
        }
        self.assertEqual(weights, {0: 1.0, 1: 5.0})

    def test_threshold_is_selected_from_validation_probabilities(self):
        validation = self.spark.createDataFrame(
            [
                (1.0, [0.1, 0.9]),
                (0.0, [0.4, 0.6]),
                (1.0, [0.6, 0.4]),
                (0.0, [0.9, 0.1]),
            ],
            "label double, probability array<double>",
        )

        threshold, validation_f1 = choose_f1_threshold(validation)

        self.assertEqual(threshold, 0.9)
        self.assertAlmostEqual(validation_f1, 2 / 3)


if __name__ == "__main__":
    unittest.main()

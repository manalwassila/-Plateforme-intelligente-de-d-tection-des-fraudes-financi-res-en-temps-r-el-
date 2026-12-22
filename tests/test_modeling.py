import unittest

from fraudshield.common import spark_session
from fraudshield.modeling import (
    add_class_weights,
    choose_f1_threshold,
    feature_columns,
    held_out_test_partition,
    rolling_temporal_splits,
    stratified_train_test_split,
    temporal_train_validation_test_split,
    wilson_interval,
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

    def test_temporal_split_keeps_time_order_and_both_classes(self):
        frame = self.spark.createDataFrame(
            [
                (float(index), float(index % 10 == 0))
                for index in range(100)
            ],
            ["Time", "label"],
        )

        train, validation, test, metadata = temporal_train_validation_test_split(frame)

        self.assertLess(
            train.agg({"Time": "max"}).first()[0],
            validation.agg({"Time": "min"}).first()[0],
        )
        self.assertLess(
            validation.agg({"Time": "max"}).first()[0],
            test.agg({"Time": "min"}).first()[0],
        )
        for partition in (train, validation, test):
            self.assertEqual(
                {int(row.label) for row in partition.select("label").distinct().collect()},
                {0, 1},
            )
        self.assertEqual(metadata["time_column"], "Time")
        self.assertEqual(
            set(metadata["partition_class_counts"]),
            {"entraînement", "validation", "test"},
        )

    def test_rolling_temporal_splits_expand_training_without_time_leakage(self):
        frame = self.spark.createDataFrame(
            [
                (float(index), float(index % 10 == 0))
                for index in range(100)
            ],
            ["Time", "label"],
        )

        periods = rolling_temporal_splits(frame, folds=3, initial_train_fraction=0.4)

        self.assertEqual(len(periods), 3)
        previous_train_rows = 0
        previous_test_end = None
        for period in periods:
            train = period["training"]
            validation = period["validation"]
            test = period["test"]
            train_end = train.agg({"Time": "max"}).first()[0]
            validation_start = validation.agg({"Time": "min"}).first()[0]
            validation_end = validation.agg({"Time": "max"}).first()[0]
            test_start = test.agg({"Time": "min"}).first()[0]

            self.assertLess(train_end, validation_start)
            self.assertLess(validation_end, test_start)
            self.assertGreater(train.count(), previous_train_rows)
            if previous_test_end is not None:
                self.assertEqual(train_end, previous_test_end)
            self.assertEqual(
                {int(row.label) for row in test.select("label").distinct().collect()},
                {0, 1},
            )
            previous_train_rows = train.count()
            previous_test_end = test.agg({"Time": "max"}).first()[0]

    def test_held_out_partition_reuses_the_recorded_evaluation_split(self):
        frame = self.spark.createDataFrame(
            [
                (index, float(index), float(index % 10 == 0))
                for index in range(100)
            ],
            ["transaction_id", "Time", "label"],
        )
        _, _, temporal_test, metadata = temporal_train_validation_test_split(frame)
        temporal_replay = held_out_test_partition(frame, "temporal", metadata)
        _, stratified_test = stratified_train_test_split(frame)
        stratified_replay = held_out_test_partition(frame, "stratified", {})

        temporal_expected_ids = {
            row.transaction_id for row in temporal_test.select("transaction_id").collect()
        }
        temporal_replay_ids = {
            row.transaction_id for row in temporal_replay.select("transaction_id").collect()
        }
        stratified_expected_ids = {
            row.transaction_id for row in stratified_test.select("transaction_id").collect()
        }
        stratified_replay_ids = {
            row.transaction_id for row in stratified_replay.select("transaction_id").collect()
        }

        self.assertEqual(temporal_replay_ids, temporal_expected_ids)
        self.assertEqual(stratified_replay_ids, stratified_expected_ids)

    def test_held_out_partition_rejects_missing_temporal_cutoffs(self):
        frame = self.spark.createDataFrame(
            [(0, 0.0, 0.0), (1, 1.0, 1.0)],
            ["transaction_id", "Time", "label"],
        )

        with self.assertRaisesRegex(ValueError, "Bornes du split temporel absentes"):
            held_out_test_partition(frame, "temporal", {"time_column": "Time"})

    def test_temporal_split_rejects_partition_without_both_classes(self):
        frame = self.spark.createDataFrame(
            [
                (float(index), float(index >= 195))
                for index in range(200)
            ],
            ["Time", "label"],
        )

        with self.assertRaisesRegex(ValueError, "Split temporel invalide"):
            temporal_train_validation_test_split(frame)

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

        self.assertEqual(threshold, 0.4)
        self.assertAlmostEqual(validation_f1, 0.8)


class WilsonIntervalTests(unittest.TestCase):
    def test_interval_reflects_small_test_counts_and_stays_bounded(self):
        precision = wilson_interval(37, 41)
        recall = wilson_interval(37, 52)

        self.assertAlmostEqual(precision[0], 0.7746, places=3)
        self.assertAlmostEqual(precision[1], 0.9615, places=3)
        self.assertAlmostEqual(recall[0], 0.5774, places=3)
        self.assertAlmostEqual(recall[1], 0.8169, places=3)

    def test_interval_is_unavailable_without_observations(self):
        self.assertIsNone(wilson_interval(0, 0))

    def test_interval_rejects_inconsistent_counts(self):
        with self.assertRaisesRegex(ValueError, "entiers cohérents"):
            wilson_interval(3, 2)


if __name__ == "__main__":
    unittest.main()

"""Expanding-window temporal backtest for the currently selected model."""
import argparse
import json

from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from fraudshield.common import (
    ROOT,
    input_csv,
    new_run_id,
    sha256_file,
    spark_session,
    utc_timestamp,
)
from fraudshield.modeling import (
    add_class_weights,
    build_pipeline,
    choose_f1_threshold,
    feature_columns,
    rolling_temporal_splits,
    wilson_interval,
)
from fraudshield.silver_io import load_silver


SUPPORTED_MODELS = ("Logistic Regression", "Random Forest")
METRICS_PATH = ROOT / "data/gold/metrics.json"
OUTPUT_PATH = ROOT / "data/gold/temporal_backtest.json"
METADATA_PATH = ROOT / "data/silver/metadata.json"


def _current_selected_model(metadata):
    if not METRICS_PATH.exists():
        raise FileNotFoundError(
            "Exécutez d’abord python -m fraudshield.train pour sélectionner un modèle."
        )
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    if (
        metrics.get("silver_run_id") != metadata.get("silver_run_id")
        or metrics.get("source_sha256") != metadata.get("source_sha256")
    ):
        raise ValueError(
            "Les métriques du modèle ne correspondent pas aux données Silver actuelles. "
            "Relancez d’abord python -m fraudshield.train."
        )
    model_name = metrics.get("chosen")
    if model_name not in SUPPORTED_MODELS:
        raise ValueError("Le modèle retenu dans metrics.json est absent ou non pris en charge.")
    return model_name, metrics.get("training_run_id")


def _evaluate_period(model_name, feature_cols, train, validation, test):
    weighted_train, fraud_weight, train_counts = add_class_weights(train)
    model = build_pipeline(model_name, feature_cols).fit(weighted_train)
    threshold, validation_f1 = choose_f1_threshold(model.transform(validation))
    scored_test = model.transform(test).cache()
    try:
        classified = (
            scored_test
            .withColumn(
                "fraud_probability",
                vector_to_array("probability")[1],
            )
            .withColumn(
                "risk_prediction",
                (F.col("fraud_probability") >= F.lit(threshold)).cast("double"),
            )
        )
        counts = (
            classified
            .agg(
                F.sum(
                    F.when(
                        (F.col("label") == 1) & (F.col("risk_prediction") == 1), 1
                    ).otherwise(0)
                ).alias("tp"),
                F.sum(
                    F.when(
                        (F.col("label") == 0) & (F.col("risk_prediction") == 1), 1
                    ).otherwise(0)
                ).alias("fp"),
                F.sum(
                    F.when(
                        (F.col("label") == 1) & (F.col("risk_prediction") == 0), 1
                    ).otherwise(0)
                ).alias("fn"),
                F.sum(
                    F.when(
                        (F.col("label") == 0) & (F.col("risk_prediction") == 0), 1
                    ).otherwise(0)
                ).alias("tn"),
            )
            .first()
        )
        tp, fp, fn, tn = (int(counts[key] or 0) for key in ("tp", "fp", "fn", "tn"))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        roc_auc = BinaryClassificationEvaluator(
            labelCol="label",
            rawPredictionCol="rawPrediction",
            metricName="areaUnderROC",
        ).evaluate(scored_test)
        pr_auc = BinaryClassificationEvaluator(
            labelCol="label",
            rawPredictionCol="rawPrediction",
            metricName="areaUnderPR",
        ).evaluate(scored_test)
        return {
            "model": model_name,
            "threshold": float(threshold),
            "validation_f1": float(validation_f1),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "roc_auc": float(roc_auc),
            "pr_auc": float(pr_auc),
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "true_negatives": tn,
            "precision_ci95": wilson_interval(tp, tp + fp),
            "recall_ci95": wilson_interval(tp, tp + fn),
            "fraud_class_weight": float(fraud_weight),
            "training_class_counts": {
                str(label): int(count) for label, count in train_counts.items()
            },
        }
    finally:
        scored_test.unpersist()


def _metric_stability(periods):
    stability = {}
    for metric in ("precision", "recall", "f1", "roc_auc", "pr_auc"):
        values = [period["metrics"][metric] for period in periods]
        stability[metric] = {
            "mean": sum(values) / len(values),
            "minimum": min(values),
            "maximum": max(values),
            "spread": max(values) - min(values),
        }
    return stability


def run_backtest(folds=3, initial_train_fraction=0.4):
    source_path = input_csv()
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    if (
        metadata.get("source_file") != source_path.name
        or metadata.get("source_sha256") != sha256_file(source_path)
    ):
        raise ValueError(
            "Silver ne correspond pas à la source actuelle. "
            "Relancez python -m fraudshield.prepare."
        )
    model_name, baseline_training_run_id = _current_selected_model(metadata)

    spark = spark_session()
    frame = None
    try:
        frame = load_silver(spark).cache()
        feature_cols = feature_columns(frame)
        period_splits = rolling_temporal_splits(
            frame,
            folds=folds,
            initial_train_fraction=initial_train_fraction,
        )
        results = []
        for split in period_splits:
            period_metrics = _evaluate_period(
                model_name,
                feature_cols,
                split["training"],
                split["validation"],
                split["test"],
            )
            split_metadata = split["metadata"]
            test_counts = split_metadata["partition_class_counts"]["test"]
            results.append(
                {
                    "period": split_metadata["period"],
                    "time_column": split_metadata["time_column"],
                    "test_start_exclusive": split_metadata["test_start_exclusive"],
                    "test_end_inclusive": split_metadata["test_end_inclusive"],
                    "training_end_inclusive": split_metadata[
                        "training_end_inclusive"
                    ],
                    "validation_end_inclusive": split_metadata[
                        "validation_end_inclusive"
                    ],
                    "train_rows": split_metadata["partition_rows"]["training"],
                    "validation_rows": split_metadata["partition_rows"]["validation"],
                    "test_rows": split_metadata["partition_rows"]["test"],
                    "test_frauds": int(test_counts.get("1", 0)),
                    "test_legitimate": int(test_counts.get("0", 0)),
                    "metrics": period_metrics,
                }
            )

        payload = {
            "schema_version": 1,
            "evaluation": "expanding_window_temporal_backtest",
            "backtest_run_id": new_run_id(),
            "evaluated_at_utc": utc_timestamp(),
            "source_file": metadata["source_file"],
            "source_type": metadata["source_type"],
            "source_sha256": metadata["source_sha256"],
            "silver_run_id": metadata["silver_run_id"],
            "baseline_training_run_id": baseline_training_run_id,
            "model": model_name,
            "time_column": "Time",
            "folds": len(results),
            "initial_train_fraction": initial_train_fraction,
            "threshold_policy": (
                "Optimized for F1 on each period's validation window; never on its test window."
            ),
            "periods": results,
            "stability": _metric_stability(results),
        }
        OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = OUTPUT_PATH.with_name(OUTPUT_PATH.name + ".tmp")
        temporary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        temporary_path.replace(OUTPUT_PATH)
        return payload
    finally:
        if frame is not None:
            frame.unpersist()
        spark.stop()


def main():
    parser = argparse.ArgumentParser(
        description="Mesure la stabilité du modèle sur plusieurs périodes chronologiques."
    )
    parser.add_argument(
        "--folds",
        type=int,
        default=3,
        help="Nombre de périodes de test successives (minimum 2).",
    )
    parser.add_argument(
        "--initial-train-fraction",
        type=float,
        default=0.4,
        help="Part initiale du dataset utilisée pour le premier entraînement.",
    )
    args = parser.parse_args()
    payload = run_backtest(
        folds=args.folds,
        initial_train_fraction=args.initial_train_fraction,
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

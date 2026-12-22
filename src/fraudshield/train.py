import argparse
import json
import shutil
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F
from fraudshield.common import ROOT, new_run_id, spark_session, utc_timestamp
from fraudshield.modeling import (
    add_class_weights,
    build_pipeline,
    choose_f1_threshold,
    feature_columns,
    stratified_train_test_split,
    temporal_train_validation_test_split,
    wilson_interval,
)
from fraudshield.silver_io import load_silver

parser = argparse.ArgumentParser(description="Compare et sauvegarde les modèles FraudShield.")
parser.add_argument(
    "--split-strategy",
    choices=("temporal", "stratified"),
    default="temporal",
    help="Évaluation chronologique par défaut ; le split stratifié reste disponible pour comparaison.",
)
args = parser.parse_args()

spark = spark_session()
df = load_silver(spark).cache()
feature_cols = feature_columns(df)
if args.split_strategy == "temporal":
    fit, validation, test, split_metadata = temporal_train_validation_test_split(df)
else:
    development, test = stratified_train_test_split(df)
    fit, validation = stratified_train_test_split(development, seed=43)
    split_metadata = {
        "time_column": None,
        "time_cutoffs": None,
    }
fit = fit.cache()
validation = validation.cache()
test = test.cache()
fit, fraud_weight, train_counts = add_class_weights(fit)
test_counts = {int(row["label"]): row["count"] for row in test.groupBy("label").count().collect()}
if test_counts.get(0, 0) == 0 or test_counts.get(1, 0) == 0:
    raise ValueError("Le jeu de test doit contenir les deux classes ; ajoutez des exemples de fraude.")
validation_counts = {
    int(row["label"]): row["count"]
    for row in validation.groupBy("label").count().collect()
}
results = []
fitted_models = {}
for name in ("Logistic Regression", "Random Forest"):
    model = build_pipeline(name, feature_cols).fit(fit)
    fitted_models[name] = model
    threshold, validation_f1 = choose_f1_threshold(model.transform(validation))
    scored_test = model.transform(test)
    counts = (
        scored_test
        .select("label", "probability")
        .withColumn("fraud_probability", vector_to_array("probability")[1])
        .withColumn("prediction", (F.col("fraud_probability") >= F.lit(threshold)).cast("double"))
        .agg(
            F.sum(F.when((F.col("label") == 1) & (F.col("prediction") == 1), 1).otherwise(0)).alias("tp"),
            F.sum(F.when((F.col("label") == 0) & (F.col("prediction") == 1), 1).otherwise(0)).alias("fp"),
            F.sum(F.when((F.col("label") == 1) & (F.col("prediction") == 0), 1).otherwise(0)).alias("fn"),
            F.sum(F.when((F.col("label") == 0) & (F.col("prediction") == 0), 1).otherwise(0)).alias("tn"),
        )
        .first()
    )
    tp, fp, fn, tn = (int(counts[key] or 0) for key in ("tp", "fp", "fn", "tn"))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / (tp + fp + fn + tn) if tp + fp + fn + tn else 0.0
    roc_auc = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC").evaluate(scored_test)
    pr_auc = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderPR").evaluate(scored_test)
    score_rows = scored_test.select("label", vector_to_array("probability")[1].alias("fraud_probability")).collect()
    roc_points, pr_points = [], []
    for curve_threshold in [i / 50 for i in range(51)]:
        curve_tp = sum(float(row.label) == 1 and float(row.fraud_probability) >= curve_threshold for row in score_rows)
        curve_fp = sum(float(row.label) == 0 and float(row.fraud_probability) >= curve_threshold for row in score_rows)
        curve_fn = sum(float(row.label) == 1 and float(row.fraud_probability) < curve_threshold for row in score_rows)
        curve_tn = len(score_rows) - curve_tp - curve_fp - curve_fn
        curve_recall = curve_tp / (curve_tp + curve_fn) if curve_tp + curve_fn else 0.0
        curve_precision = curve_tp / (curve_tp + curve_fp) if curve_tp + curve_fp else 1.0
        curve_fpr = curve_fp / (curve_fp + curve_tn) if curve_fp + curve_tn else 0.0
        roc_points.append({"fpr": curve_fpr, "tpr": curve_recall})
        pr_points.append({"recall": curve_recall, "precision": curve_precision})
    results.append({
        "model": name,
        "threshold": threshold,
        "validation_f1": validation_f1,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "roc_curve": roc_points,
        "pr_curve": pr_points,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "precision_ci95": wilson_interval(tp, tp + fp),
        "recall_ci95": wilson_interval(tp, tp + fn),
    })
chosen = max(
    results,
    key=lambda result: (
        result["validation_f1"],
        result["model"] == "Logistic Regression",
    ),
)
metadata_path = ROOT / "data/silver/metadata.json"
if not metadata_path.exists():
    raise FileNotFoundError("Relancez d’abord python -m fraudshield.prepare pour créer la provenance Silver.")
metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
training_run_id = new_run_id()
model_root = ROOT / "data/gold/models"
model_path = model_root / "fraud_pipeline"
temporary_model_path = model_root / "fraud_pipeline.tmp"
backup_model_path = model_root / "fraud_pipeline.previous"
model_root.mkdir(parents=True, exist_ok=True)
if temporary_model_path.exists():
    shutil.rmtree(temporary_model_path)
try:
    fitted_models[chosen["model"]].write().save(str(temporary_model_path))
except Exception as exc:
    shutil.rmtree(temporary_model_path, ignore_errors=True)
    if "HADOOP_HOME" in str(exc) or "winutils" in str(exc).lower():
        raise RuntimeError(
            "Échec de persistance du PipelineModel via Hadoop FileSystem. Sur Windows, "
            "utilisez WSL2/Linux avec les mêmes versions Python/JDK/dépendances, ou "
            "un environnement Hadoop Windows vérifié et compatible ; aucun binaire "
            "winutils non vérifié n'est téléchargé automatiquement."
        ) from exc
    raise
mean_row = fit.select(*[F.avg(F.col(name)).alias(name) for name in feature_cols]).first()
means = {name: float(mean_row[name]) for name in feature_cols}
payload = {
    "schema_version": 2,
    "model_version": training_run_id,
    "results": results,
    "chosen": chosen["model"],
    "chosen_threshold": chosen["threshold"],
    "model_name": chosen["model"],
    "threshold": chosen["threshold"],
    "model_path": "data/gold/models/fraud_pipeline",
    "split_strategy": args.split_strategy,
    "split": {
        **split_metadata,
        "partition_rows": {
            "training": sum(train_counts.values()),
            "validation": validation.count(),
            "test": sum(test_counts.values()),
        },
        "partition_class_counts": split_metadata.get(
            "partition_class_counts",
            {
                name: {str(label): count for label, count in counts.items()}
                for name, counts in (
                    ("training", train_counts),
                    ("validation", validation_counts),
                    ("test", test_counts),
                )
            },
        ),
    },
    "train_rows": sum(train_counts.values()),
    "validation_rows": validation.count(),
    "test_rows": sum(test_counts.values()),
    "fraud_class_weight": fraud_weight,
    "feature_columns": feature_cols,
    "feature_means": means,
    "dataset_version": metadata["source_sha256"],
    "source_file": metadata["source_file"],
    "source_type": metadata["source_type"],
    "source_sha256": metadata["source_sha256"],
    "silver_run_id": metadata["silver_run_id"],
    "training_run_id": training_run_id,
    "trained_at_utc": utc_timestamp(),
}
metrics_path = ROOT / "data/gold/metrics.json"
metrics_path.parent.mkdir(parents=True, exist_ok=True)
temporary_metrics = metrics_path.with_name(metrics_path.name + ".tmp")
temporary_metrics.write_text(json.dumps(payload, indent=2), encoding="utf-8")
model_metadata_path = model_root / "model_metadata.json"
temporary_model_metadata = model_root / "model_metadata.json.tmp"
temporary_model_metadata.write_text(json.dumps(payload, indent=2), encoding="utf-8")
# Promote the new model only after its complete Spark write succeeded. Keep the old
# artifact until metadata and metrics have also been written, and roll back on error.
if backup_model_path.exists():
    shutil.rmtree(backup_model_path)
had_model = model_path.exists()
try:
    if had_model:
        model_path.replace(backup_model_path)
    temporary_model_path.replace(model_path)
    temporary_model_metadata.replace(model_metadata_path)
    temporary_metrics.replace(metrics_path)
except Exception:
    if model_path.exists():
        shutil.rmtree(model_path)
    if had_model and backup_model_path.exists():
        backup_model_path.replace(model_path)
    raise
if backup_model_path.exists():
    shutil.rmtree(backup_model_path)
print(json.dumps(payload, indent=2))
test.unpersist()
validation.unpersist()
fit.unpersist()
df.unpersist()
spark.stop()

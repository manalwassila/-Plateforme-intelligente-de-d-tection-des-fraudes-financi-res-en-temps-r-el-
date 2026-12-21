import json
from pyspark.sql import functions as F
from fraudshield.common import ROOT, new_run_id, spark_session, utc_timestamp
from fraudshield.modeling import (
    add_class_weights,
    build_pipeline,
    choose_f1_threshold,
    feature_columns,
    stratified_train_test_split,
)
from fraudshield.silver_io import load_silver

spark = spark_session()
df = load_silver(spark).cache()
feature_cols = feature_columns(df)
development, test = stratified_train_test_split(df)
fit, validation = stratified_train_test_split(development, seed=43)
fit = fit.cache()
validation = validation.cache()
test = test.cache()
fit, fraud_weight, train_counts = add_class_weights(fit)
test_counts = {int(row["label"]): row["count"] for row in test.groupBy("label").count().collect()}
if test_counts.get(0, 0) == 0 or test_counts.get(1, 0) == 0:
    raise ValueError("Le jeu de test doit contenir les deux classes ; ajoutez des exemples de fraude.")
results = []
for name in ("Logistic Regression", "Random Forest"):
    model = build_pipeline(name, feature_cols).fit(fit)
    threshold, validation_f1 = choose_f1_threshold(model.transform(validation))
    counts = (
        model.transform(test)
        .select("label", "probability")
        .withColumn("prediction", (F.col("probability")[1] >= F.lit(threshold)).cast("double"))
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
    results.append({
        "model": name,
        "threshold": threshold,
        "validation_f1": validation_f1,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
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
payload = {
    "schema_version": 1,
    "results": results,
    "chosen": chosen["model"],
    "chosen_threshold": chosen["threshold"],
    "train_rows": sum(train_counts.values()),
    "validation_rows": validation.count(),
    "test_rows": sum(test_counts.values()),
    "fraud_class_weight": fraud_weight,
    "feature_columns": feature_cols,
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
temporary_metrics.replace(metrics_path)
print(json.dumps(payload, indent=2))
test.unpersist()
validation.unpersist()
fit.unpersist()
df.unpersist()
spark.stop()

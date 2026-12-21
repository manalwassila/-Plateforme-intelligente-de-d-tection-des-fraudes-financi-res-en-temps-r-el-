import csv, json, time
from pyspark.sql import functions as F
from fraudshield.common import ROOT, new_run_id, spark_session, utc_timestamp
from fraudshield.modeling import (
    add_class_weights,
    build_pipeline,
    feature_columns,
    stratified_train_test_split,
)
from fraudshield.silver_io import load_silver

metrics_path = ROOT / "data/gold/metrics.json"
if not metrics_path.exists():
    raise FileNotFoundError("Entraînez d’abord le modèle : python -m fraudshield.train")
metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
metadata_path = ROOT / "data/silver/metadata.json"
if not metadata_path.exists():
    raise FileNotFoundError("Relancez d’abord python -m fraudshield.prepare pour créer la provenance Silver.")
metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
if (
    metrics.get("silver_run_id") != metadata.get("silver_run_id")
    or metrics.get("source_sha256") != metadata.get("source_sha256")
    or not metrics.get("training_run_id")
):
    raise ValueError(
        "Les métriques correspondent à une autre préparation Silver ; "
        "relancez python -m fraudshield.train."
    )

spark = spark_session()
df = load_silver(spark)
chosen = metrics["chosen"]
development, stream = stratified_train_test_split(df)
training, _validation = stratified_train_test_split(development, seed=43)
training, _, _ = add_class_weights(training)
model = build_pipeline(chosen, feature_columns(training)).fit(training)
stream = stream.drop("label")
if "Time" in stream.columns:
    stream = stream.orderBy("Time")
# Iterate predictions and flush each record to make the local replay observable.
threshold = float(next(result["threshold"] for result in metrics["results"] if result["model"] == chosen))
scored = (model.transform(stream.limit(100))
          .select("Amount", "probability")
          .withColumn("prediction", (F.col("probability")[1] >= threshold).cast("double"))
          .toLocalIterator())
out = ROOT / "data/gold/stream_predictions.csv"
out.parent.mkdir(parents=True, exist_ok=True)
temporary_out = out.with_name(out.name + ".tmp")
simulation_run_id = new_run_id()
simulated_at_utc = utc_timestamp()
with temporary_out.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow([
        "transaction_index",
        "amount",
        "risk_score",
        "prediction",
        "threshold",
        "silver_run_id",
        "training_run_id",
        "simulation_run_id",
        "simulated_at_utc",
    ])
    for i, row in enumerate(scored):
        risk = float(row["probability"][1])
        writer.writerow([
            i,
            f"{float(row['Amount']):.2f}",
            f"{risk:.6f}",
            int(row["prediction"]),
            f"{threshold:.2f}",
            metadata["silver_run_id"],
            metrics["training_run_id"],
            simulation_run_id,
            simulated_at_utc,
        ])
        f.flush()
        print(f"Transaction {i + 1} : risque={risk:.3f}")
        time.sleep(0.05)
temporary_out.replace(out)
spark.stop()

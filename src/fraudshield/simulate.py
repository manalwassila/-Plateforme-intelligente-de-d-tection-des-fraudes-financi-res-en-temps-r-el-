import argparse, csv, json, time
from pyspark.sql import functions as F
from pyspark.ml.functions import vector_to_array
from fraudshield.common import ROOT, new_run_id, spark_session, utc_timestamp
from fraudshield.modeling import stratified_train_test_split
from fraudshield.inference import load_inference_engine
from fraudshield.silver_io import load_silver

parser = argparse.ArgumentParser(description="Rejeu local simulé de transactions")
parser.add_argument("--limit", type=int, default=100, help="Nombre maximal de lignes du test à rejouer")
parser.add_argument("--interval", type=float, default=0.05, help="Pause entre deux événements, en secondes")
args = parser.parse_args()
if args.limit < 1 or args.interval < 0:
    raise ValueError("--limit doit être positif et --interval nul ou positif.")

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
engine = load_inference_engine(spark)
if engine.metadata.get("training_run_id") != metrics.get("training_run_id"):
    raise ValueError("Artefact modèle et métriques désynchronisés ; relancez train.")
_development, stream = stratified_train_test_split(df)
stream = stream.drop("label")
if "Time" in stream.columns:
    stream = stream.orderBy("Time")
# Iterate predictions and flush each record to make the local replay observable.
threshold = float(engine.metadata["chosen_threshold"])
scored = (engine.model.transform(stream.limit(args.limit))
          .select("Time", "Amount", "probability")
          .withColumn("fraud_probability", vector_to_array("probability")[1])
          .withColumn("prediction", (F.col("fraud_probability") >= threshold).cast("double"))
          .toLocalIterator())
out = ROOT / "data/gold/stream_predictions.csv"
out.parent.mkdir(parents=True, exist_ok=True)
temporary_out = out.with_name("stream_predictions.live.csv")
simulation_run_id = new_run_id()
simulated_at_utc = utc_timestamp()
with temporary_out.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow([
        "transaction_index",
        "time",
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
        risk = float(row["fraud_probability"])
        writer.writerow([
            i,
            float(row["Time"]),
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
        if args.interval:
            time.sleep(args.interval)
temporary_out.replace(out)
spark.stop()

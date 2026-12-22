import argparse
import csv
import json
import math
import time

from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from fraudshield import event_store
from fraudshield.common import ROOT, new_run_id, spark_session, utc_timestamp
from fraudshield.inference import load_inference_engine
from fraudshield.modeling import held_out_test_partition
from fraudshield.silver_io import load_silver

parser = argparse.ArgumentParser(description="Rejeu local simulé de transactions")
parser.add_argument("--limit", type=int, default=100, help="Nombre maximal de lignes du test à rejouer")
parser.add_argument("--interval", type=float, default=0.05, help="Pause entre deux événements, en secondes")
parser.add_argument("--simulation-run-id", help="Identifiant facultatif fourni par le dashboard")
args = parser.parse_args()
if args.limit < 1 or not math.isfinite(args.interval) or args.interval < 0:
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
simulation_run_id = args.simulation_run_id or new_run_id()
out = ROOT / "data/gold/stream_predictions.csv"
out.parent.mkdir(parents=True, exist_ok=True)
temporary_out = out.with_name("stream_predictions.live.csv")


def mark_run_failed(error):
    try:
        event_store.fail_run(simulation_run_id, error)
    except Exception as status_error:
        error.add_note(f"Impossible d’enregistrer l’échec du run : {status_error}")
    if temporary_out.exists():
        try:
            temporary_out.unlink()
        except OSError as cleanup_error:
            error.add_note(f"Impossible de supprimer le CSV temporaire : {cleanup_error}")


try:
    df = load_silver(spark)
    engine = load_inference_engine(spark)
    if (
        engine.metadata.get("training_run_id") != metrics.get("training_run_id")
        or engine.metadata.get("silver_run_id") != metadata.get("silver_run_id")
        or engine.metadata.get("source_sha256") != metadata.get("source_sha256")
    ):
        raise ValueError("Artefact modèle et métriques désynchronisés ; relancez train.")
    stream = held_out_test_partition(
        df,
        metrics.get("split_strategy"),
        metrics.get("split"),
    )
    expected_test_rows = metrics.get("test_rows")
    if not isinstance(expected_test_rows, int) or stream.count() != expected_test_rows:
        raise ValueError(
            "La partition de rejeu ne correspond pas au jeu de test des métriques ; "
            "relancez train."
        )
    stream = stream.drop("label")
    if "Time" in stream.columns:
        stream = stream.orderBy("Time")
    threshold = float(engine.metadata["chosen_threshold"])
    scored = (engine.model.transform(stream.limit(args.limit))
              .select("Time", "Amount", "probability")
              .withColumn("fraud_probability", vector_to_array("probability")[1])
              .withColumn("prediction", (F.col("fraud_probability") >= threshold).cast("double"))
              .toLocalIterator())
    event_store.start_run(
        simulation_run_id,
        metadata["silver_run_id"],
        metrics["training_run_id"],
        args.limit,
        args.interval,
    )
    simulated_at_utc = utc_timestamp()
    processed_count = 0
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
            amount = float(row["Amount"])
            transaction_time = float(row["Time"])
            prediction = int(row["prediction"])
            event_store.record_event(
                simulation_run_id,
                i,
                transaction_time,
                amount,
                risk,
                prediction,
                threshold,
            )
            writer.writerow([
                i,
                transaction_time,
                f"{amount:.2f}",
                f"{risk:.6f}",
                prediction,
                f"{threshold:.2f}",
                metadata["silver_run_id"],
                metrics["training_run_id"],
                simulation_run_id,
                simulated_at_utc,
            ])
            f.flush()
            processed_count += 1
            print(f"Transaction {i + 1} : risque={risk:.3f}")
            if args.interval:
                time.sleep(args.interval)
    temporary_out.replace(out)
    event_store.complete_run(simulation_run_id)
    print(f"Simulation terminée : {processed_count} événements persistés ({simulation_run_id}).")
except KeyboardInterrupt as exc:
    mark_run_failed(exc)
    raise
except Exception as exc:
    mark_run_failed(exc)
    raise
finally:
    spark.stop()

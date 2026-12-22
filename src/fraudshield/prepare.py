import csv
import json
from pyspark.sql import functions as F
from fraudshield.common import (
    ROOT,
    input_csv,
    new_run_id,
    sha256_file,
    spark_session,
    utc_timestamp,
)

spark = spark_session()
source = input_csv()
source_sha256 = sha256_file(source)
silver_run_id = new_run_id()
df = spark.read.option("header", True).option("inferSchema", True).csv(str(source))
expected_features = ["Time", "Amount", *[f"V{i}" for i in range(1, 29)]]
missing_columns = [name for name in expected_features + ["Class"] if name not in df.columns]
if missing_columns:
    raise ValueError(f"Schéma dataset invalide : colonnes absentes {missing_columns}")
features = expected_features
extra_columns = [name for name in df.columns if name not in features + ["Class"]]
if extra_columns:
    raise ValueError(f"Colonnes inattendues dans le dataset : {extra_columns}")
source_rows = df.count()
duplicate_rows = source_rows - df.dropDuplicates().count()
missing_rows = df.filter(F.greatest(*[F.col(name).isNull().cast("int") for name in features + ["Class"]]) == 1).count()
df = df.dropDuplicates()
# Keep Class only as the label so it cannot leak into the model features.
df = df.select(
    *[F.col(name).cast("double").alias(name) for name in features],
    F.col("Class").cast("double").alias("label"),
)
valid_values = F.lit(True)
for name in features + ["label"]:
    value = F.col(name)
    valid_values = valid_values & (
        value.isNotNull()
        & ~F.isnan(value)
        & (F.abs(value) < F.lit(float("inf")))
    )
df = df.filter(valid_values)
df = df.filter(F.col("label").isin(0.0, 1.0))
class_distribution = {str(int(row["label"])): int(row["count"]) for row in df.groupBy("label").count().collect()}

if df.limit(1).count() == 0:
    raise ValueError("Aucune ligne valide : vérifiez les colonnes numériques et Class (0 ou 1).")

output = ROOT / "data/silver/transactions.csv"
output.parent.mkdir(parents=True, exist_ok=True)
temporary_output = output.with_name(output.name + ".tmp")
# Writing with Python avoids Hadoop's native Windows filesystem calls.
rows = df.select(*features, "label").toLocalIterator()
with temporary_output.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(features + ["label"])
    count = 0
    for row in rows:
        writer.writerow(list(row))
        count += 1
metadata = {
    "source_file": source.name,
    "source_type": "synthetic_demo" if source.name == "demo_transactions.csv" else "public_dataset",
    "source_sha256": source_sha256,
    "silver_run_id": silver_run_id,
    "prepared_at_utc": utc_timestamp(),
    "row_count": count,
    "feature_count": len(features),
    "feature_columns": features,
    "source_rows": source_rows,
    "duplicate_rows_removed": duplicate_rows,
    "rows_with_missing_values": missing_rows,
    "class_distribution": class_distribution,
    "silver_sha256": sha256_file(temporary_output),
}
temporary_metadata = output.parent / "metadata.json.tmp"
temporary_metadata.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
temporary_output.replace(output)
temporary_metadata.replace(output.parent / "metadata.json")
print(f"Silver prêt : {count} lignes, {len(features)} variables ({output.name})")
spark.stop()

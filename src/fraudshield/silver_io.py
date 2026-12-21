import csv
import json
from pyspark.sql.types import StructType, StructField, DoubleType
from fraudshield.common import ROOT, sha256_file

def load_silver(spark):
    path = ROOT / "data/silver/transactions.csv"
    if not path.exists():
        raise FileNotFoundError("Exécutez d’abord python -m fraudshield.prepare")
    metadata_path = path.with_name("metadata.json")
    if not metadata_path.exists():
        raise FileNotFoundError(
            "La provenance Silver est absente ou ancienne ; relancez python -m fraudshield.prepare."
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("silver_sha256") != sha256_file(path):
        raise ValueError(
            "Le CSV Silver ne correspond pas à ses métadonnées ; relancez python -m fraudshield.prepare."
        )
    with path.open(newline="", encoding="utf-8") as f:
        names = next(csv.reader(f), None)
    if not names or "label" not in names:
        raise ValueError(f"Le fichier Silver est vide ou ne contient pas la cible label : {path}")
    expected_names = metadata.get("feature_columns", []) + ["label"]
    if names != expected_names:
        raise ValueError(
            "Les colonnes Silver ne correspondent pas aux métadonnées ; relancez python -m fraudshield.prepare."
        )
    schema = StructType([StructField(name, DoubleType(), True) for name in names])
    return spark.read.option("header", True).schema(schema).csv(str(path))

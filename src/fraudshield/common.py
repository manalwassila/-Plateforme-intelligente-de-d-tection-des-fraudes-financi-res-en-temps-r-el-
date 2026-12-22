"""Small local PySpark and run-metadata helpers for FraudShield."""
import hashlib
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

from pyspark.sql import SparkSession

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)


def spark_session():
    builder = (
        SparkSession.builder.master("local[2]")
        .appName("FraudShield")
        .config("spark.sql.shuffle.partitions", "2")
    )
    if os.name == "nt":
        # RawLocalFileSystem avoids Windows NativeIO ACL checks for local CSV reads.
        # On Linux, keep Hadoop's default LocalFileSystem: Spark ML metadata loading
        # expects that implementation and fails with a RawLocalFileSystem cast.
        builder = (
            builder
            .config("spark.hadoop.hadoop.native.lib", "false")
            .config("spark.hadoop.fs.file.impl", "org.apache.hadoop.fs.RawLocalFileSystem")
            .config(
                "spark.hadoop.fs.AbstractFileSystem.file.impl",
                "org.apache.hadoop.fs.local.LocalFs",
            )
        )
    return builder.getOrCreate()


def input_csv():
    real = ROOT / "data/bronze/creditcard.csv"
    demo = ROOT / "data/bronze/demo_transactions.csv"
    if real.exists():
        return real
    if demo.exists():
        return demo
    raise FileNotFoundError("Placez creditcard.csv dans data/bronze ou lancez scripts/generate_demo.py")


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def new_run_id():
    return uuid.uuid4().hex


def utc_timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")

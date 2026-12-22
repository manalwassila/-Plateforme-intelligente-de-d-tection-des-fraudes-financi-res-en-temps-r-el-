import json
import os
import platform
import tempfile
import unittest
from pathlib import Path

from pyspark.ml import PipelineModel
from fraudshield.common import spark_session
from fraudshield.inference import REQUIRED_FEATURES
from fraudshield.modeling import add_class_weights, build_pipeline


class ModelPersistenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spark = spark_session()

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    @unittest.skipUnless(
        platform.system() != "Windows" or os.environ.get("HADOOP_HOME"),
        "Spark PipelineModel persistence on Windows requires a verified Hadoop 3.3.4 winutils setup; use WSL2/Linux.",
    )
    def test_pipeline_save_metadata_reload_and_score(self):
        rows = []
        for label in (0.0, 1.0):
            for index in range(24):
                values = [float(index + (100 if label else 0)), float(index % 5)] + [0.0] * 28
                rows.append(tuple(values + [label]))
        frame = self.spark.createDataFrame(rows, REQUIRED_FEATURES + ["label"])
        weighted, _, _ = add_class_weights(frame)
        model = build_pipeline("Logistic Regression", REQUIRED_FEATURES).fit(weighted)

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model_path = root / "fraud_pipeline"
            model.write().save(str(model_path))
            metadata = {
                "schema_version": 2,
                "training_run_id": "test-run",
                "silver_run_id": "silver-run",
                "source_sha256": "test-hash",
                "model_name": "Logistic Regression",
                "threshold": 0.5,
                "feature_columns": REQUIRED_FEATURES,
                "trained_at_utc": "2026-01-01T00:00:00Z",
                "model_path": str(model_path),
            }
            metadata_path = root / "model_metadata.json"
            metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
            spark_metadata_path = model_path / "metadata"
            self.assertTrue(spark_metadata_path.is_dir())
            self.assertTrue(any(spark_metadata_path.glob("part-*")))
            self.assertTrue(metadata_path.is_file())
            loaded = PipelineModel.load(str(model_path))
            prediction = loaded.transform(frame.drop("label", "classWeight")).select("probability").first()
            self.assertEqual(len(prediction.probability), 2)
            self.assertNotIn("label", metadata["feature_columns"])
            self.assertNotIn("Class", metadata["feature_columns"])
            self.assertNotIn("classWeight", metadata["feature_columns"])


if __name__ == "__main__":
    unittest.main()

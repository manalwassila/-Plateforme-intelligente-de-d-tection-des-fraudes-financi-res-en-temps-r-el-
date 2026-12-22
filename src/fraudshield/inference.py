"""Persisted Spark model inference helpers for FraudShield."""
import json
import math
from pyspark.ml import PipelineModel
from pyspark.sql import Row
from pyspark.sql.types import StructType, StructField, DoubleType
from fraudshield.common import ROOT, input_csv, sha256_file, spark_session
from fraudshield.silver_io import load_silver

MODEL_ARTIFACT_VERSION = 2
REQUIRED_FEATURES = ["Time", "Amount", *[f"V{i}" for i in range(1, 29)]]

class InferenceEngine:
    def __init__(self, spark, model, metadata):
        self.spark, self.model, self.metadata = spark, model, metadata
        self.features = metadata["feature_columns"]


def prediction_matches_model_version(result, model_version):
    """Return whether a cached prediction belongs to the current saved model."""
    return (
        isinstance(result, dict)
        and isinstance(model_version, str)
        and bool(model_version)
        and result.get("model_version") == model_version
    )


def load_inference_engine(spark=None):
    metadata_path = ROOT / "data/gold/models/model_metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError("Aucun modèle entraîné. Lancez python -m fraudshield.train.")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("schema_version") != MODEL_ARTIFACT_VERSION:
        raise ValueError("Version des métadonnées incompatible ; réentraînez le modèle.")
    if metadata.get("feature_columns") != REQUIRED_FEATURES:
        raise ValueError("Schéma de caractéristiques incompatible avec les 30 variables attendues.")
    threshold = float(metadata.get("threshold", metadata.get("chosen_threshold", -1)))
    if not 0 < threshold < 1:
        raise ValueError("Seuil du modèle absent ou invalide.")
    model_name = metadata.get("model_name", metadata.get("chosen"))
    if model_name not in ("Logistic Regression", "Random Forest"):
        raise ValueError("Nom de modèle inconnu dans les métadonnées.")
    if not metadata.get("model_version") or metadata.get("model_version") != metadata.get("training_run_id"):
        raise ValueError("Version du modèle absente ou incohérente avec le run d’entraînement.")
    for key in ("training_run_id", "silver_run_id", "source_sha256", "model_path", "trained_at_utc"):
        if not metadata.get(key):
            raise ValueError(f"Métadonnée obligatoire absente : {key}.")
    metrics_path = ROOT / "data/gold/metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError("Métriques du dernier entraînement absentes ; relancez train.")
    try:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Métriques Gold invalides : {exc}") from exc
    if any(metadata.get(key) != metrics.get(key) for key in ("training_run_id", "silver_run_id", "source_sha256")):
        raise ValueError("Le modèle ne correspond pas au dernier entraînement enregistré ; relancez train.")
    if set(metadata.get("feature_means", {})) != set(REQUIRED_FEATURES):
        raise ValueError("Référence des variables d’explication incomplète ; réentraînez le modèle.")
    silver_path = ROOT / "data/silver/metadata.json"
    if not silver_path.exists():
        raise FileNotFoundError("Métadonnées Silver absentes ; relancez prepare.")
    silver = json.loads(silver_path.read_text(encoding="utf-8"))
    if metadata.get("silver_run_id") != silver.get("silver_run_id") or metadata.get("dataset_version") != silver.get("source_sha256"):
        raise ValueError("Le modèle ne correspond pas aux données Silver courantes ; relancez train.")
    current_source = input_csv()
    if sha256_file(current_source) != metadata.get("source_sha256"):
        raise ValueError("Le CSV source a changé depuis la préparation ; relancez prepare puis train.")
    spark = spark or spark_session()
    current_silver_frame = load_silver(spark)
    if current_silver_frame.columns != REQUIRED_FEATURES + ["label"]:
        raise ValueError("Schéma Silver invalide : 30 variables et label sont attendus.")
    model_path = (ROOT / metadata["model_path"]).resolve()
    if ROOT.resolve() not in model_path.parents:
        raise ValueError("Chemin de l’artefact modèle hors du projet.")
    if not model_path.exists():
        raise FileNotFoundError(f"Artefact Spark absent : {model_path}")
    try:
        model = PipelineModel.load(str(model_path))
    except Exception as exc:
        raise RuntimeError(f"Impossible de recharger le PipelineModel sauvegardé : {exc}") from exc
    return InferenceEngine(spark, model, metadata)


def validate_transaction(values, feature_columns=REQUIRED_FEATURES):
    if not isinstance(values, dict):
        raise ValueError("La transaction doit être un dictionnaire de variables numériques.")
    missing = [name for name in feature_columns if name not in values or values[name] is None]
    extra = [name for name in values if name not in feature_columns]
    if missing or extra:
        raise ValueError(f"Schéma invalide. Manquants : {missing}; inattendus : {extra}.")
    clean = {}
    for name in feature_columns:
        try:
            number = float(values[name])
        except (TypeError, ValueError):
            raise ValueError(f"{name} doit être un nombre.") from None
        if not math.isfinite(number):
            raise ValueError(f"{name} doit être une valeur finie.")
        clean[name] = number
    if clean["Time"] < 0 or clean["Amount"] < 0:
        raise ValueError("Time et Amount doivent être positifs ou nuls.")
    return clean


def prepare_transaction(spark, values, feature_columns=REQUIRED_FEATURES):
    clean = validate_transaction(values, feature_columns)
    schema = StructType([StructField(name, DoubleType(), False) for name in feature_columns])
    return spark.createDataFrame([Row(**clean)], schema=schema)


def predict_transaction(engine, values):
    clean = validate_transaction(values, engine.features)
    row = engine.model.transform(prepare_transaction(engine.spark, clean, engine.features)).select("probability").first()
    probability, threshold = float(row["probability"][1]), float(engine.metadata["chosen_threshold"])
    return {
        "probability": probability,
        "threshold": threshold,
        "prediction": int(probability >= threshold),
        "model_name": engine.metadata.get("model_name", engine.metadata.get("chosen")),
        "model_version": engine.metadata["model_version"],
        "risk_level": "high" if probability >= max(threshold, 0.75) else ("attention" if probability >= threshold * 0.7 else "normal"),
    }


def get_model_explanation(engine, values, top_n=8):
    """Return global model importance and local one-feature-to-mean sensitivity.

    Local sensitivity is an explanation aid, not causal attribution. PCA features have
    no asserted business interpretation.
    """
    clean = validate_transaction(values, engine.features)
    classifier = engine.model.stages[-1]
    if engine.metadata["chosen"] == "Random Forest":
        scores, method = list(classifier.featureImportances), "Random Forest feature importance"
    else:
        scores, method = [abs(float(x)) for x in classifier.coefficients], "Absolute Logistic Regression coefficient on standardized features"
    base = predict_transaction(engine, clean)["probability"]
    changed_rows = []
    for feature in engine.features:
        changed = dict(clean)
        changed[feature] = float(engine.metadata["feature_means"][feature])
        changed_rows.append(changed)
    schema = StructType([StructField(name, DoubleType(), False) for name in engine.features])
    counterfactuals = engine.spark.createDataFrame([Row(**row) for row in changed_rows], schema)
    probabilities = [float(row["probability"][1]) for row in engine.model.transform(counterfactuals).select("probability").collect()]
    local = [
        {"feature": feature, "probability_change_vs_mean": base - probability}
        for feature, probability in zip(engine.features, probabilities)
    ]
    return {
        "global_method": method,
        "global_importance": sorted([{"feature": n, "importance": float(s)} for n, s in zip(engine.features, scores)], key=lambda x: x["importance"], reverse=True)[:top_n],
        "local_sensitivity": sorted(local, key=lambda x: abs(x["probability_change_vs_mean"]), reverse=True)[:top_n],
        "note": "V1–V28 sont des composantes PCA anonymisées, sans interprétation métier affirmée.",
    }

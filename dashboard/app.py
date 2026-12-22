"""Flask web interface and local JSON API for FraudShield."""
import hashlib
import csv
import io
import json
import math
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, render_template, request, send_file

ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from fraudshield import event_store  # noqa: E402
from fraudshield.common import input_csv, new_run_id  # noqa: E402
from fraudshield.history import (  # noqa: E402
    INVESTIGATION_STATUSES,
    list_prediction_reviews,
    list_predictions,
    save_prediction,
    update_investigation,
)
from fraudshield.inference import (  # noqa: E402
    REQUIRED_FEATURES,
    get_model_explanation,
    load_inference_engine,
    predict_transaction,
    validate_transaction,
)
from fraudshield.modeling import wilson_interval  # noqa: E402

app = Flask(__name__, template_folder="templates", static_folder="static")
app.json.sort_keys = False

METADATA_PATH = ROOT / "data/silver/metadata.json"
SILVER_PATH = ROOT / "data/silver/transactions.csv"
METRICS_PATH = ROOT / "data/gold/metrics.json"
BACKTEST_PATH = ROOT / "data/gold/temporal_backtest.json"
PREDICTIONS_PATH = ROOT / "data/gold/stream_predictions.csv"
SIMULATION_LOG_PATH = ROOT / "data/gold/simulation.log"

_simulation_process = None
_simulation_run_id = None


@lru_cache(maxsize=16)
def _file_sha256(path, modified_ns, file_size):
    source_path = Path(path)
    if not source_path.exists():
        return ""
    stat = source_path.stat()
    if stat.st_mtime_ns != modified_ns or stat.st_size != file_size:
        return ""
    digest = hashlib.sha256()
    with source_path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256(path):
    try:
        stat = path.stat()
    except OSError:
        return ""
    return _file_sha256(str(path), stat.st_mtime_ns, stat.st_size)


def _read_json(path):
    if not path.exists():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        app.logger.exception("Unable to read JSON artifact %s", path)
        return None
    return value if isinstance(value, dict) else None


def _current_state():
    silver = _read_json(METADATA_PATH)
    metrics = _read_json(METRICS_PATH)
    try:
        source = input_csv()
    except FileNotFoundError:
        source = None

    silver_current = bool(
        silver
        and source
        and SILVER_PATH.exists()
        and silver.get("source_file") == source.name
        and silver.get("source_sha256") == _sha256(source)
        and silver.get("silver_sha256") == _sha256(SILVER_PATH)
    )
    metrics_current = bool(
        metrics
        and silver
        and silver_current
        and metrics.get("silver_run_id") == silver.get("silver_run_id")
        and metrics.get("source_sha256") == silver.get("source_sha256")
    )
    return silver, metrics, silver_current, metrics_current


def _metric_result(result):
    fields = (
        "model",
        "threshold",
        "validation_f1",
        "precision",
        "recall",
        "f1",
        "accuracy",
        "roc_auc",
        "pr_auc",
        "true_positives",
        "false_positives",
        "false_negatives",
        "true_negatives",
    )
    metric = {name: result.get(name) for name in fields}
    tp = int(result.get("true_positives") or 0)
    fp = int(result.get("false_positives") or 0)
    fn = int(result.get("false_negatives") or 0)
    metric["precision_ci95"] = wilson_interval(tp, tp + fp)
    metric["recall_ci95"] = wilson_interval(tp, tp + fn)
    return metric


def _overview_simulation(metrics, metrics_current):
    if not PREDICTIONS_PATH.exists() or not metrics_current or not metrics:
        return None
    try:
        frame = pd.read_csv(PREDICTIONS_PATH)
    except (OSError, ValueError, pd.errors.ParserError):
        app.logger.exception("Unable to read simulation export")
        return {"current": False, "error": "Le fichier d’export du rejeu est illisible."}

    required = {
        "transaction_index",
        "amount",
        "risk_score",
        "prediction",
        "silver_run_id",
        "training_run_id",
        "simulation_run_id",
        "simulated_at_utc",
    }
    if not required.issubset(frame.columns) or frame.empty:
        return {"current": False, "error": "Le fichier du rejeu est vide ou incomplet."}
    current = bool(
        frame["silver_run_id"].notna().all()
        and frame["training_run_id"].notna().all()
        and frame["simulation_run_id"].notna().all()
        and frame["silver_run_id"].eq(metrics.get("silver_run_id")).all()
        and frame["training_run_id"].eq(metrics.get("training_run_id")).all()
        and frame["simulation_run_id"].nunique() == 1
    )
    numeric = frame[["transaction_index", "amount", "risk_score", "prediction"]].apply(
        pd.to_numeric, errors="coerce"
    )
    current = bool(
        current
        and numeric.notna().all().all()
        and numeric["prediction"].isin([0, 1]).all()
        and numeric["risk_score"].between(0, 1).all()
    )
    if not current:
        return {"current": False, "error": "Le rejeu ne correspond pas au dernier modèle."}

    frame[["transaction_index", "amount", "risk_score", "prediction"]] = numeric
    alerts = frame[frame["prediction"] == 1]
    top = frame.nlargest(min(10, len(frame)), "risk_score")
    return {
        "current": True,
        "count": int(len(frame)),
        "alert_count": int(len(alerts)),
        "alert_rate": float(len(alerts) / len(frame)),
        "flagged_amount": float(alerts["amount"].sum()),
        "simulation_run_id": str(frame["simulation_run_id"].iloc[0]),
        "simulated_at_utc": str(frame["simulated_at_utc"].iloc[0]),
        "risk_bands": [
            {"label": label, "count": int(count)}
            for label, count in zip(
                ["0–10%", "10–25%", "25–50%", "50–75%", "75–100%"],
                pd.cut(
                    frame["risk_score"],
                    bins=[0, 0.1, 0.25, 0.5, 0.75, 1.0],
                    labels=False,
                    include_lowest=True,
                )
                .value_counts(sort=False)
                .reindex(range(5), fill_value=0)
                .tolist(),
            )
        ],
        "top_risk": [
            {
                "transaction_index": int(row.transaction_index),
                "amount": float(row.amount),
                "risk_score": float(row.risk_score),
                "prediction": int(row.prediction),
            }
            for row in top.itertuples(index=False)
        ],
    }


def _overview_backtest(silver, silver_current):
    backtest = _read_json(BACKTEST_PATH)
    if backtest is None:
        return None
    if (
        not silver_current
        or backtest.get("silver_run_id") != silver.get("silver_run_id")
        or backtest.get("source_sha256") != silver.get("source_sha256")
    ):
        return {
            "current": False,
            "error": (
                "L’évaluation multi-périodes ne correspond plus aux données Silver. "
                "Relancez python -m fraudshield.backtest."
            ),
        }
    return {**backtest, "current": True}


def _overview_payload():
    silver, metrics, silver_current, metrics_current = _current_state()
    warnings = []
    if not silver_current:
        warnings.append(
            "Les données Silver ne correspondent pas à la source actuelle. "
            "Relancez la préparation puis l’entraînement."
        )
    elif silver.get("source_type") == "synthetic_demo":
        warnings.append(
            "Mesures issues du jeu synthétique de démonstration; elles ne sont pas réalistes."
        )
    if metrics and not metrics_current:
        warnings.append("Les métriques correspondent à une ancienne préparation.")
    if silver and silver_current:
        source = {
            "name": silver.get("source_file"),
            "type": silver.get("source_type"),
            "rows": int(silver.get("row_count", 0)),
            "features": int(silver.get("feature_count", 0)),
            "silver_run_id": silver.get("silver_run_id"),
        }
    else:
        source = None

    model_metrics = None
    if metrics and metrics_current:
        chosen = next(
            (item for item in metrics.get("results", []) if item.get("model") == metrics.get("chosen")),
            None,
        )
        if chosen:
            model_metrics = {
                "chosen": metrics.get("chosen"),
                "threshold": metrics.get("chosen_threshold", chosen.get("threshold")),
                "train_rows": metrics.get("train_rows"),
                "validation_rows": metrics.get("validation_rows"),
                "test_rows": metrics.get("test_rows"),
                "training_run_id": metrics.get("training_run_id"),
                "trained_at_utc": metrics.get("trained_at_utc"),
                "source_type": metrics.get("source_type"),
                "fraud_class_weight": metrics.get("fraud_class_weight"),
                "results": [_metric_result(item) for item in metrics.get("results", [])],
                "chosen_result": _metric_result(chosen),
                "fraud_count": int(chosen.get("true_positives", 0))
                + int(chosen.get("false_negatives", 0)),
            }

    return {
        "source": source,
        "silver_current": silver_current,
        "metrics_current": metrics_current,
        "warnings": warnings,
        "metrics": model_metrics,
        "simulation": _overview_simulation(metrics, metrics_current),
        "temporal_backtest": _overview_backtest(silver, silver_current),
    }


def _payload():
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else None


def _status_error(message, status=400):
    return jsonify({"error": message}), status


@app.get("/")
def home():
    return render_template("index.html")


@app.get("/api/health")
def health():
    return jsonify({"status": "ok", "service": "FraudShield local web app"})


@app.get("/api/overview")
def overview():
    return jsonify(_overview_payload())


@app.get("/api/samples")
def samples():
    if not SILVER_PATH.exists():
        return _status_error(
            "Silver est absent. Lancez python -m fraudshield.prepare.", 404
        )
    try:
        limit = min(500, max(1, int(request.args.get("limit", 200))))
        frame = pd.read_csv(SILVER_PATH, usecols=REQUIRED_FEATURES, nrows=limit)
    except (TypeError, ValueError, OSError, pd.errors.ParserError) as exc:
        app.logger.exception("Unable to read Silver samples")
        return _status_error(f"Échantillons Silver indisponibles : {exc}", 500)
    records = [
        {"index": int(index), "values": {name: float(row[name]) for name in REQUIRED_FEATURES}}
        for index, row in frame.iterrows()
    ]
    silver = _read_json(METADATA_PATH) or {}
    return jsonify(
        {
            "rows": records,
            "source_file": silver.get("source_file"),
            "source_type": silver.get("source_type"),
        }
    )


@app.post("/api/infer")
def infer():
    data = _payload()
    if data is None:
        return _status_error("Envoyez un objet JSON valide.")
    mode = data.get("mode")
    values = data.get("values")
    if mode not in ("Dataset Sample", "Manual Input"):
        return _status_error("Mode d’entrée inconnu.")
    try:
        clean = validate_transaction(values)
    except ValueError as exc:
        return _status_error(str(exc))
    try:
        engine = load_inference_engine()
        result = predict_transaction(engine, clean)
        explanation = get_model_explanation(engine, clean)
        prediction_id = save_prediction(clean["Amount"], result, mode)
    except (FileNotFoundError, ValueError) as exc:
        return _status_error(str(exc), 409)
    except Exception as exc:
        app.logger.exception("Individual inference failed")
        return _status_error(f"Analyse impossible : {exc}", 500)
    return jsonify(
        {
            "prediction_id": prediction_id,
            "result": result,
            "explanation": explanation,
            "amount": clean["Amount"],
        }
    )


@app.get("/api/predictions")
def predictions():
    rows = list_predictions(limit=5000)
    query = request.args.get("q", "").strip().casefold()
    status = request.args.get("status", "All")
    predicted = request.args.get("predicted", "All")
    try:
        minimum = float(request.args.get("minimum", 0))
    except ValueError:
        return _status_error("Le seuil minimal doit être numérique.")
    if not math.isfinite(minimum) or not 0 <= minimum <= 1:
        return _status_error("Le seuil minimal doit être compris entre 0 et 1.")
    if status != "All" and status not in INVESTIGATION_STATUSES:
        return _status_error("Statut d’investigation inconnu.")
    if predicted not in ("All", "Suspicious", "Normal"):
        return _status_error("Filtre de prédiction inconnu.")
    rows = [
        row
        for row in rows
        if query in row["prediction_id"].casefold()
        and (status == "All" or row["investigation_status"] == status)
        and (predicted == "All" or row["prediction"] == (1 if predicted == "Suspicious" else 0))
        and float(row["probability"]) >= minimum
    ]
    if request.args.get("order") == "oldest":
        rows.reverse()
    return jsonify({"rows": rows})


@app.post("/api/predictions/<prediction_id>/review")
def review_prediction(prediction_id):
    data = _payload()
    if data is None:
        return _status_error("Envoyez un objet JSON valide.")
    status = data.get("status")
    notes = data.get("notes", "")
    if not isinstance(notes, str) or len(notes) > 4000:
        return _status_error("La note doit être du texte de 4 000 caractères maximum.")
    try:
        update_investigation(prediction_id, status, notes)
    except ValueError as exc:
        return _status_error(str(exc))
    return jsonify({"reviews": list_prediction_reviews(prediction_id)})


@app.get("/api/predictions/<prediction_id>/reviews")
def prediction_reviews(prediction_id):
    return jsonify({"reviews": list_prediction_reviews(prediction_id)})


@app.get("/api/alerts")
def alerts():
    stream_rows = event_store.list_alerts(limit=5000)
    prediction_rows = [
        row for row in list_predictions(limit=5000) if row["prediction"] == 1
    ]
    return jsonify({"stream": stream_rows, "individual": prediction_rows})


@app.post("/api/stream-events/<path:event_id>/review")
def review_stream_event(event_id):
    data = _payload()
    if data is None:
        return _status_error("Envoyez un objet JSON valide.")
    status = data.get("status")
    notes = data.get("notes", "")
    if not isinstance(notes, str) or len(notes) > 4000:
        return _status_error("La note doit être du texte de 4 000 caractères maximum.")
    try:
        event_store.update_event_investigation(event_id, status, notes)
    except ValueError as exc:
        return _status_error(str(exc))
    return jsonify({"reviews": event_store.list_event_reviews(event_id)})


@app.get("/api/stream-events/<path:event_id>/reviews")
def stream_event_reviews(event_id):
    return jsonify({"reviews": event_store.list_event_reviews(event_id)})


@app.get("/api/simulation")
def simulation_status():
    global _simulation_process, _simulation_run_id
    run = event_store.latest_run()
    process_running = bool(
        _simulation_process and _simulation_process.poll() is None
    )
    if process_running and _simulation_run_id and (
        not run or run["simulation_run_id"] != _simulation_run_id
    ):
        return jsonify(
            {
                "run": None,
                "events": [],
                "alert_count": 0,
                "flagged_amount": 0.0,
                "starting": True,
            }
        )
    if (
        _simulation_process
        and not process_running
        and _simulation_run_id
        and (not run or run["simulation_run_id"] != _simulation_run_id)
    ):
        exit_code = _simulation_process.returncode
        error_message = (
            SIMULATION_LOG_PATH.read_text(encoding="utf-8", errors="replace")[-3000:]
            if SIMULATION_LOG_PATH.exists()
            else ""
        )
        _simulation_process = None
        _simulation_run_id = None
        return jsonify(
            {
                "run": None,
                "events": [],
                "alert_count": 0,
                "flagged_amount": 0.0,
                "starting": False,
                "error": error_message or f"Le processus de rejeu s’est terminé ({exit_code}).",
            }
        )
    if _simulation_process and not process_running:
        _simulation_process = None
        _simulation_run_id = None
    if not run:
        return jsonify(
            {
                "run": None,
                "events": [],
                "alert_count": 0,
                "flagged_amount": 0.0,
                "starting": False,
            }
        )
    rows = event_store.list_events(run["simulation_run_id"], limit=5000)
    alerts_found = [row for row in rows if row["prediction"] == 1]
    return jsonify(
        {
            "run": run,
            "events": rows,
            "alert_count": len(alerts_found),
            "flagged_amount": sum(float(row["amount"]) for row in alerts_found),
            "starting": False,
        }
    )


@app.post("/api/simulation/start")
def start_simulation():
    global _simulation_process, _simulation_run_id
    data = _payload()
    if data is None:
        return _status_error("Envoyez un objet JSON valide.")
    try:
        limit = int(data.get("limit", 100))
        interval = float(data.get("interval", 0.05))
    except (TypeError, ValueError):
        return _status_error("Limite et intervalle doivent être numériques.")
    if isinstance(data.get("limit", 100), bool) or not 1 <= limit <= 5000:
        return _status_error("La limite doit être comprise entre 1 et 5 000.")
    if not math.isfinite(interval) or not 0 <= interval <= 1.5:
        return _status_error("L’intervalle doit être compris entre 0 et 1,5 seconde.")
    state = _overview_payload()
    if not state["metrics_current"]:
        return _status_error(
            "Le modèle ou Silver est obsolète. Préparez et entraînez avant le rejeu.",
            409,
        )
    if _simulation_process and _simulation_process.poll() is None:
        return _status_error("Un rejeu est déjà en cours.", 409)

    _simulation_run_id = new_run_id()
    SIMULATION_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(SOURCE_ROOT)
    command = [
        sys.executable,
        "-m",
        "fraudshield.simulate",
        "--limit",
        str(limit),
        "--interval",
        str(interval),
        "--simulation-run-id",
        _simulation_run_id,
    ]
    try:
        with SIMULATION_LOG_PATH.open("w", encoding="utf-8") as log_file:
            _simulation_process = subprocess.Popen(
                command,
                cwd=ROOT,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
            )
    except OSError as exc:
        app.logger.exception("Unable to launch the local replay")
        _simulation_process = None
        return _status_error(f"Impossible de démarrer le rejeu : {exc}", 500)
    return jsonify({"simulation_run_id": _simulation_run_id, "status": "starting"}), 202


@app.post("/api/simulation/stop")
def stop_simulation():
    global _simulation_process, _simulation_run_id
    if not _simulation_process or _simulation_process.poll() is not None:
        return _status_error("Aucun rejeu actif dans ce serveur.", 409)
    run_id = _simulation_run_id
    _simulation_process.terminate()
    try:
        _simulation_process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        _simulation_process.kill()
        _simulation_process.wait(timeout=5)
    if run_id:
        event_store.fail_run(run_id, "Rejeu arrêté depuis l’interface web.")
    _simulation_process = None
    _simulation_run_id = None
    return jsonify({"status": "stopped"})


@app.get("/api/insights")
def insights():
    metadata = _read_json(METADATA_PATH)
    if metadata is None or not SILVER_PATH.exists():
        return _status_error(
            "Préparez les données avec python -m fraudshield.prepare.", 404
        )
    feature = request.args.get("feature", "Amount")
    if feature not in REQUIRED_FEATURES:
        return _status_error("Variable inconnue.")
    try:
        series = pd.to_numeric(
            pd.read_csv(SILVER_PATH, usecols=[feature], nrows=5000)[feature],
            errors="coerce",
        ).dropna()
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        app.logger.exception("Unable to read feature sample")
        return _status_error(f"Échantillon Silver indisponible : {exc}", 500)
    minimum = float(series.min()) if not series.empty else 0.0
    maximum = float(series.max()) if not series.empty else 0.0
    if not series.empty:
        bounds = [minimum - 0.5, maximum + 0.5] if minimum == maximum else 16
        bucketed = pd.cut(series, bins=bounds, include_lowest=True)
        distribution = [
            {"label": str(interval), "count": int(count)}
            for interval, count in bucketed.value_counts(sort=False).items()
        ]
        summary = {
            key: (None if pd.isna(value) else float(value))
            for key, value in series.describe().to_dict().items()
        }
    else:
        distribution, summary = [], {}
    return jsonify(
        {
            "feature": feature,
            "sample_rows": int(len(series)),
            "summary": summary,
            "distribution": distribution,
            "class_distribution": metadata.get("class_distribution", {}),
            "source": metadata.get("source_file"),
            "source_type": metadata.get("source_type"),
            "rows": int(metadata.get("row_count", 0)),
            "missing_rows": metadata.get("rows_with_missing_values"),
            "duplicates_removed": int(metadata.get("duplicate_rows_removed", 0)),
        }
    )


@app.get("/api/simulation/export")
def export_simulation():
    if not PREDICTIONS_PATH.exists():
        return _status_error("Aucun export de rejeu n’est disponible.", 404)
    return send_file(
        PREDICTIONS_PATH,
        as_attachment=True,
        download_name="fraudshield_stream_predictions.csv",
        mimetype="text/csv",
    )


@app.get("/api/predictions/export")
def export_predictions():
    rows = list_predictions(limit=5000)
    output = io.StringIO()
    if rows:
        fields = list(rows[0])
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    response = app.response_class(
        output.getvalue(),
        mimetype="text/csv; charset=utf-8",
        headers={"Content-Disposition": "attachment; filename=fraudshield_prediction_history.csv"},
    )
    return response


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)

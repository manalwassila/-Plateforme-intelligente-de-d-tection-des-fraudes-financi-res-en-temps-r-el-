"""SQLite history for predictions (never includes ground-truth Class)."""
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from uuid import uuid4
from fraudshield.common import ROOT

DB_PATH = ROOT / "data/gold/prediction_history.sqlite"

def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB_PATH, timeout=15)
    db.row_factory = sqlite3.Row
    db.execute("""CREATE TABLE IF NOT EXISTS predictions (
        prediction_id TEXT PRIMARY KEY, predicted_at_utc TEXT NOT NULL,
        amount REAL NOT NULL, probability REAL NOT NULL, threshold REAL NOT NULL,
        prediction INTEGER NOT NULL CHECK(prediction IN (0,1)), model_name TEXT NOT NULL,
        model_version TEXT NOT NULL, input_mode TEXT NOT NULL,
        investigation_status TEXT NOT NULL DEFAULT 'New', analyst_notes TEXT NOT NULL DEFAULT ''
    )""")
    return db

@contextmanager
def database():
    db = connect()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()

def save_prediction(amount, result, input_mode):
    prediction_id = uuid4().hex
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    with database() as db:
        db.execute("INSERT INTO predictions (prediction_id,predicted_at_utc,amount,probability,threshold,prediction,model_name,model_version,input_mode) VALUES (?,?,?,?,?,?,?,?,?)",
                   (prediction_id,timestamp,float(amount),float(result["probability"]),float(result["threshold"]),int(result["prediction"]),result["model_name"],result["model_version"],input_mode))
    return prediction_id

def list_predictions(limit=1000):
    with database() as db:
        return [dict(row) for row in db.execute("SELECT * FROM predictions ORDER BY predicted_at_utc DESC LIMIT ?", (int(limit),))]

def update_investigation(prediction_id, status, notes=""):
    if status not in {"New", "Reviewed", "Confirmed fraud", "False positive"}:
        raise ValueError("Statut d’investigation inconnu.")
    with database() as db:
        cursor = db.execute("UPDATE predictions SET investigation_status=?, analyst_notes=? WHERE prediction_id=?", (status, notes, prediction_id))
        if cursor.rowcount != 1:
            raise ValueError("Identifiant de prédiction introuvable.")

"""SQLite history for predictions (never includes ground-truth Class)."""
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from uuid import uuid4
from fraudshield.common import ROOT

DB_PATH = ROOT / "data/gold/prediction_history.sqlite"
INVESTIGATION_STATUSES = ("New", "Reviewed", "Confirmed fraud", "False positive")

def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB_PATH, timeout=15)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    db.execute("""CREATE TABLE IF NOT EXISTS predictions (
        prediction_id TEXT PRIMARY KEY, predicted_at_utc TEXT NOT NULL,
        amount REAL NOT NULL, probability REAL NOT NULL, threshold REAL NOT NULL,
        prediction INTEGER NOT NULL CHECK(prediction IN (0,1)), model_name TEXT NOT NULL,
        model_version TEXT NOT NULL, input_mode TEXT NOT NULL,
        investigation_status TEXT NOT NULL DEFAULT 'New', analyst_notes TEXT NOT NULL DEFAULT ''
    )""")
    db.execute("""CREATE TABLE IF NOT EXISTS prediction_reviews (
        review_id TEXT PRIMARY KEY, prediction_id TEXT NOT NULL,
        previous_status TEXT NOT NULL, new_status TEXT NOT NULL,
        analyst_notes TEXT NOT NULL, reviewed_at_utc TEXT NOT NULL,
        FOREIGN KEY(prediction_id) REFERENCES predictions(prediction_id)
    )""")
    db.execute(
        """CREATE INDEX IF NOT EXISTS prediction_reviews_prediction_idx
        ON prediction_reviews(prediction_id, reviewed_at_utc)"""
    )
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
    if status not in INVESTIGATION_STATUSES:
        raise ValueError("Statut d’investigation inconnu.")
    if not isinstance(notes, str):
        raise ValueError("La note d’investigation doit être du texte.")
    with database() as db:
        prediction = db.execute(
            """SELECT investigation_status FROM predictions
            WHERE prediction_id = ?""",
            (prediction_id,),
        ).fetchone()
        if prediction is None:
            raise ValueError("Identifiant de prédiction introuvable.")
        reviewed_at_utc = datetime.now(timezone.utc).isoformat(
            timespec="microseconds"
        ).replace("+00:00", "Z")
        db.execute(
            """INSERT INTO prediction_reviews (
                review_id, prediction_id, previous_status, new_status,
                analyst_notes, reviewed_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?)""",
            (
                uuid4().hex,
                prediction_id,
                prediction["investigation_status"],
                status,
                notes,
                reviewed_at_utc,
            ),
        )
        cursor = db.execute(
            """UPDATE predictions SET investigation_status = ?, analyst_notes = ?
            WHERE prediction_id = ? AND investigation_status = ?""",
            (status, notes, prediction_id, prediction["investigation_status"]),
        )
        if cursor.rowcount != 1:
            raise ValueError("La prédiction a changé pendant l’enregistrement de la revue.")


def list_prediction_reviews(prediction_id, limit=100):
    if not isinstance(limit, int) or limit < 1:
        raise ValueError("limit doit être un entier positif.")
    with database() as db:
        return [
            dict(row)
            for row in db.execute(
                """SELECT review_id, previous_status, new_status,
                    analyst_notes, reviewed_at_utc
                FROM prediction_reviews
                WHERE prediction_id = ?
                ORDER BY reviewed_at_utc DESC, review_id DESC LIMIT ?""",
                (prediction_id, limit),
            )
        ]

"""SQLite persistence for locally replayed transaction events."""
import math
from datetime import datetime, timezone
from uuid import uuid4

from fraudshield.history import INVESTIGATION_STATUSES, database


def _utc_timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _ensure_schema(db):
    db.execute(
        """CREATE TABLE IF NOT EXISTS simulation_runs (
            simulation_run_id TEXT PRIMARY KEY,
            silver_run_id TEXT NOT NULL,
            training_run_id TEXT NOT NULL,
            started_at_utc TEXT NOT NULL,
            completed_at_utc TEXT,
            requested_limit INTEGER NOT NULL CHECK(requested_limit > 0),
            interval_seconds REAL NOT NULL CHECK(interval_seconds >= 0),
            processed_count INTEGER NOT NULL DEFAULT 0 CHECK(processed_count >= 0),
            status TEXT NOT NULL CHECK(status IN ('running', 'completed', 'failed')),
            error_message TEXT
        )"""
    )
    db.execute(
        """CREATE TABLE IF NOT EXISTS stream_events (
            event_id TEXT PRIMARY KEY,
            simulation_run_id TEXT NOT NULL,
            silver_run_id TEXT NOT NULL,
            training_run_id TEXT NOT NULL,
            transaction_index INTEGER NOT NULL CHECK(transaction_index >= 0),
            transaction_time REAL NOT NULL CHECK(transaction_time >= 0),
            amount REAL NOT NULL CHECK(amount >= 0),
            risk_score REAL NOT NULL CHECK(risk_score >= 0 AND risk_score <= 1),
            prediction INTEGER NOT NULL CHECK(prediction IN (0, 1)),
            threshold REAL NOT NULL CHECK(threshold > 0 AND threshold < 1),
            received_at_utc TEXT NOT NULL,
            UNIQUE(simulation_run_id, transaction_index),
            FOREIGN KEY(simulation_run_id) REFERENCES simulation_runs(simulation_run_id)
        )"""
    )
    db.execute(
        """CREATE INDEX IF NOT EXISTS stream_events_run_idx
        ON stream_events(simulation_run_id, transaction_index)"""
    )
    columns = {row["name"] for row in db.execute("PRAGMA table_info(stream_events)")}
    if "investigation_status" not in columns:
        db.execute(
            """ALTER TABLE stream_events
            ADD COLUMN investigation_status TEXT NOT NULL DEFAULT 'New'"""
        )
    if "analyst_notes" not in columns:
        db.execute(
            """ALTER TABLE stream_events
            ADD COLUMN analyst_notes TEXT NOT NULL DEFAULT ''"""
        )
    db.execute(
        """CREATE TABLE IF NOT EXISTS stream_event_reviews (
            review_id TEXT PRIMARY KEY,
            event_id TEXT NOT NULL,
            previous_status TEXT NOT NULL
                CHECK(previous_status IN ('New', 'Reviewed', 'Confirmed fraud', 'False positive')),
            new_status TEXT NOT NULL
                CHECK(new_status IN ('New', 'Reviewed', 'Confirmed fraud', 'False positive')),
            analyst_notes TEXT NOT NULL,
            reviewed_at_utc TEXT NOT NULL,
            FOREIGN KEY(event_id) REFERENCES stream_events(event_id)
        )"""
    )
    db.execute(
        """CREATE INDEX IF NOT EXISTS stream_event_reviews_event_idx
        ON stream_event_reviews(event_id, reviewed_at_utc)"""
    )


def _finite_number(value, name):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} doit être numérique.") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} doit être une valeur finie.")
    return number


def start_run(simulation_run_id, silver_run_id, training_run_id, requested_limit, interval_seconds):
    if not all(isinstance(value, str) and value for value in (simulation_run_id, silver_run_id, training_run_id)):
        raise ValueError("Les identifiants de run sont obligatoires.")
    if not isinstance(requested_limit, int) or requested_limit < 1:
        raise ValueError("requested_limit doit être un entier positif.")
    interval_seconds = _finite_number(interval_seconds, "interval_seconds")
    if interval_seconds < 0:
        raise ValueError("interval_seconds doit être positif ou nul.")
    with database() as db:
        _ensure_schema(db)
        db.execute(
            """INSERT INTO simulation_runs (
                simulation_run_id, silver_run_id, training_run_id, started_at_utc,
                requested_limit, interval_seconds, status
            ) VALUES (?, ?, ?, ?, ?, ?, 'running')""",
            (
                simulation_run_id,
                silver_run_id,
                training_run_id,
                _utc_timestamp(),
                requested_limit,
                interval_seconds,
            ),
        )


def record_event(
    simulation_run_id,
    transaction_index,
    transaction_time,
    amount,
    risk_score,
    prediction,
    threshold,
):
    if not isinstance(transaction_index, int) or transaction_index < 0:
        raise ValueError("transaction_index doit être un entier positif ou nul.")
    transaction_time = _finite_number(transaction_time, "transaction_time")
    amount = _finite_number(amount, "amount")
    risk_score = _finite_number(risk_score, "risk_score")
    threshold = _finite_number(threshold, "threshold")
    if transaction_time < 0:
        raise ValueError("transaction_time doit être positif ou nul.")
    if amount < 0:
        raise ValueError("amount doit être positif ou nul.")
    if not 0 <= risk_score <= 1:
        raise ValueError("risk_score doit être compris entre 0 et 1.")
    if prediction not in (0, 1):
        raise ValueError("prediction doit valoir 0 ou 1.")
    if not 0 < threshold < 1:
        raise ValueError("threshold doit être strictement compris entre 0 et 1.")

    event_id = f"{simulation_run_id}:{transaction_index}"
    with database() as db:
        _ensure_schema(db)
        run = db.execute(
            """SELECT silver_run_id, training_run_id, status
            FROM simulation_runs WHERE simulation_run_id = ?""",
            (simulation_run_id,),
        ).fetchone()
        if run is None:
            raise ValueError("Run de simulation introuvable.")
        if run["status"] != "running":
            raise ValueError("Le run de simulation n’accepte plus d’événements.")
        db.execute(
            """INSERT INTO stream_events (
                event_id, simulation_run_id, silver_run_id, training_run_id,
                transaction_index, transaction_time, amount, risk_score,
                prediction, threshold, received_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                event_id,
                simulation_run_id,
                run["silver_run_id"],
                run["training_run_id"],
                transaction_index,
                transaction_time,
                amount,
                risk_score,
                int(prediction),
                threshold,
                _utc_timestamp(),
            ),
        )
        db.execute(
            """UPDATE simulation_runs SET processed_count = processed_count + 1
            WHERE simulation_run_id = ? AND status = 'running'""",
            (simulation_run_id,),
        )
    return event_id


def complete_run(simulation_run_id):
    with database() as db:
        _ensure_schema(db)
        cursor = db.execute(
            """UPDATE simulation_runs
            SET status = 'completed', completed_at_utc = ?, error_message = NULL
            WHERE simulation_run_id = ? AND status = 'running'""",
            (_utc_timestamp(), simulation_run_id),
        )
        if cursor.rowcount != 1:
            raise ValueError("Run de simulation absent ou déjà terminé.")


def fail_run(simulation_run_id, error_message):
    message = str(error_message).strip()[:1000] or "Erreur non précisée."
    with database() as db:
        _ensure_schema(db)
        cursor = db.execute(
            """UPDATE simulation_runs
            SET status = 'failed', completed_at_utc = ?, error_message = ?
            WHERE simulation_run_id = ? AND status = 'running'""",
            (_utc_timestamp(), message, simulation_run_id),
        )
    return cursor.rowcount == 1


def latest_run():
    with database() as db:
        _ensure_schema(db)
        row = db.execute(
            """SELECT * FROM simulation_runs
            ORDER BY started_at_utc DESC, simulation_run_id DESC LIMIT 1"""
        ).fetchone()
        return dict(row) if row is not None else None


def list_events(simulation_run_id, limit=5000):
    if not isinstance(limit, int) or limit < 1:
        raise ValueError("limit doit être un entier positif.")
    with database() as db:
        _ensure_schema(db)
        return [
            dict(row)
            for row in db.execute(
                """SELECT * FROM stream_events
                WHERE simulation_run_id = ?
                ORDER BY transaction_index LIMIT ?""",
                (simulation_run_id, limit),
            )
        ]


def list_alerts(limit=5000):
    if not isinstance(limit, int) or limit < 1:
        raise ValueError("limit doit être un entier positif.")
    with database() as db:
        _ensure_schema(db)
        return [
            dict(row)
            for row in db.execute(
                """SELECT * FROM stream_events
                WHERE prediction = 1
                ORDER BY received_at_utc DESC LIMIT ?""",
                (limit,),
            )
        ]


def update_event_investigation(event_id, status, analyst_notes=""):
    if not isinstance(event_id, str) or not event_id:
        raise ValueError("Identifiant d’événement obligatoire.")
    if status not in INVESTIGATION_STATUSES:
        raise ValueError("Statut d’investigation inconnu.")
    if not isinstance(analyst_notes, str):
        raise ValueError("La note d’investigation doit être du texte.")
    with database() as db:
        _ensure_schema(db)
        event = db.execute(
            """SELECT investigation_status FROM stream_events
            WHERE event_id = ? AND prediction = 1""",
            (event_id,),
        ).fetchone()
        if event is None:
            raise ValueError("Alerte de rejeu introuvable.")
        reviewed_at_utc = _utc_timestamp()
        db.execute(
            """INSERT INTO stream_event_reviews (
                review_id, event_id, previous_status, new_status,
                analyst_notes, reviewed_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?)""",
            (
                uuid4().hex,
                event_id,
                event["investigation_status"],
                status,
                analyst_notes,
                reviewed_at_utc,
            ),
        )
        cursor = db.execute(
            """UPDATE stream_events
            SET investigation_status = ?, analyst_notes = ?
            WHERE event_id = ? AND prediction = 1
                AND investigation_status = ?""",
            (status, analyst_notes, event_id, event["investigation_status"]),
        )
        if cursor.rowcount != 1:
            raise ValueError("L’alerte a changé pendant l’enregistrement de la revue.")


def list_event_reviews(event_id, limit=100):
    if not isinstance(limit, int) or limit < 1:
        raise ValueError("limit doit être un entier positif.")
    with database() as db:
        _ensure_schema(db)
        return [
            dict(row)
            for row in db.execute(
                """SELECT review_id, previous_status, new_status,
                    analyst_notes, reviewed_at_utc
                FROM stream_event_reviews
                WHERE event_id = ?
                ORDER BY reviewed_at_utc DESC, review_id DESC LIMIT ?""",
                (event_id, limit),
            )
        ]

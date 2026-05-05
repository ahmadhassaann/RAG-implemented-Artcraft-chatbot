import os
import sqlite3
import json

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
CRM_DB_DEFAULT = os.path.join(BASE_DIR, "..", "phase3_Conversation_Manager", "crm", "wholesale_orders.sqlite3")
DB_PATH = os.getenv("ARTCRAFT_CRM_DB", CRM_DB_DEFAULT)


def _ensure_dir(path: str) -> None:
    dirp = os.path.dirname(path)
    if not os.path.exists(dirp):
        os.makedirs(dirp, exist_ok=True)


def _get_conn():
    _ensure_dir(DB_PATH)
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS calendar_events (
            id INTEGER PRIMARY KEY,
            date TEXT,
            events_json TEXT,
            created_at TEXT
        )
        """
    )
    return conn


def save_events(date: str, events: list) -> None:
    conn = _get_conn()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO calendar_events (date, events_json, created_at) VALUES (?, ?, datetime('now'))",
        (date, json.dumps(events)),
    )
    conn.commit()
    conn.close()


def get_events_for_date(date: str) -> list:
    conn = _get_conn()
    cur = conn.cursor()
    cur.execute(
        "SELECT events_json, created_at FROM calendar_events WHERE date = ? ORDER BY id DESC",
        (date,),
    )
    rows = cur.fetchall()
    conn.close()
    return [json.loads(r[0]) for r in rows]

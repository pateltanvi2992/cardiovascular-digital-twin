"""
NoSQL back end - TinyDB, a document database stored in one JSON file.

No server, no admin rights, nothing to install except `pip install tinydb`.
Your data lives in data/my_heart.json (readable in any text editor).

Collections ("tables" in TinyDB):
  profile   - one document: {"name": ..., "male": 1, "birth_year": 1975, ...}
  readings  - one document per day: {"date": "2026-11-15", "sysBP": 128, ...}
"""
import json
import threading
from pathlib import Path

import pandas as pd
from tinydb import Query, TinyDB

import config

BASE = Path(__file__).parent
READING_COLS = ["date", "sysBP", "diaBP", "heartRate", "BMI", "totChol",
                "glucose", "cigsPerDay", "action", "note"]
PROFILE_COLS = ["name", "male", "birth_year", "currentSmoker", "cigsPerDay",
                "BPMeds", "prevalentStroke", "prevalentHyp", "diabetes"]

_lock = threading.Lock()          # Streamlit can run code in several threads


def db_path():
    p = Path(getattr(config, "NOSQL_FILE", "data/my_heart.json"))
    p = p if p.is_absolute() else BASE / p
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _db():
    return TinyDB(db_path(), indent=2, ensure_ascii=False)


def _clean(v):
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return v.item() if hasattr(v, "item") else v      # numpy -> plain Python


def check_connection():
    try:
        with _lock, _db() as d:
            d.tables()
        return None
    except json.JSONDecodeError:
        return (f"The data file {db_path().name} is damaged (not valid JSON). "
                "Restore a backup copy or rename it to start fresh.")
    except Exception as e:
        return f"Can't open {db_path()}: {e}"


def db_name():
    return str(db_path())


def label():
    return f"nosql (TinyDB) · {db_path().name}"


# ------------------------------------------------------------ profile
def get_profile():
    with _lock, _db() as d:
        docs = d.table("profile").all()
    return dict(docs[0]) if docs else None


def save_profile(p: dict):
    doc = {c: _clean(p.get(c)) for c in PROFILE_COLS}
    with _lock, _db() as d:
        t = d.table("profile")
        t.truncate()                 # only one person -> replace the document
        t.insert(doc)


# ------------------------------------------------------------ readings
def add_reading(r: dict):
    """Insert or overwrite the reading for that date (upsert)."""
    doc = {c: _clean(r.get(c)) for c in READING_COLS}
    with _lock, _db() as d:
        d.table("readings").upsert(doc, Query().date == doc["date"])


def delete_reading(date: str):
    with _lock, _db() as d:
        d.table("readings").remove(Query().date == date)


def get_readings() -> pd.DataFrame:
    with _lock, _db() as d:
        docs = d.table("readings").all()
    df = pd.DataFrame(docs, columns=READING_COLS)
    if df.empty:
        return df
    num = [c for c in READING_COLS if c not in ("date", "action", "note")]
    df[num] = df[num].apply(pd.to_numeric, errors="coerce")
    return df.sort_values("date").reset_index(drop=True)

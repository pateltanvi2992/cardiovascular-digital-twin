"""
The database of the REAL you.

Picks the storage set in config.py (DB_TYPE):
  "nosql"  -> TinyDB, a NoSQL document database in one JSON file (no server)
  "sqlite" -> SQLite, a SQL database in one file (no server)
  "mysql"  -> MySQL / MariaDB server

The rest of the app only uses the functions below, so it works the same
with every option.
"""
import pandas as pd

import config

_TYPE = getattr(config, "DB_TYPE", "nosql").lower()

if _TYPE == "nosql":
    import nosql_store as _store
elif _TYPE in ("mysql", "sqlite"):
    import sql_store as _store
else:
    raise ValueError(f'config.py: DB_TYPE must be "nosql", "sqlite" or "mysql", not "{_TYPE}"')

READING_COLS = _store.READING_COLS

check_connection = _store.check_connection
db_name = _store.db_name
label = _store.label
get_profile = _store.get_profile
save_profile = _store.save_profile
add_reading = _store.add_reading
delete_reading = _store.delete_reading
get_readings = _store.get_readings


def import_csv(path_or_buffer):
    df = pd.read_csv(path_or_buffer)
    if "date" not in df.columns:
        raise ValueError("CSV needs a 'date' column (YYYY-MM-DD)")
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    for _, r in df.iterrows():
        add_reading(r.to_dict())
    return len(df)

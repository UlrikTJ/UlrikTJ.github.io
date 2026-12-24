"""SQLite storage for the server statistics."""
import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

TIMEZONE = ZoneInfo("Europe/Copenhagen")
DB_FILE = os.environ.get(
    "STATS_DB", str(Path(__file__).resolve().parent.parent / "system_info.db")
)

RANGES = {
    "10min": timedelta(minutes=10),
    "hour": timedelta(hours=1),
    "day": timedelta(days=1),
    "week": timedelta(weeks=1),
    "month": timedelta(days=30),
    "6month": timedelta(days=182),
    "year": timedelta(days=365),
}
MAX_POINTS = 500

HISTORY_COLUMNS = (
    "timestamp, cpu_usage, memory_usage, disk_usage, cpu_temp, gpu_temp, nvme_temp"
)
COLUMNS = (
    "timestamp", "cpu_usage", "cpu_usage_per_core", "memory_usage", "disk_usage",
    "cpu_temp", "gpu_temp", "gpu_usage", "nvme_temp", "uptime",
)


def connect():
    conn = sqlite3.connect(DB_FILE, timeout=15)
    conn.row_factory = sqlite3.Row
    return closing(conn)


def init_db():
    with connect() as conn, conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS points (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                cpu_usage REAL,
                cpu_usage_per_core TEXT,
                memory_usage REAL,
                disk_usage REAL,
                cpu_temp REAL,
                gpu_temp REAL,
                gpu_usage TEXT,
                nvme_temp REAL,
                uptime REAL
            )
        """)
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_points_timestamp ON points(timestamp)"
        )


def save_points(points):
    rows = [
        {
            **p,
            "cpu_usage_per_core": json.dumps(p["cpu_usage_per_core"]),
            "gpu_usage": json.dumps(p["gpu_usage"]),
        }
        for p in points
    ]
    names = ", ".join(COLUMNS)
    values = ", ".join(f":{c}" for c in COLUMNS)
    with connect() as conn, conn:
        conn.executemany(f"INSERT INTO points ({names}) VALUES ({values})", rows)


def get_latest():
    """The newest reading, or None if the database is empty."""
    with connect() as conn:
        row = conn.execute("SELECT * FROM points ORDER BY id DESC LIMIT 1").fetchone()
    if row is None:
        return None
    point = dict(row)
    for key in ("cpu_usage_per_core", "gpu_usage"):
        point[key] = json.loads(point[key]) if point[key] else None
    return point


def get_history(range_name, now=None):
    """At most MAX_POINTS readings, spread evenly over the range, oldest first.

    The range is cut into MAX_POINTS slots and the first reading in each is used.
    Every lookup goes through the timestamp index, so a year costs the same as a day.
    """
    now = now or datetime.now(TIMEZONE)
    start = now - RANGES[range_name]
    step = RANGES[range_name] / MAX_POINTS
    # Stored timestamps are ISO strings in Copenhagen time, so they compare as text.
    edges = [(start + i * step).isoformat() for i in range(MAX_POINTS)]
    edges.append((now + timedelta(seconds=1)).isoformat())

    history = []
    with connect() as conn:
        for lower, upper in zip(edges, edges[1:]):
            row = conn.execute(
                f"SELECT {HISTORY_COLUMNS} FROM points "
                "WHERE timestamp >= ? AND timestamp < ? ORDER BY timestamp LIMIT 1",
                (lower, upper),
            ).fetchone()
            if row is not None:
                history.append(dict(row))
    return history

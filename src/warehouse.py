from __future__ import annotations

import duckdb
import pandas as pd

from src.config import GOLD_DIR, LOGS_DIR, WAREHOUSE_PATH, ensure_directories

WAREHOUSE_TABLES = [
    "student_performance_gold", "faculty_performance_gold", "group_performance_gold", "lms_engagement_gold",
    "room_utilization_gold", "student_features", "data_quality_report", "bronze_silver_row_counts", "lakehouse_lineage",
]
STREAMING_COLUMNS = ["event_id", "event_ts", "student_id", "faculty", "group_name", "event_type", "building_id", "room_id", "payload"]
METRIC_COLUMNS = ["metric_name", "metric_value", "calculated_at"]


def _connect():
    ensure_directories()
    return duckdb.connect(str(WAREHOUSE_PATH))


def load_to_duckdb() -> None:
    ensure_directories()
    with _connect() as con:
        for table in ["student_performance_gold", "faculty_performance_gold", "group_performance_gold", "lms_engagement_gold", "room_utilization_gold", "student_features"]:
            path = GOLD_DIR / f"{table}.parquet"
            con.execute(f"CREATE OR REPLACE TABLE {table} AS SELECT * FROM read_parquet(?)", [str(path)])
        silver_lms = GOLD_DIR.parent / "silver" / "lms_activity.parquet"
        if silver_lms.exists():
            con.execute("CREATE OR REPLACE TABLE lms_activity_silver AS SELECT * FROM read_parquet(?)", [str(silver_lms)])
        for table in ["data_quality_report", "bronze_silver_row_counts", "lakehouse_lineage"]:
            path = LOGS_DIR / f"{table}.parquet"
            con.execute(f"CREATE OR REPLACE TABLE {table} AS SELECT * FROM read_parquet(?)", [str(path)])
        con.execute("""
            CREATE TABLE IF NOT EXISTS streaming_events (
                event_id VARCHAR, event_ts TIMESTAMP, student_id VARCHAR, faculty VARCHAR, group_name VARCHAR,
                event_type VARCHAR, building_id VARCHAR, room_id VARCHAR, payload VARCHAR
            )
        """)
        con.execute("""
            CREATE TABLE IF NOT EXISTS streaming_metrics (
                metric_name VARCHAR, metric_value DOUBLE, calculated_at TIMESTAMP
            )
        """)


def run_query(sql: str, params: tuple | None = None) -> pd.DataFrame:
    try:
        with _connect() as con:
            return con.execute(sql, params or ()).fetchdf()
    except Exception:
        return pd.DataFrame()


def _table_columns(con, table: str) -> list[str]:
    return [row[1] for row in con.execute(f"PRAGMA table_info('{table}')").fetchall()]


def is_warehouse_ready() -> bool:
    if not WAREHOUSE_PATH.exists() or WAREHOUSE_PATH.stat().st_size == 0:
        return False
    try:
        with _connect() as con:
            existing = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
            required = set(WAREHOUSE_TABLES + ["streaming_events", "streaming_metrics"])
            if not required.issubset(existing):
                return False
            if con.execute("SELECT COUNT(*) FROM student_performance_gold").fetchone()[0] == 0:
                return False
            if con.execute("SELECT COUNT(*) FROM student_features").fetchone()[0] == 0:
                return False
            if _table_columns(con, "streaming_events") != STREAMING_COLUMNS:
                return False
            if _table_columns(con, "streaming_metrics") != METRIC_COLUMNS:
                return False
            return True
    except Exception:
        return False

from __future__ import annotations

import json
import random
import uuid
from datetime import datetime, timedelta

import pandas as pd

from src.config import STREAM_EVENT_TYPES, WAREHOUSE_PATH
from src.warehouse import load_to_duckdb, run_query
import duckdb


def _ensure_streaming_tables() -> None:
    if not WAREHOUSE_PATH.exists():
        load_to_duckdb()
    with duckdb.connect(str(WAREHOUSE_PATH)) as con:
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


def generate_streaming_events(events_count: int = 200) -> None:
    _ensure_streaming_tables()
    students = run_query("SELECT student_id, faculty, group_name FROM student_features")
    rooms = run_query("SELECT building_id, room_id FROM room_utilization_gold")
    if students.empty:
        return
    rng = random.Random()
    now = datetime.now()
    rows = []
    for i in range(events_count):
        st = students.sample(1).iloc[0]
        room = rooms.sample(1).iloc[0] if not rooms.empty else {"building_id": None, "room_id": None}
        event_type = rng.choice(STREAM_EVENT_TYPES)
        event_ts = now - timedelta(seconds=rng.randint(0, 300))
        payload = {
            "source": "university_event_stream",
            "sequence": i + 1,
            "importance": rng.choice(["обычное", "важное", "контрольное"]),
        }
        rows.append({
            "event_id": str(uuid.uuid4()),
            "event_ts": event_ts,
            "student_id": st["student_id"],
            "faculty": st["faculty"],
            "group_name": st["group_name"],
            "event_type": event_type,
            "building_id": room["building_id"] if event_type in ["Вход в корпус", "Выход из корпуса"] else None,
            "room_id": room["room_id"] if event_type in ["Вход в корпус", "Выход из корпуса"] else None,
            "payload": json.dumps(payload, ensure_ascii=False),
        })
    df = pd.DataFrame(rows)
    with duckdb.connect(str(WAREHOUSE_PATH)) as con:
        con.register("new_events", df)
        con.execute("INSERT INTO streaming_events SELECT * FROM new_events")
        metrics = con.execute("""
            WITH recent AS (
                SELECT * FROM streaming_events WHERE event_ts >= NOW() - INTERVAL 5 MINUTE
            ), span AS (
                SELECT GREATEST(date_diff('second', MIN(event_ts), MAX(event_ts)) / 60.0, 1.0) AS minutes_span
                FROM streaming_events
            )
            SELECT 'events_per_minute' AS metric_name, ROUND(COUNT(*) / MAX(minutes_span), 2) AS metric_value, NOW() AS calculated_at FROM streaming_events, span
            UNION ALL SELECT 'active_students_last_5_min', COUNT(DISTINCT student_id), NOW() FROM recent
            UNION ALL SELECT 'assignment_submissions_last_5_min', SUM(CASE WHEN event_type = 'Отправка задания' THEN 1 ELSE 0 END), NOW() FROM recent
            UNION ALL SELECT 'building_entries_last_5_min', SUM(CASE WHEN event_type = 'Вход в корпус' THEN 1 ELSE 0 END), NOW() FROM recent
        """).fetchdf()
        con.register("metrics_df", metrics)
        con.execute("INSERT INTO streaming_metrics SELECT * FROM metrics_df")

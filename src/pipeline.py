from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    BRONZE_DIR, DATA_DIR, EXPECTED_SOURCE_COLUMNS, EXPECTED_TABLES, FEATURES_DIR, GOLD_DIR,
    LMS_EVENT_TYPES, LOGS_DIR, ROOM_EVENT_TYPES, SILVER_DIR, SOURCE_DIR, ensure_directories, get_table_path,
)
from src.data_generator import generate_source_data
from src.data_quality import run_data_quality_checks
from src.lakehouse import build_lakehouse_lineage


def _safe_write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    loaded = pd.read_parquet(path)
    if loaded.empty and not df.empty:
        raise RuntimeError(f"Parquet-файл записан некорректно: {path.name}")


def clean_generated_data() -> None:
    ensure_directories()
    for directory in [SOURCE_DIR, BRONZE_DIR, SILVER_DIR, GOLD_DIR, FEATURES_DIR, LOGS_DIR, DATA_DIR / "events"]:
        if directory.exists():
            for pattern in ["*.parquet", "*.csv", "*.jsonl"]:
                for path in directory.glob(pattern):
                    if path.name != ".gitkeep" and path.is_file():
                        path.unlink(missing_ok=True)
    for pattern in ["*.duckdb", "*.duckdb.wal", "*.duckdb.tmp"]:
        for path in DATA_DIR.glob(pattern):
            if path.is_file():
                path.unlink(missing_ok=True)


def validate_source_files() -> bool:
    try:
        for table in EXPECTED_TABLES:
            path = get_table_path(SOURCE_DIR, table)
            if not path.exists() or path.stat().st_size == 0:
                return False
            df = pd.read_parquet(path)
            if df.empty:
                return False
            if not set(EXPECTED_SOURCE_COLUMNS[table]).issubset(df.columns):
                return False
        return True
    except Exception:
        return False


def safe_generate_source_data(seed: int = 42) -> dict:
    counts = generate_source_data(seed)
    if validate_source_files():
        return counts
    clean_generated_data()
    ensure_directories()
    counts = generate_source_data(seed)
    if not validate_source_files():
        raise RuntimeError("Source-данные не прошли проверку целостности после повторной генерации.")
    return counts


def load_to_bronze() -> dict:
    if not validate_source_files():
        safe_generate_source_data()
    counts = {}
    for table in EXPECTED_TABLES:
        try:
            df = pd.read_parquet(get_table_path(SOURCE_DIR, table))
        except Exception:
            clean_generated_data()
            ensure_directories()
            safe_generate_source_data()
            df = pd.read_parquet(get_table_path(SOURCE_DIR, table))
        path = get_table_path(BRONZE_DIR, table)
        _safe_write_parquet(df, path)
        counts[table] = len(df)
    return counts


def _read_bronze(table: str) -> pd.DataFrame:
    return pd.read_parquet(get_table_path(BRONZE_DIR, table))


def transform_bronze_to_silver() -> dict:
    ensure_directories()
    counts = []
    silver = {}
    for table in EXPECTED_TABLES:
        bronze_df = _read_bronze(table)
        df = bronze_df.copy()
        if table == "students":
            df = df[df["student_id"].notna() & (df["student_id"].astype(str).str.strip() != "")]
            df = df[df["full_name"].notna() & (df["full_name"].astype(str).str.strip() != "")]
            df = df.drop_duplicates("student_id")
            df["enrollment_year"] = pd.to_numeric(df["enrollment_year"], errors="coerce").fillna(0).astype(int)
        elif table == "grades":
            df = df.drop_duplicates("grade_id")
            df = df[df["student_id"].notna() & df["course_id"].notna()]
            df["grade"] = pd.to_numeric(df["grade"], errors="coerce")
            df = df[df["grade"].between(0, 100)]
        elif table == "assignments":
            df = df.drop_duplicates("assignment_id")
            df["score"] = pd.to_numeric(df["score"], errors="coerce")
            df = df[df["score"].between(0, 100)]
            df["submitted"] = df["submitted"].astype(bool)
        elif table == "lms_activity":
            df = df.drop_duplicates("activity_id")
            df["duration_minutes"] = pd.to_numeric(df["duration_minutes"], errors="coerce")
            df = df[df["duration_minutes"].between(1, 180)]
            df = df[df["event_type"].isin(LMS_EVENT_TYPES)]
        elif table == "rooms":
            df = df.drop_duplicates("room_id")
            df["capacity"] = pd.to_numeric(df["capacity"], errors="coerce")
            df = df[df["capacity"] > 0]
        elif table == "room_events":
            df = df.drop_duplicates("room_event_id")
            df = df[df["event_type"].isin(ROOM_EVENT_TYPES)]
        _safe_write_parquet(df, get_table_path(SILVER_DIR, table))
        silver[table] = len(df)
        counts.append({"table_name": table, "bronze_rows": len(bronze_df), "silver_rows": len(df), "removed_rows": len(bronze_df) - len(df)})
    counts_df = pd.DataFrame(counts)
    _safe_write_parquet(counts_df, LOGS_DIR / "bronze_silver_row_counts.parquet")
    return silver


def transform_silver_to_gold() -> dict:
    students = pd.read_parquet(get_table_path(SILVER_DIR, "students"))
    grades = pd.read_parquet(get_table_path(SILVER_DIR, "grades"))
    assignments = pd.read_parquet(get_table_path(SILVER_DIR, "assignments"))
    lms = pd.read_parquet(get_table_path(SILVER_DIR, "lms_activity"))
    buildings = pd.read_parquet(get_table_path(SILVER_DIR, "buildings"))
    rooms = pd.read_parquet(get_table_path(SILVER_DIR, "rooms"))
    room_events = pd.read_parquet(get_table_path(SILVER_DIR, "room_events"))

    grade_agg = grades.groupby("student_id").agg(avg_grade=("grade", "mean"), min_grade=("grade", "min"), max_grade=("grade", "max"), courses_count=("course_id", "nunique")).reset_index()
    asg_agg = assignments.groupby("student_id").agg(assignments_total=("assignment_id", "count"), assignments_submitted=("submitted", "sum"), avg_assignment_score=("score", "mean")).reset_index()
    perf = students.merge(grade_agg, on="student_id", how="left").merge(asg_agg, on="student_id", how="left")
    for col in ["avg_grade", "min_grade", "max_grade", "courses_count", "assignments_total", "assignments_submitted", "avg_assignment_score"]:
        perf[col] = perf[col].fillna(0)
    perf["completion_rate"] = np.where(perf["assignments_total"] > 0, perf["assignments_submitted"] / perf["assignments_total"], 0)
    perf["risk_flag"] = ((perf["avg_grade"] < 60) | (perf["completion_rate"] < 0.6) | (perf["avg_assignment_score"] < 60)).astype(int)
    perf = perf[["student_id", "full_name", "faculty", "group_name", "avg_grade", "min_grade", "max_grade", "courses_count", "assignments_total", "assignments_submitted", "completion_rate", "avg_assignment_score", "risk_flag"]]

    faculty = perf.groupby("faculty").agg(students_count=("student_id", "count"), avg_grade=("avg_grade", "mean"), avg_completion_rate=("completion_rate", "mean"), risk_students_count=("risk_flag", "sum")).reset_index()
    faculty["risk_students_share"] = faculty["risk_students_count"] / faculty["students_count"]
    group = perf.groupby(["faculty", "group_name"]).agg(students_count=("student_id", "count"), avg_grade=("avg_grade", "mean"), avg_completion_rate=("completion_rate", "mean"), risk_students_count=("risk_flag", "sum")).reset_index()
    group["risk_students_share"] = group["risk_students_count"] / group["students_count"]

    lms_pivot = pd.pivot_table(lms, index="student_id", columns="event_type", values="activity_id", aggfunc="count", fill_value=0).reset_index()
    for event in LMS_EVENT_TYPES:
        if event not in lms_pivot.columns:
            lms_pivot[event] = 0
    lms_duration = lms.groupby("student_id").agg(total_lms_events=("activity_id", "count"), total_duration_minutes=("duration_minutes", "sum")).reset_index()
    engagement = students[["student_id", "faculty", "group_name"]].merge(lms_duration, on="student_id", how="left").merge(lms_pivot, on="student_id", how="left")
    engagement = engagement.fillna(0)
    max_events = max(float(engagement["total_lms_events"].max()), 1.0)
    max_duration = max(float(engagement["total_duration_minutes"].max()), 1.0)
    engagement["engagement_score"] = ((engagement["total_lms_events"] / max_events) * 55 + (engagement["total_duration_minutes"] / max_duration) * 45).round(2)
    engagement = engagement.rename(columns={"Вход в LMS": "login_count", "Просмотр курса": "course_view_count", "Скачивание материала": "material_download_count", "Отправка задания": "assignment_submit_count", "Сообщение на форуме": "forum_post_count"})
    engagement = engagement[["student_id", "faculty", "group_name", "total_lms_events", "login_count", "course_view_count", "material_download_count", "assignment_submit_count", "forum_post_count", "total_duration_minutes", "engagement_score"]]

    room_counts = pd.pivot_table(room_events, index=["building_id", "room_id"], columns="event_type", values="room_event_id", aggfunc="count", fill_value=0).reset_index()
    for event in ROOM_EVENT_TYPES:
        if event not in room_counts.columns:
            room_counts[event] = 0
    room_util = rooms.merge(buildings, on="building_id", how="left").merge(room_counts, on=["building_id", "room_id"], how="left").fillna(0)
    room_util = room_util.rename(columns={"Вход в аудиторию": "entered_events", "Выход из аудитории": "left_events"})
    room_util["estimated_current_people"] = (room_util["entered_events"] - room_util["left_events"]).clip(lower=0)
    room_util["utilization_rate"] = (room_util["estimated_current_people"] / room_util["capacity"]).clip(upper=1).round(3)
    room_util = room_util[["building_id", "building_name", "room_id", "room_type", "capacity", "entered_events", "left_events", "estimated_current_people", "utilization_rate"]]

    attendance = room_events.groupby("student_id").agg(attendance_events=("room_event_id", "count")).reset_index()
    features = perf.merge(engagement[["student_id", "total_lms_events", "total_duration_minutes", "engagement_score"]], on="student_id", how="left").merge(attendance, on="student_id", how="left")
    features[["total_lms_events", "total_duration_minutes", "engagement_score", "attendance_events"]] = features[["total_lms_events", "total_duration_minutes", "engagement_score", "attendance_events"]].fillna(0)
    max_att = max(float(features["attendance_events"].max()), 1.0)
    features["attendance_score"] = ((features["attendance_events"] / max_att) * 100).round(2)
    features = features[["student_id", "faculty", "group_name", "avg_grade", "completion_rate", "avg_assignment_score", "total_lms_events", "total_duration_minutes", "engagement_score", "attendance_score", "risk_flag"]]

    tables = {
        "student_performance_gold": perf,
        "faculty_performance_gold": faculty,
        "group_performance_gold": group,
        "lms_engagement_gold": engagement,
        "room_utilization_gold": room_util,
        "student_features": features,
    }
    for name, df in tables.items():
        _safe_write_parquet(df, GOLD_DIR / f"{name}.parquet")
    return {name: len(df) for name, df in tables.items()}


def build_feature_store() -> pd.DataFrame:
    df = pd.read_parquet(GOLD_DIR / "student_features.parquet")
    _safe_write_parquet(df, FEATURES_DIR / "student_features.parquet")
    return df


def run_full_pipeline(seed: int = 42) -> dict:
    ensure_directories()
    clean_generated_data()
    ensure_directories()
    source_counts = safe_generate_source_data(seed)
    bronze_counts = load_to_bronze()
    dq_bronze = run_data_quality_checks("bronze")
    silver_counts = transform_bronze_to_silver()
    dq_silver = run_data_quality_checks("silver")
    gold_counts = transform_silver_to_gold()
    features = build_feature_store()
    lineage = build_lakehouse_lineage()
    from src.warehouse import load_to_duckdb
    load_to_duckdb()
    return {
        "source": source_counts,
        "bronze": bronze_counts,
        "silver": silver_counts,
        "gold": gold_counts,
        "features_rows": len(features),
        "lineage_rows": len(lineage),
        "dq_checks": len(dq_bronze) + len(dq_silver),
    }

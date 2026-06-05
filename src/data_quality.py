from __future__ import annotations

import pandas as pd

from src.config import BRONZE_DIR, LMS_EVENT_TYPES, LOGS_DIR, ROOM_EVENT_TYPES, SILVER_DIR, get_table_path, ensure_directories


def _read(layer: str, table: str) -> pd.DataFrame:
    directory = BRONZE_DIR if layer == "bronze" else SILVER_DIR
    path = get_table_path(directory, table)
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_parquet(path)
    except Exception:
        return pd.DataFrame()


def _row(check_name: str, table_name: str, layer: str, failed_rows: int, explanation: str) -> dict:
    return {
        "check_name": check_name,
        "table_name": table_name,
        "layer": layer,
        "status": "PASS" if int(failed_rows) == 0 else "FAIL",
        "failed_rows": int(failed_rows),
        "explanation_ru": explanation,
    }


def run_data_quality_checks(layer: str = "bronze") -> pd.DataFrame:
    ensure_directories()
    rows = []

    students = _read(layer, "students")
    if not students.empty:
        rows += [
            _row("student_id not null", "students", layer, students["student_id"].isna().sum() + (students["student_id"].astype(str).str.strip() == "").sum(), "Идентификатор студента должен быть заполнен."),
            _row("student_id unique", "students", layer, students.duplicated("student_id").sum(), "Идентификатор студента должен быть уникальным."),
            _row("full_name not null", "students", layer, students["full_name"].isna().sum() + (students["full_name"].astype(str).str.strip() == "").sum(), "ФИО студента должно быть заполнено."),
        ]

    grades = _read(layer, "grades")
    if not grades.empty:
        rows += [
            _row("grade_id unique", "grades", layer, grades.duplicated("grade_id").sum(), "Идентификатор оценки должен быть уникальным."),
            _row("student_id not null", "grades", layer, grades["student_id"].isna().sum(), "В оценке должен быть указан студент."),
            _row("course_id not null", "grades", layer, grades["course_id"].isna().sum(), "В оценке должен быть указан курс."),
            _row("grade between 0 and 100", "grades", layer, (~pd.to_numeric(grades["grade"], errors="coerce").between(0, 100)).sum(), "Оценка должна находиться в диапазоне от 0 до 100."),
        ]

    assignments = _read(layer, "assignments")
    if not assignments.empty:
        submitted_valid = assignments["submitted"].isin([True, False, "True", "False", 1, 0])
        rows += [
            _row("assignment_id unique", "assignments", layer, assignments.duplicated("assignment_id").sum(), "Идентификатор задания должен быть уникальным."),
            _row("student_id not null", "assignments", layer, assignments["student_id"].isna().sum(), "В задании должен быть указан студент."),
            _row("score between 0 and 100", "assignments", layer, (~pd.to_numeric(assignments["score"], errors="coerce").between(0, 100)).sum(), "Балл за задание должен находиться в диапазоне от 0 до 100."),
            _row("submitted valid boolean", "assignments", layer, (~submitted_valid).sum(), "Признак сдачи задания должен быть булевым."),
        ]

    lms = _read(layer, "lms_activity")
    if not lms.empty:
        rows += [
            _row("activity_id unique", "lms_activity", layer, lms.duplicated("activity_id").sum(), "Идентификатор LMS-события должен быть уникальным."),
            _row("student_id not null", "lms_activity", layer, lms["student_id"].isna().sum(), "В LMS-событии должен быть указан студент."),
            _row("duration_minutes between 1 and 180", "lms_activity", layer, (~pd.to_numeric(lms["duration_minutes"], errors="coerce").between(1, 180)).sum(), "Длительность LMS-сессии должна быть от 1 до 180 минут."),
            _row("event_type valid", "lms_activity", layer, (~lms["event_type"].isin(LMS_EVENT_TYPES)).sum(), "Тип LMS-события должен входить в справочник допустимых значений."),
        ]

    rooms = _read(layer, "rooms")
    if not rooms.empty:
        rows += [
            _row("room_id unique", "rooms", layer, rooms.duplicated("room_id").sum(), "Идентификатор аудитории должен быть уникальным."),
            _row("capacity > 0", "rooms", layer, (pd.to_numeric(rooms["capacity"], errors="coerce") <= 0).sum(), "Вместимость аудитории должна быть положительной."),
        ]

    room_events = _read(layer, "room_events")
    if not room_events.empty:
        rows += [
            _row("room_event_id unique", "room_events", layer, room_events.duplicated("room_event_id").sum(), "Идентификатор события аудитории должен быть уникальным."),
            _row("student_id not null", "room_events", layer, room_events["student_id"].isna().sum(), "В событии аудитории должен быть указан студент."),
            _row("event_type valid", "room_events", layer, (~room_events["event_type"].isin(ROOM_EVENT_TYPES)).sum(), "Тип события аудитории должен входить в справочник допустимых значений."),
        ]

    report = pd.DataFrame(rows, columns=["check_name", "table_name", "layer", "status", "failed_rows", "explanation_ru"])
    path = LOGS_DIR / "data_quality_report.parquet"
    if path.exists():
        old = pd.read_parquet(path)
        old = old[old["layer"] != layer]
        report = pd.concat([old, report], ignore_index=True)
    report.to_parquet(path, index=False)
    pd.read_parquet(path)
    return report

from __future__ import annotations

import pandas as pd

from src.warehouse import run_query


def _where(alias: str = "", faculty: str = "Все", group: str = "Все") -> tuple[str, list]:
    prefix = f"{alias}." if alias else ""
    clauses, params = [], []
    if faculty != "Все":
        clauses.append(f"{prefix}faculty = ?")
        params.append(faculty)
    if group != "Все":
        clauses.append(f"{prefix}group_name = ?")
        params.append(group)
    return (" WHERE " + " AND ".join(clauses) if clauses else "", params)


def _date_clause(column: str, date_range) -> tuple[str, list]:
    if not date_range or len(date_range) != 2:
        return "", []
    return f" AND CAST({column} AS DATE) BETWEEN ? AND ?", [str(date_range[0]), str(date_range[1])]


def get_kpi_summary(faculty="Все", group="Все", date_range=None):
    where, params = _where("p", faculty, group)
    sql = f"""
        SELECT COUNT(*) AS students_count,
               COALESCE(AVG(p.avg_grade), 0) AS avg_grade,
               COALESCE(SUM(p.risk_flag), 0) AS risk_students_count,
               COALESCE(AVG(p.risk_flag), 0) AS risk_students_share,
               COALESCE(AVG(p.completion_rate), 0) AS avg_completion_rate,
               COALESCE(AVG(e.engagement_score), 0) AS avg_engagement_score
        FROM student_performance_gold p
        LEFT JOIN lms_engagement_gold e ON p.student_id = e.student_id
        {where}
    """
    df = run_query(sql, tuple(params))
    return df.iloc[0].to_dict() if not df.empty else {"students_count": 0, "avg_grade": 0, "risk_students_count": 0, "risk_students_share": 0, "avg_completion_rate": 0, "avg_engagement_score": 0}


def get_faculty_metrics():
    return run_query("SELECT * FROM faculty_performance_gold ORDER BY faculty")


def get_group_metrics(faculty="Все"):
    if faculty == "Все":
        return run_query("SELECT * FROM group_performance_gold ORDER BY faculty, group_name")
    return run_query("SELECT * FROM group_performance_gold WHERE faculty = ? ORDER BY group_name", (faculty,))


def get_student_details(faculty="Все", group="Все"):
    where, params = _where("", faculty, group)
    return run_query(f"SELECT * FROM student_performance_gold {where} ORDER BY avg_grade DESC", tuple(params))


def get_risk_students(faculty="Все", group="Все"):
    where, params = _where("", faculty, group)
    clause = where + (" AND " if where else " WHERE ") + "risk_flag = 1"
    return run_query(f"SELECT * FROM student_performance_gold {clause} ORDER BY avg_grade ASC", tuple(params))


def get_feature_store_preview(faculty="Все", group="Все", limit=50):
    where, params = _where("", faculty, group)
    params.append(int(limit))
    return run_query(f"SELECT * FROM student_features {where} ORDER BY risk_flag DESC, avg_grade ASC LIMIT ?", tuple(params))


def get_lms_metrics(faculty="Все", group="Все", date_range=None):
    where, params = _where("s", faculty, group)
    date_sql, date_params = _date_clause("l.event_time", date_range)
    if date_sql:
        where = where + date_sql if where else " WHERE " + date_sql[5:]
        params += date_params
    sql = f"""
        SELECT s.student_id, s.faculty, s.group_name,
               COUNT(l.activity_id) AS total_lms_events,
               SUM(CASE WHEN l.event_type = 'Вход в LMS' THEN 1 ELSE 0 END) AS login_count,
               SUM(CASE WHEN l.event_type = 'Просмотр курса' THEN 1 ELSE 0 END) AS course_view_count,
               SUM(CASE WHEN l.event_type = 'Скачивание материала' THEN 1 ELSE 0 END) AS material_download_count,
               SUM(CASE WHEN l.event_type = 'Отправка задания' THEN 1 ELSE 0 END) AS assignment_submit_count,
               SUM(CASE WHEN l.event_type = 'Сообщение на форуме' THEN 1 ELSE 0 END) AS forum_post_count,
               COALESCE(SUM(l.duration_minutes), 0) AS total_duration_minutes,
               MAX(e.engagement_score) AS engagement_score
        FROM student_features s
        LEFT JOIN lms_activity_silver l ON s.student_id = l.student_id
        LEFT JOIN lms_engagement_gold e ON s.student_id = e.student_id
        {where}
        GROUP BY s.student_id, s.faculty, s.group_name
        ORDER BY engagement_score DESC
    """
    return run_query(sql, tuple(params))


def get_room_utilization():
    return run_query("SELECT * FROM room_utilization_gold ORDER BY utilization_rate DESC")


def get_data_quality_report():
    df = run_query("SELECT *, CASE WHEN status = 'PASS' THEN 'Пройдено' ELSE 'Ошибка обнаружена' END AS status_ru FROM data_quality_report ORDER BY layer, table_name, check_name")
    return df


def get_bronze_silver_counts():
    return run_query("SELECT * FROM bronze_silver_row_counts ORDER BY table_name")


def get_lakehouse_lineage():
    return run_query("SELECT * FROM lakehouse_lineage ORDER BY source_table")


def get_streaming_events(faculty="Все", group="Все", date_range=None, limit=20):
    where, params = _where("", faculty, group)
    date_sql, date_params = _date_clause("event_ts", date_range)
    if date_sql:
        where = where + date_sql if where else " WHERE " + date_sql[5:]
        params += date_params
    params.append(int(limit))
    return run_query(f"SELECT * FROM streaming_events {where} ORDER BY event_ts DESC LIMIT ?", tuple(params))


def get_streaming_metrics(faculty="Все", group="Все", date_range=None):
    where, params = _where("", faculty, group)
    date_sql, date_params = _date_clause("event_ts", date_range)
    if faculty == "Все" and group == "Все" and not date_range:
        latest = run_query("""
            SELECT metric_name, metric_value, calculated_at FROM streaming_metrics
            QUALIFY calculated_at = MAX(calculated_at) OVER ()
        """)
        return latest
    if date_sql:
        where = where + date_sql if where else " WHERE " + date_sql[5:]
        params += date_params
    events = run_query(f"SELECT * FROM streaming_events {where}", tuple(params))
    now = pd.Timestamp.now()
    if events.empty:
        return pd.DataFrame({"metric_name": ["events_per_minute", "active_students_last_5_min", "assignment_submissions_last_5_min", "building_entries_last_5_min"], "metric_value": [0, 0, 0, 0], "calculated_at": [now] * 4})
    events["event_ts"] = pd.to_datetime(events["event_ts"])
    recent = events[events["event_ts"] >= now - pd.Timedelta(minutes=5)]
    span = max((events["event_ts"].max() - events["event_ts"].min()).total_seconds() / 60, 1)
    return pd.DataFrame({
        "metric_name": ["events_per_minute", "active_students_last_5_min", "assignment_submissions_last_5_min", "building_entries_last_5_min"],
        "metric_value": [round(len(events) / span, 2), recent["student_id"].nunique(), (recent["event_type"] == "Отправка задания").sum(), (recent["event_type"] == "Вход в корпус").sum()],
        "calculated_at": [now] * 4,
    })

from __future__ import annotations

import pandas as pd

from src.config import LOGS_DIR, ensure_directories


def build_lakehouse_lineage() -> pd.DataFrame:
    ensure_directories()
    rows = [
        ["Приёмная комиссия", "students", "bronze/students.parquet", "silver/students.parquet", "student_performance_gold", "расчёт состава студентов и фильтров аналитики"],
        ["Учебный каталог", "courses", "bronze/courses.parquet", "silver/courses.parquet", "student_performance_gold", "обогащение учебных результатов курсами"],
        ["Электронный журнал", "grades", "bronze/grades.parquet", "silver/grades.parquet", "student_performance_gold", "расчёт успеваемости"],
        ["Система заданий", "assignments", "bronze/assignments.parquet", "silver/assignments.parquet", "student_features", "формирование признаков студентов"],
        ["LMS", "lms_activity", "bronze/lms_activity.parquet", "silver/lms_activity.parquet", "lms_engagement_gold", "анализ вовлечённости студентов"],
        ["Система кампуса", "buildings", "bronze/buildings.parquet", "silver/buildings.parquet", "room_utilization_gold", "обогащение аудиторного фонда корпусами"],
        ["Система кампуса", "rooms", "bronze/rooms.parquet", "silver/rooms.parquet", "room_utilization_gold", "анализ аудиторного фонда"],
        ["Система кампуса", "room_events", "bronze/room_events.parquet", "silver/room_events.parquet", "room_utilization_gold", "анализ загрузки аудиторий"],
    ]
    df = pd.DataFrame(rows, columns=["source_system", "source_table", "bronze_layer", "silver_layer", "gold_table", "business_purpose"])
    path = LOGS_DIR / "lakehouse_lineage.parquet"
    df.to_parquet(path, index=False)
    pd.read_parquet(path)
    return df

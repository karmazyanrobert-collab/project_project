from __future__ import annotations

import random
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from faker import Faker

from src.config import (
    EXPECTED_SOURCE_COLUMNS,
    FACULTIES,
    GROUP_CODES,
    LMS_EVENT_TYPES,
    ROOM_EVENT_TYPES,
    SOURCE_DIR,
    ensure_directories,
)

COURSE_NAMES = [
    "Базы данных", "Алгоритмы", "Математический анализ", "Статистика", "Эконометрика",
    "Финансовый учёт", "Маркетинг", "Управление проектами", "Гражданское право", "Теория государства",
    "Сопротивление материалов", "Проектирование систем", "Информационная безопасность", "Аналитика данных",
    "Операционный менеджмент", "Логистика", "Корпоративные финансы", "Налоговое право", "Программная инженерия",
    "Архитектура компьютеров", "Машинное обучение", "Деловые коммуникации", "Стратегический менеджмент",
    "Трудовое право", "Инженерная графика", "Термодинамика", "Социология", "Иностранный язык",
    "Теория вероятностей", "Исследование операций",
]


def _recent_date(rng: random.Random, days: int = 120) -> datetime:
    return datetime.now() - timedelta(days=rng.randint(0, days), hours=rng.randint(0, 23), minutes=rng.randint(0, 59))


def _save_and_validate(table_name: str, df: pd.DataFrame) -> None:
    path = SOURCE_DIR / f"{table_name}.parquet"
    expected = EXPECTED_SOURCE_COLUMNS[table_name]
    for _ in range(2):
        df.to_parquet(path, index=False)
        try:
            loaded = pd.read_parquet(path)
            if path.exists() and path.stat().st_size > 0 and not loaded.empty and set(expected).issubset(loaded.columns):
                return
        except Exception:
            pass
        if path.exists():
            path.unlink()
    raise RuntimeError(f"Не удалось корректно сохранить parquet-файл источника: {table_name}")


def generate_source_data(seed: int = 42) -> dict:
    ensure_directories()
    rng = random.Random(seed)
    np.random.seed(seed)
    fake = Faker("ru_RU")
    Faker.seed(seed)

    profiles = {
        "Информационные технологии": {"grade": 78, "score": 80, "submit": 0.78, "activity": 1.25},
        "Экономика": {"grade": 70, "score": 72, "submit": 0.68, "activity": 1.00},
        "Менеджмент": {"grade": 74, "score": 75, "submit": 0.72, "activity": 0.95},
        "Право": {"grade": 66, "score": 68, "submit": 0.60, "activity": 0.80},
        "Инженерия": {"grade": 62, "score": 64, "submit": 0.58, "activity": 0.90},
    }

    students = []
    idx = 1
    all_groups = [(faculty, group) for faculty in FACULTIES for group in GROUP_CODES[faculty]]
    base_group_counts = {group: 33 for _, group in all_groups}
    for _, group in all_groups[:5]:
        base_group_counts[group] += 1
    for faculty, group in all_groups:
        for _ in range(base_group_counts[group]):
            students.append({
                "student_id": f"ST{idx:04d}",
                "full_name": fake.name(),
                "faculty": faculty,
                "group_name": group,
                "enrollment_year": rng.choice([2021, 2022, 2023, 2024, 2025]),
                "status": rng.choices(["Учится", "Академический отпуск", "Переведён"], weights=[0.91, 0.05, 0.04])[0],
            })
            idx += 1
    students_df = pd.DataFrame(students).sample(frac=1, random_state=seed).reset_index(drop=True)
    students_df.loc[0, "full_name"] = ""
    students_df.loc[1, "student_id"] = students_df.loc[2, "student_id"]

    courses = []
    for i in range(30):
        courses.append({
            "course_id": f"CRS{i + 1:03d}",
            "course_name": COURSE_NAMES[i],
            "faculty": FACULTIES[i % len(FACULTIES)],
            "credits": rng.choice([3, 4, 5, 6]),
        })
    courses_df = pd.DataFrame(courses)

    valid_students = students_df[students_df["student_id"].str.startswith("ST", na=False)].drop_duplicates("student_id")
    student_records = valid_students.to_dict("records")
    course_ids = courses_df["course_id"].tolist()

    grades = []
    for i in range(5000):
        st = rng.choice(student_records)
        profile = profiles[st["faculty"]]
        group_offset = (int(st["group_name"].split("-")[1]) % 10 - 2) * 2
        grade = float(np.clip(np.random.normal(profile["grade"] + group_offset, 14), 25, 100))
        grades.append({
            "grade_id": f"GR{i + 1:05d}",
            "student_id": st["student_id"],
            "course_id": rng.choice(course_ids),
            "grade": round(grade, 1),
            "grade_date": _recent_date(rng).date().isoformat(),
        })
    grades_df = pd.DataFrame(grades)
    grades_df.loc[0, "grade"] = -10
    grades_df.loc[1, "grade"] = 120
    grades_df.loc[2, "grade_id"] = grades_df.loc[3, "grade_id"]

    assignments = []
    for i in range(4000):
        st = rng.choice(student_records)
        profile = profiles[st["faculty"]]
        submitted = rng.random() < profile["submit"]
        deadline = _recent_date(rng).date()
        score = float(np.clip(np.random.normal(profile["score"], 16), 0, 100)) if submitted else 0.0
        assignments.append({
            "assignment_id": f"ASG{i + 1:05d}",
            "student_id": st["student_id"],
            "course_id": rng.choice(course_ids),
            "assignment_name": f"Практическая работа {rng.randint(1, 12)}",
            "submitted": submitted,
            "score": round(score, 1),
            "deadline": deadline.isoformat(),
            "submitted_at": (deadline + timedelta(days=rng.randint(-5, 3))).isoformat() if submitted else None,
        })
    assignments_df = pd.DataFrame(assignments)
    assignments_df.loc[0, "score"] = 130
    assignments_df.loc[1, "assignment_id"] = assignments_df.loc[2, "assignment_id"]

    lms = []
    for i in range(8000):
        st = rng.choice(student_records)
        profile = profiles[st["faculty"]]
        duration = int(np.clip(np.random.exponential(22 * profile["activity"]) + 2, 1, 180))
        lms.append({
            "activity_id": f"LMS{i + 1:05d}",
            "student_id": st["student_id"],
            "event_type": rng.choice(LMS_EVENT_TYPES),
            "event_time": _recent_date(rng).isoformat(timespec="seconds"),
            "duration_minutes": duration,
        })
    lms_df = pd.DataFrame(lms)
    lms_df.loc[0, "duration_minutes"] = 300
    lms_df.loc[1, "duration_minutes"] = -5
    lms_df.loc[2, "event_type"] = "Неизвестное событие"

    buildings_df = pd.DataFrame([
        {"building_id": f"B{i + 1:02d}", "building_name": name}
        for i, name in enumerate(["Главный корпус", "Лабораторный корпус", "Библиотека", "Спортивный центр", "Инженерный корпус"])
    ])

    rooms = []
    room_types = ["Лекционная", "Компьютерный класс", "Лаборатория", "Семинарская", "Коворкинг"]
    for i in range(50):
        b = buildings_df.iloc[i % len(buildings_df)]
        rooms.append({
            "room_id": f"R{i + 1:03d}",
            "building_id": b["building_id"],
            "room_type": rng.choice(room_types),
            "capacity": rng.choice([24, 30, 36, 48, 60, 90]),
        })
    rooms_df = pd.DataFrame(rooms)
    rooms_df.loc[0, "capacity"] = 0
    rooms_df.loc[1, "capacity"] = -10

    room_lookup = rooms_df.merge(buildings_df, on="building_id").to_dict("records")
    room_events = []
    for i in range(5000):
        st = rng.choice(student_records)
        room = rng.choice(room_lookup)
        room_events.append({
            "room_event_id": f"REV{i + 1:05d}",
            "student_id": st["student_id"],
            "room_id": room["room_id"],
            "building_id": room["building_id"],
            "event_type": rng.choice(ROOM_EVENT_TYPES),
            "event_time": _recent_date(rng).isoformat(timespec="seconds"),
        })
    room_events_df = pd.DataFrame(room_events)
    room_events_df.loc[0, "event_type"] = "Некорректное событие"

    tables = {
        "students": students_df, "courses": courses_df, "grades": grades_df, "assignments": assignments_df,
        "lms_activity": lms_df, "buildings": buildings_df, "rooms": rooms_df, "room_events": room_events_df,
    }
    for name, df in tables.items():
        _save_and_validate(name, df)
    return {name: len(df) for name, df in tables.items()}

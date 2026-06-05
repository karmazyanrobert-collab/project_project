from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
SOURCE_DIR = DATA_DIR / "source"
BRONZE_DIR = DATA_DIR / "bronze"
SILVER_DIR = DATA_DIR / "silver"
GOLD_DIR = DATA_DIR / "gold"
FEATURES_DIR = DATA_DIR / "features"
LOGS_DIR = DATA_DIR / "logs"
EVENTS_DIR = DATA_DIR / "events"
WAREHOUSE_PATH = DATA_DIR / "warehouse.duckdb"

EXPECTED_TABLES = [
    "students", "courses", "grades", "assignments", "lms_activity",
    "buildings", "rooms", "room_events",
]

EXPECTED_SOURCE_COLUMNS = {
    "students": ["student_id", "full_name", "faculty", "group_name", "enrollment_year", "status"],
    "courses": ["course_id", "course_name", "faculty", "credits"],
    "grades": ["grade_id", "student_id", "course_id", "grade", "grade_date"],
    "assignments": ["assignment_id", "student_id", "course_id", "assignment_name", "submitted", "score", "deadline", "submitted_at"],
    "lms_activity": ["activity_id", "student_id", "event_type", "event_time", "duration_minutes"],
    "buildings": ["building_id", "building_name"],
    "rooms": ["room_id", "building_id", "room_type", "capacity"],
    "room_events": ["room_event_id", "student_id", "room_id", "building_id", "event_type", "event_time"],
}

FACULTIES = ["Информационные технологии", "Экономика", "Менеджмент", "Право", "Инженерия"]
GROUP_PREFIXES = {
    "Информационные технологии": "ИТ",
    "Экономика": "ЭК",
    "Менеджмент": "МН",
    "Право": "ПР",
    "Инженерия": "ИНЖ",
}
GROUP_CODES = {
    "Информационные технологии": ["ИТ-101", "ИТ-102", "ИТ-103"],
    "Экономика": ["ЭК-201", "ЭК-202", "ЭК-203"],
    "Менеджмент": ["МН-301", "МН-302", "МН-303"],
    "Право": ["ПР-401", "ПР-402", "ПР-403"],
    "Инженерия": ["ИНЖ-501", "ИНЖ-502", "ИНЖ-503"],
}
LMS_EVENT_TYPES = ["Вход в LMS", "Просмотр курса", "Скачивание материала", "Отправка задания", "Сообщение на форуме"]
ROOM_EVENT_TYPES = ["Вход в аудиторию", "Выход из аудитории"]
STREAM_EVENT_TYPES = ["Вход в LMS", "Отправка задания", "Просмотр материала", "Вход в корпус", "Выход из корпуса"]

DIRECTORIES = [DATA_DIR, SOURCE_DIR, BRONZE_DIR, SILVER_DIR, GOLD_DIR, FEATURES_DIR, LOGS_DIR, EVENTS_DIR]


def ensure_directories() -> None:
    for directory in DIRECTORIES:
        directory.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / ".gitkeep").touch(exist_ok=True)


def get_table_path(layer_dir: Path, table_name: str) -> Path:
    return layer_dir / f"{table_name}.parquet"

from __future__ import annotations

import pandas as pd

from src.config import BRONZE_DIR, EXPECTED_TABLES, GOLD_DIR, LOGS_DIR, SILVER_DIR, SOURCE_DIR, WAREHOUSE_PATH, get_table_path
from src.pipeline import validate_source_files
from src.warehouse import WAREHOUSE_TABLES, run_query


def _status(ok: bool, details: str, warn: bool = False) -> dict:
    return {"Статус": "ОК" if ok else ("Предупреждение" if warn else "Ошибка"), "Детали": details}


def _parquet_layer_valid(directory, tables=None) -> bool:
    try:
        paths = [get_table_path(directory, t) for t in tables] if tables else list(directory.glob("*.parquet"))
        if not paths:
            return False
        for path in paths:
            if not path.exists() or path.stat().st_size == 0:
                return False
            if pd.read_parquet(path).empty:
                return False
        return True
    except Exception:
        return False


def get_startup_diagnostics() -> pd.DataFrame:
    checks = []
    def add(name, ok, details, warn=False):
        row = _status(ok, details, warn)
        row["Проверка"] = name
        checks.append(row)

    add("warehouse.duckdb существует", WAREHOUSE_PATH.exists(), str(WAREHOUSE_PATH.relative_to(WAREHOUSE_PATH.parents[1])) if WAREHOUSE_PATH.exists() else "Файл будет создан пайплайном")
    existing = set(run_query("SHOW TABLES").iloc[:, 0].tolist()) if WAREHOUSE_PATH.exists() and not run_query("SHOW TABLES").empty else set()
    add("обязательные DuckDB таблицы существуют", set(WAREHOUSE_TABLES).issubset(existing), f"Найдено таблиц: {len(existing)}")
    sp = run_query("SELECT COUNT(*) AS cnt FROM student_performance_gold")
    add("student_performance_gold не пустая", not sp.empty and sp.loc[0, "cnt"] > 0, "Витрина успеваемости содержит записи" if not sp.empty else "Таблица не прочитана")
    sf = run_query("SELECT COUNT(*) AS cnt FROM student_features")
    add("student_features не пустая", not sf.empty and sf.loc[0, "cnt"] > 0, "Витрина признаков содержит записи" if not sf.empty else "Таблица не прочитана")
    add("data_quality_report существует", (LOGS_DIR / "data_quality_report.parquet").exists(), "Отчёт контроля качества")
    add("lakehouse_lineage существует", (LOGS_DIR / "lakehouse_lineage.parquet").exists(), "Lineage-таблица")
    se = run_query("SELECT COUNT(*) AS cnt FROM streaming_events")
    add("streaming_events существует", "streaming_events" in existing, "Таблица потоковых событий")
    add("streaming_events не пустая", not se.empty and se.loc[0, "cnt"] > 0, "Потоковые события загружены" if not se.empty else "События будут сформированы dashboard", warn=True)
    add("streaming_metrics существует", "streaming_metrics" in existing, "Таблица оперативных метрик")
    add("source parquet files valid", validate_source_files(), "Source-файлы читаются и содержат ожидаемые колонки")
    add("bronze parquet files valid", _parquet_layer_valid(BRONZE_DIR, EXPECTED_TABLES), "Bronze-файлы читаются")
    add("silver parquet files valid", _parquet_layer_valid(SILVER_DIR, EXPECTED_TABLES), "Silver-файлы читаются")
    add("gold parquet files valid", _parquet_layer_valid(GOLD_DIR), "Gold-витрины читаются")
    add("Bronze-папка существует", BRONZE_DIR.exists(), "data/bronze")
    add("Silver-папка существует", SILVER_DIR.exists(), "data/silver")
    add("Gold-папка существует", GOLD_DIR.exists(), "data/gold")
    return pd.DataFrame(checks)[["Проверка", "Статус", "Детали"]]

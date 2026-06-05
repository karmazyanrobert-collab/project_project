from __future__ import annotations

import pandas as pd

from src.config import BRONZE_DIR, EXPECTED_TABLES, GOLD_DIR, SILVER_DIR, SOURCE_DIR, WAREHOUSE_PATH, get_table_path
from src.diagnostics import get_startup_diagnostics
from src.lakehouse import build_lakehouse_lineage
from src.pipeline import run_full_pipeline, validate_source_files
from src.semantic_layer import get_feature_store_preview, get_kpi_summary, get_student_details
from src.streaming_demo import generate_streaming_events
from src.warehouse import run_query


def test_pipeline_creates_warehouse():
    run_full_pipeline()
    assert WAREHOUSE_PATH.exists()


def test_layer_directories_created():
    assert BRONZE_DIR.exists()
    assert SILVER_DIR.exists()
    assert GOLD_DIR.exists()


def test_source_parquet_files_valid():
    assert validate_source_files()
    for table in EXPECTED_TABLES:
        assert not pd.read_parquet(get_table_path(SOURCE_DIR, table)).empty


def test_corrupted_source_parquet_is_recreated():
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    get_table_path(SOURCE_DIR, "students").write_text("not a parquet", encoding="utf-8")
    run_full_pipeline()
    students = pd.read_parquet(get_table_path(SOURCE_DIR, "students"))
    assert not students.empty
    assert validate_source_files()


def test_gold_tables_not_empty():
    for name in ["student_performance_gold", "faculty_performance_gold", "group_performance_gold", "lms_engagement_gold", "room_utilization_gold"]:
        assert not pd.read_parquet(GOLD_DIR / f"{name}.parquet").empty


def test_student_features_exists():
    path = GOLD_DIR / "student_features.parquet"
    assert path.exists()
    assert not pd.read_parquet(path).empty


def test_data_quality_report_contains_pass_and_fail():
    dq = run_query("SELECT * FROM data_quality_report")
    assert {"PASS", "FAIL"}.issubset(set(dq["status"]))


def test_semantic_layer_returns_kpi():
    kpi = get_kpi_summary()
    assert kpi["students_count"] > 0
    assert kpi["avg_grade"] > 0


def test_faculty_filter_changes_rows():
    all_rows = get_student_details()
    faculty = all_rows["faculty"].iloc[0]
    filtered = get_student_details(faculty=faculty)
    assert 0 < len(filtered) < len(all_rows)
    assert set(filtered["faculty"]) == {faculty}


def test_group_filter_changes_rows():
    all_rows = get_student_details()
    row = all_rows.iloc[0]
    filtered = get_student_details(faculty=row["faculty"], group=row["group_name"])
    assert 0 < len(filtered) < len(all_rows)
    assert set(filtered["group_name"]) == {row["group_name"]}


def test_generate_streaming_events_creates_events():
    before = run_query("SELECT COUNT(*) AS cnt FROM streaming_events")
    before_count = int(before.loc[0, "cnt"]) if not before.empty else 0
    generate_streaming_events(20)
    after = run_query("SELECT COUNT(*) AS cnt FROM streaming_events")
    assert int(after.loc[0, "cnt"]) >= before_count + 20


def test_lakehouse_lineage_created():
    lineage = build_lakehouse_lineage()
    assert not lineage.empty
    assert {"source_system", "source_table", "bronze_layer", "silver_layer", "gold_table", "business_purpose"}.issubset(lineage.columns)


def test_startup_diagnostics_status_values():
    diag = get_startup_diagnostics()
    assert not diag.empty
    assert set(diag["Статус"]).issubset({"ОК", "Предупреждение", "Ошибка"})


def test_feature_store_preview_filtered():
    rows = get_feature_store_preview(limit=10)
    assert len(rows) <= 10

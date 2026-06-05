from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from pyarrow.lib import ArrowInvalid

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import BRONZE_DIR, DATA_DIR, GOLD_DIR, SILVER_DIR, WAREHOUSE_PATH, ensure_directories
from src.diagnostics import get_startup_diagnostics
from src.pipeline import clean_generated_data, run_full_pipeline
from src.semantic_layer import (
    get_bronze_silver_counts, get_data_quality_report, get_faculty_metrics, get_feature_store_preview,
    get_group_metrics, get_kpi_summary, get_lakehouse_lineage, get_lms_metrics, get_risk_students,
    get_room_utilization, get_streaming_events, get_streaming_metrics,
    get_student_details,
)
from src.streaming_demo import generate_streaming_events
from src.warehouse import is_warehouse_ready, run_query

st.set_page_config(page_title="University Data Platform", page_icon="🎓", layout="wide")


def rebuild_pipeline(message: str = "Пайплайн выполняет загрузку, контроль качества, очистку и построение витрин.") -> None:
    with st.spinner(message):
        try:
            if WAREHOUSE_PATH.exists():
                WAREHOUSE_PATH.unlink(missing_ok=True)
            clean_generated_data()
            run_full_pipeline()
            st.success("Пайплайн успешно выполнен. Данные, витрины и warehouse пересозданы.")
        except ArrowInvalid:
            st.warning("Обнаружен некорректный parquet-файл. Данные очищаются и создаются заново.")
            clean_generated_data()
            run_full_pipeline()
            st.success("Данные пересозданы после проверки parquet-файлов.")
        except Exception as exc:
            st.error(f"Пайплайн не завершён: {exc}")
            st.stop()


def bootstrap() -> None:
    ensure_directories()
    if not is_warehouse_ready():
        rebuild_pipeline("Готовится аналитическое хранилище: source, Bronze, Silver, Gold, Feature Store и DuckDB.")
    events_count = run_query("SELECT COUNT(*) AS cnt FROM streaming_events")
    if events_count.empty or int(events_count.loc[0, "cnt"]) == 0:
        generate_streaming_events(200)


def metric_card(label: str, value, suffix: str = ""):
    if isinstance(value, float):
        st.metric(label, f"{value:,.2f}{suffix}".replace(",", " "))
    else:
        st.metric(label, f"{int(value):,}{suffix}".replace(",", " "))


def layer_files_table() -> pd.DataFrame:
    rows = []
    purposes = {
        "students": "студенты", "courses": "курсы", "grades": "оценки", "assignments": "задания",
        "lms_activity": "активность LMS", "buildings": "корпуса", "rooms": "аудитории", "room_events": "события аудиторий",
        "student_performance_gold": "успеваемость студентов", "faculty_performance_gold": "метрики факультетов",
        "group_performance_gold": "метрики групп", "lms_engagement_gold": "вовлечённость LMS",
        "room_utilization_gold": "загрузка аудиторий", "student_features": "признаки студентов",
    }
    for layer, directory in [("Bronze", BRONZE_DIR), ("Silver", SILVER_DIR), ("Gold", GOLD_DIR)]:
        for path in sorted(directory.glob("*.parquet")):
            try:
                count = len(pd.read_parquet(path))
            except Exception:
                count = 0
            rows.append({"слой": layer, "файл": path.name, "количество строк": count, "назначение": purposes.get(path.stem, "аналитический набор данных")})
    return pd.DataFrame(rows)


bootstrap()

st.title("University Data Platform")
st.subheader("Доменно-ориентированная аналитическая платформа университета")

with st.sidebar:
    st.header("Управление")
    if st.button("Запустить / пересоздать пайплайн", use_container_width=True):
        rebuild_pipeline()
        st.rerun()
    if st.button("Сгенерировать потоковые события", use_container_width=True):
        generate_streaming_events(200)
        st.success("Потоковые события добавлены в аналитическое хранилище.")
        st.rerun()
    if st.button("Обновить дашборд", use_container_width=True):
        st.rerun()

    students_all = get_student_details()
    faculties = ["Все"] + sorted(students_all["faculty"].dropna().unique().tolist()) if not students_all.empty else ["Все"]
    faculty = st.selectbox("Факультет", faculties)
    group_source = students_all if faculty == "Все" else students_all[students_all["faculty"] == faculty]
    groups = ["Все"] + sorted(group_source["group_name"].dropna().unique().tolist()) if not group_source.empty else ["Все"]
    group = st.selectbox("Группа", groups)
    today = date.today()
    date_range = st.date_input("Диапазон дат", value=(today - timedelta(days=30), today), min_value=today - timedelta(days=120), max_value=today)
    if not isinstance(date_range, tuple) or len(date_range) != 2:
        date_range = (today - timedelta(days=30), today)

    kpi_sidebar = get_kpi_summary(faculty, group, date_range)
    st.markdown("### Текущий фильтр")
    st.write(f"Факультет = {faculty}")
    st.write(f"Группа = {group}")
    st.write(f"Даты = {date_range[0]} — {date_range[1]}")
    st.write(f"Количество студентов после фильтрации = {int(kpi_sidebar['students_count'])}")

kpi = get_kpi_summary(faculty, group, date_range)
tabs = st.tabs(["Обзор", "Lakehouse", "Качество данных", "Feature Store", "Потоковая аналитика", "Drill-down аналитика", "Диагностика запуска", "Документация"])

with tabs[0]:
    st.markdown("### Архитектурная схема")
    st.info("Источники данных → Bronze → Data Quality → Silver → Gold → Feature Store → DuckDB → Semantic Layer → Dashboard")
    cols = st.columns(6)
    with cols[0]: metric_card("Всего студентов", kpi["students_count"])
    with cols[1]: metric_card("Средний балл", kpi["avg_grade"])
    with cols[2]: metric_card("Студентов в группе риска", kpi["risk_students_count"])
    with cols[3]: metric_card("Доля риска", kpi["risk_students_share"] * 100, "%")
    with cols[4]: metric_card("Средняя доля выполненных заданий", kpi["avg_completion_rate"] * 100, "%")
    with cols[5]: metric_card("Средний индекс вовлечённости", kpi["avg_engagement_score"])

    if faculty == "Все":
        fm = get_faculty_metrics()
        c1, c2, c3 = st.columns(3)
        with c1: st.plotly_chart(px.bar(fm, x="faculty", y="avg_grade", title="Средний балл по факультетам"), use_container_width=True)
        with c2: st.plotly_chart(px.bar(fm, x="faculty", y="risk_students_share", title="Доля риска по факультетам"), use_container_width=True)
        with c3: st.plotly_chart(px.bar(fm, x="faculty", y="avg_completion_rate", title="Выполнение заданий по факультетам"), use_container_width=True)
    elif group == "Все":
        gm = get_group_metrics(faculty)
        c1, c2, c3 = st.columns(3)
        with c1: st.plotly_chart(px.bar(gm, x="group_name", y="avg_grade", title="Средний балл по группам"), use_container_width=True)
        with c2: st.plotly_chart(px.bar(gm, x="group_name", y="risk_students_share", title="Доля риска по группам"), use_container_width=True)
        with c3: st.plotly_chart(px.bar(gm, x="group_name", y="avg_completion_rate", title="Выполнение заданий по группам"), use_container_width=True)
    else:
        details = get_student_details(faculty, group)
        st.dataframe(details.head(80), use_container_width=True)
        c1, c2 = st.columns(2)
        top_bottom = pd.concat([details.head(10), details.tail(10)]) if not details.empty else details
        with c1: st.plotly_chart(px.bar(top_bottom, x="full_name", y="avg_grade", color="risk_flag", title="Top/Bottom студентов по avg_grade"), use_container_width=True)
        with c2: st.plotly_chart(px.bar(details.head(50), x="full_name", y="risk_flag", title="Risk flag по студентам"), use_container_width=True)

with tabs[1]:
    st.markdown("### Lakehouse: Bronze / Silver / Gold")
    st.write("Bronze — слой исходных данных. Silver — слой очищенных и нормализованных данных. Gold — слой аналитических витрин.")
    st.write("Слой Lakehouse построен на parquet-файлах и аналитическом хранилище DuckDB. Данные проходят последовательную обработку через Bronze, Silver и Gold.")
    st.markdown(f"- data/bronze\n- data/silver\n- data/gold\n- data/warehouse.duckdb")
    st.dataframe(layer_files_table(), use_container_width=True)
    st.dataframe(get_lakehouse_lineage(), use_container_width=True)

with tabs[2]:
    st.markdown("### Контроль качества данных")
    st.write("В исходные данные включены контролируемые ошибки, чтобы проверить работу механизма контроля качества. Проверки фиксируют проблемные записи, а этап Silver формирует очищенный набор данных.")
    dq = get_data_quality_report()
    total = len(dq)
    passed = int((dq["status"] == "PASS").sum()) if not dq.empty else 0
    failed = int((dq["status"] == "FAIL").sum()) if not dq.empty else 0
    cols = st.columns(4)
    with cols[0]: metric_card("Всего проверок", total)
    with cols[1]: metric_card("Пройдено", passed)
    with cols[2]: metric_card("Ошибок обнаружено", failed)
    with cols[3]: metric_card("Доля успешных проверок", (passed / total * 100) if total else 0, "%")
    st.write("Статус 'Ошибка обнаружена' показывает, что проверка нашла некорректные записи в соответствующем слое.")
    st.dataframe(dq[["check_name", "table_name", "layer", "status_ru", "failed_rows", "explanation_ru"]], use_container_width=True)
    st.markdown("### Сравнение Bronze/Silver")
    st.dataframe(get_bronze_silver_counts(), use_container_width=True)

with tabs[3]:
    st.markdown("### Feature Store")
    st.write("Витрина признаков содержит показатели студентов, используемые для оценки академического риска.")
    features = get_feature_store_preview(faculty, group, 100)
    st.dataframe(features, use_container_width=True)
    st.markdown("""
- avg_grade — средний балл
- completion_rate — доля выполненных заданий
- engagement_score — индекс активности в LMS
- attendance_score — показатель посещаемости
- risk_flag — индикатор академического риска
""")
    c1, c2, c3 = st.columns(3)
    with c1: st.plotly_chart(px.histogram(features, x="engagement_score", title="Распределение engagement_score"), use_container_width=True)
    with c2: st.plotly_chart(px.histogram(features, x="risk_flag", title="Распределение risk_flag"), use_container_width=True)
    avg_by_risk = features.groupby("risk_flag", as_index=False)["avg_grade"].mean() if not features.empty else features
    with c3: st.plotly_chart(px.bar(avg_by_risk, x="risk_flag", y="avg_grade", title="Средний avg_grade по risk_flag"), use_container_width=True)

with tabs[4]:
    st.markdown("### Потоковая аналитика")
    st.write("Потоковые события отражают учебную активность и перемещения студентов по кампусу. События сохраняются в аналитическое хранилище и используются для расчёта оперативных метрик.")
    metrics = get_streaming_metrics(faculty, group, date_range)
    metric_map = dict(zip(metrics.get("metric_name", []), metrics.get("metric_value", [])))
    cols = st.columns(4)
    with cols[0]: metric_card("Событий за минуту", float(metric_map.get("events_per_minute", 0)))
    with cols[1]: metric_card("Активные студенты за последние 5 минут", float(metric_map.get("active_students_last_5_min", 0)))
    with cols[2]: metric_card("Отправленные задания за последние 5 минут", float(metric_map.get("assignment_submissions_last_5_min", 0)))
    with cols[3]: metric_card("Входы в корпуса за последние 5 минут", float(metric_map.get("building_entries_last_5_min", 0)))
    events = get_streaming_events(faculty, group, date_range, 20)
    st.dataframe(events, use_container_width=True)
    all_events = get_streaming_events(faculty, group, date_range, 1000)
    if not all_events.empty:
        all_events["event_minute"] = pd.to_datetime(all_events["event_ts"]).dt.floor("min")
        c1, c2 = st.columns(2)
        with c1: st.plotly_chart(px.bar(all_events.groupby("event_type", as_index=False).size(), x="event_type", y="size", title="Количество событий по типам"), use_container_width=True)
        with c2: st.plotly_chart(px.line(all_events.groupby("event_minute", as_index=False).size(), x="event_minute", y="size", title="События по времени"), use_container_width=True)

with tabs[5]:
    st.markdown("### Drill-down аналитика")
    if faculty == "Все":
        fm = get_faculty_metrics()
        st.dataframe(fm, use_container_width=True)
        st.plotly_chart(px.bar(fm, x="faculty", y="avg_grade", color="risk_students_share", title="Сравнение факультетов"), use_container_width=True)
    elif group == "Все":
        gm = get_group_metrics(faculty)
        st.dataframe(gm, use_container_width=True)
        st.plotly_chart(px.bar(gm, x="group_name", y="avg_grade", color="risk_students_share", title="Сравнение групп факультета"), use_container_width=True)
    else:
        st.dataframe(get_student_details(faculty, group).head(100), use_container_width=True)
        st.markdown("#### Студенты в группе риска")
        st.dataframe(get_risk_students(faculty, group).head(100), use_container_width=True)
        st.markdown("#### Признаки студентов группы")
        st.dataframe(get_feature_store_preview(faculty, group, 100), use_container_width=True)

with tabs[6]:
    st.markdown("### Диагностика запуска")
    diag = get_startup_diagnostics()
    st.dataframe(diag, use_container_width=True)
    if (diag["Статус"] == "Ошибка").any():
        st.warning("Нажмите 'Запустить / пересоздать пайплайн' в боковой панели.")

with tabs[7]:
    st.markdown("### Документация проекта")
    docs = pd.DataFrame([
        ["Домены данных", "academic_performance, student_engagement, campus_infrastructure", "реализовано"],
        ["Пайплайн данных", "Python pipeline с этапами source, Bronze, Silver, Gold", "реализовано"],
        ["Контроль качества", "набор проверок Data Quality", "реализовано"],
        ["Lakehouse", "parquet-слои Bronze/Silver/Gold и DuckDB warehouse", "реализовано"],
        ["Витрина признаков", "student_features", "реализовано"],
        ["Потоковая аналитика", "генератор событий и streaming metrics", "реализовано"],
        ["Семантический слой", "функции semantic_layer.py", "реализовано"],
        ["Dashboard", "Streamlit-интерфейс с фильтрами и графиками", "реализовано"],
    ], columns=["Раздел проекта", "Реализация", "Статус"])
    st.dataframe(docs, use_container_width=True)
    st.markdown("""
### Сценарий защиты
1. Открыть dashboard.
2. Показать архитектуру.
3. Нажать "Запустить / пересоздать пайплайн".
4. Показать Lakehouse.
5. Показать Data Quality.
6. Показать Feature Store.
7. Выбрать факультет.
8. Выбрать группу.
9. Показать drill-down.
10. Нажать "Сгенерировать потоковые события".
11. Показать потоковую аналитику.
12. Открыть диагностику запуска.
""")

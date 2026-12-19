"""Загрузка parquet в DuckDB. Тяжёлые агрегации идут на диске, а не в pandas."""
from __future__ import annotations

import logging

import duckdb

from .config import FAVORITE, MESSAGE, VIEW, Config

log = logging.getLogger("i2i")


def _path(cfg: Config, name: str) -> str:
    path = cfg.data_dir / name
    if not path.exists():
        raise FileNotFoundError(f"Нет файла {path}")
    return path.resolve().as_posix().replace("'", "''")


def connect(cfg: Config) -> duckdb.DuckDBPyConnection:
    cfg.work_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(cfg.work_dir / "work.duckdb"))
    con.execute(f"SET memory_limit = '{cfg.memory_limit}'")
    con.execute(f"SET threads = {int(cfg.threads)}")
    con.execute(f"SET temp_directory = '{(cfg.work_dir / 'tmp').as_posix()}'")
    # Меньше памяти при загрузке; везде, где порядок важен, стоит явный ORDER BY.
    con.execute("SET preserve_insertion_order = false")
    return con


def load(con: duckdb.DuckDBPyConnection, cfg: Config) -> None:
    """Базовые таблицы пересоздаются при каждом запуске: устаревший кэш невозможен."""
    log.info("Загрузка данных")
    # NULL в регионе не считается совпадением регионов, поэтому такие объявления не кандидаты.
    con.execute(f"""
        CREATE OR REPLACE TABLE catalog AS
        SELECT item_id, microcat_id, location_id, region_id
        FROM read_parquet('{_path(cfg, "catalog.parquet")}')
        WHERE microcat_id IS NOT NULL AND region_id IS NOT NULL
    """)
    con.execute(f"""
        CREATE OR REPLACE TABLE events AS
        SELECT user_id, item_id,
               CASE event_type WHEN 'view' THEN {VIEW} WHEN 'favorite' THEN {FAVORITE}
                               WHEN 'first_text_message' THEN {MESSAGE} END::TINYINT AS code,
               event_time_offset_us AS t, microcat_id, location_id, region_id
        FROM read_parquet('{_path(cfg, "history.parquet")}')
        WHERE event_type IN ('view', 'favorite', 'first_text_message')
    """)


def load_requests(con: duckdb.DuckDBPyConnection, cfg: Config, name: str) -> None:
    con.execute(f"""
        CREATE OR REPLACE TABLE test_requests AS
        SELECT file_row_number AS ordinal, request_id::VARCHAR AS request_id,
               user_id, anchor_item_id
        FROM read_parquet('{_path(cfg, name)}', file_row_number = true)
    """)

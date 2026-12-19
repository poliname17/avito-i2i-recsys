"""Сборка ответа по порциям, независимая проверка ограничений и запись CSV."""
from __future__ import annotations

import csv
import hashlib
import logging
from pathlib import Path

import duckdb
import pandas as pd

from .config import Config

log = logging.getLogger("i2i")


def start(con: duckdb.DuckDBPyConnection) -> None:
    con.execute("CREATE OR REPLACE TEMP TABLE result (ordinal BIGINT, request_id VARCHAR, item_ids VARCHAR)")


def add_chunk(con: duckdb.DuckDBPyConnection, cfg: Config, ranked: pd.DataFrame) -> None:
    """Топ-10 для запросов из текущей таблицы `req`."""
    con.register("ranked_df", ranked[["request_id", "item_id", "rank"]])
    con.execute(f"""CREATE OR REPLACE TEMP TABLE answer AS
                    SELECT * FROM ranked_df WHERE rank <= {cfg.top_k}""")
    con.unregister("ranked_df")
    # Крайне редкий случай: источников не хватило до десяти. Добираем из всего сегмента.
    con.execute(f"""
        INSERT INTO answer
        WITH short AS (
            SELECT r.*, count(a.item_id) AS n FROM req r LEFT JOIN answer a USING (request_id)
            GROUP BY ALL HAVING count(a.item_id) < {cfg.top_k}
        )
        SELECT s.request_id, c.item_id,
               s.n + row_number() OVER (PARTITION BY s.request_id ORDER BY c.item_id) AS rank
        FROM short s JOIN catalog c USING (microcat_id, region_id)
        WHERE c.item_id <> s.anchor_item_id
          AND NOT EXISTS (SELECT 1 FROM contacted m WHERE m.user_id = s.user_id AND m.item_id = c.item_id)
          AND NOT EXISTS (SELECT 1 FROM answer a WHERE a.request_id = s.request_id AND a.item_id = c.item_id)
        QUALIFY rank <= {cfg.top_k}
    """)
    validate(con, cfg)
    con.execute("""
        INSERT INTO result
        SELECT r.ordinal, r.request_id,
               coalesce(string_agg(a.item_id::VARCHAR, ' ' ORDER BY a.rank), '')
        FROM req r LEFT JOIN answer a USING (request_id)
        GROUP BY r.ordinal, r.request_id
    """)


def save(con: duckdb.DuckDBPyConnection, path: Path) -> str:
    """Возвращает SHA-256 файла. Порядок строк совпадает с файлом запросов."""
    rows = con.execute("SELECT request_id, item_ids FROM result ORDER BY ordinal").fetchall()
    expected = con.execute("SELECT count(*) FROM test_requests").fetchone()[0]
    if len(rows) != expected:
        raise ValueError(f"Строк в ответе {len(rows)}, запросов {expected}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["request_id", "item_ids"])
        writer.writerows(rows)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    log.info("%s: %d строк, sha256=%s", path, len(rows), digest)
    _record_checksum(path, digest)
    return digest


def _record_checksum(path: Path, digest: str, folder: Path = Path("reports")) -> None:
    """reports/checksums.txt в формате shasum: `shasum -a 256 -c reports/checksums.txt`."""
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / "checksums.txt"
    lines = dict(reversed(line.split("  ", 1)) for line in
                 file.read_text().splitlines()) if file.exists() else {}
    lines[path.name] = digest
    file.write_text("".join(f"{d}  {n}\n" for n, d in sorted(lines.items())))


def validate(con: duckdb.DuckDBPyConnection, cfg: Config) -> None:
    """Проверяет таблицу answer по исходным правилам, а не по логике генерации."""
    bad = con.execute("""
        SELECT count(*) FROM answer a
        JOIN req r USING (request_id)
        LEFT JOIN catalog c ON c.item_id = a.item_id
        WHERE c.item_id IS NULL OR c.microcat_id <> r.microcat_id OR c.region_id <> r.region_id
           OR a.item_id = r.anchor_item_id
           OR EXISTS (SELECT 1 FROM events e WHERE e.user_id = r.user_id
                      AND e.item_id = a.item_id AND e.code = 3 AND e.t <= 0)
    """).fetchone()[0]
    dup = con.execute("""SELECT count(*) FROM (SELECT request_id, item_id FROM answer
                         GROUP BY 1, 2 HAVING count(*) > 1)""").fetchone()[0]
    long = con.execute(f"""SELECT count(*) FROM (SELECT request_id FROM answer
                           GROUP BY 1 HAVING count(*) > {cfg.top_k})""").fetchone()[0]
    if bad or dup or long:
        raise ValueError(f"Невалидный ответ: нарушения={bad}, дубли={dup}, длинные={long}")

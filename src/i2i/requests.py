"""Запросы: тестовые и псевдозапросы для обучения/валидации."""
from __future__ import annotations

import duckdb

from .config import DAY, HOUR, MESSAGE, VIEW


def build_test_requests(con: duckdb.DuckDBPyConnection) -> None:
    """Таблица `all_req`. Метаданные опоры из каталога, для снятой опоры из последнего события."""
    con.execute("""
        CREATE OR REPLACE TEMP TABLE all_req AS
        WITH fallback AS (
            SELECT e.item_id,
                   arg_max(struct_pack(m := microcat_id, l := location_id, r := region_id),
                           struct_pack(t := t, m := microcat_id, l := location_id, r := region_id)) AS meta
            FROM events e
            WHERE e.item_id IN (SELECT anchor_item_id FROM test_requests)
              AND e.item_id NOT IN (SELECT item_id FROM catalog)
            GROUP BY e.item_id
        )
        SELECT r.ordinal, r.request_id, r.user_id, r.anchor_item_id,
               coalesce(c.microcat_id, f.meta.m) AS microcat_id,
               coalesce(c.location_id, f.meta.l) AS location_id,
               coalesce(c.region_id, f.meta.r) AS region_id
        FROM test_requests r
        LEFT JOIN catalog c ON c.item_id = r.anchor_item_id
        LEFT JOIN fallback f ON f.item_id = r.anchor_item_id
    """)


def build_pseudo_requests(con: duckdb.DuckDBPyConnection, cutoff: int) -> None:
    """Имитация теста на отсечке `cutoff`.

    Опора: последний просмотр покупателя в сегменте за 6 часов до отсечки (так устроен тест).
    Метки: первые сообщения в (cutoff, cutoff + 24h] по допустимым объявлениям.
    Остаются только запросы хотя бы с одной целью: без неё NDCG не определён.
    Метки используются лишь для отбора запросов и обучения, в признаки они не попадают.
    """
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE pseudo AS
        SELECT user_id, c.microcat_id, c.region_id,
               arg_max(e.item_id, struct_pack(t := e.t, i := e.item_id)) AS anchor_item_id
        FROM events e JOIN catalog c USING (item_id)
        WHERE e.code = {VIEW} AND e.t <= {cutoff} AND e.t > {cutoff - 6 * HOUR}
        GROUP BY user_id, c.microcat_id, c.region_id
    """)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE future AS
        SELECT DISTINCT e.user_id, e.item_id, c.microcat_id, c.region_id
        FROM events e JOIN catalog c USING (item_id)
        WHERE e.code = {MESSAGE} AND e.t > {cutoff} AND e.t <= {cutoff + DAY}
          AND NOT EXISTS (SELECT 1 FROM events p
                          WHERE p.user_id = e.user_id AND p.item_id = e.item_id
                            AND p.code = {MESSAGE} AND p.t <= {cutoff})
    """)
    con.execute("""
        CREATE OR REPLACE TEMP TABLE labels AS
        SELECT p.user_id || '_' || p.anchor_item_id AS request_id, f.item_id
        FROM pseudo p JOIN future f USING (user_id, microcat_id, region_id)
        WHERE f.item_id <> p.anchor_item_id
    """)
    # Будущие просмотры: вспомогательная разметка (релевантность 1) для одной из моделей.
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE soft_labels AS
        SELECT DISTINCT p.user_id || '_' || p.anchor_item_id AS request_id, e.item_id
        FROM pseudo p
        JOIN events e ON e.user_id = p.user_id
        JOIN catalog c ON c.item_id = e.item_id
                      AND c.microcat_id = p.microcat_id AND c.region_id = p.region_id
        WHERE e.code = {VIEW} AND e.t > {cutoff} AND e.t <= {cutoff + DAY}
    """)
    con.execute("""
        CREATE OR REPLACE TEMP TABLE req AS
        SELECT row_number() OVER (ORDER BY request_id) - 1 AS ordinal, *
        FROM (SELECT p.user_id || '_' || p.anchor_item_id AS request_id, p.user_id,
                     p.anchor_item_id, c.microcat_id, c.location_id, c.region_id
              FROM pseudo p JOIN catalog c ON c.item_id = p.anchor_item_id
              WHERE p.user_id || '_' || p.anchor_item_id IN (SELECT request_id FROM labels))
    """)

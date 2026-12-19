"""Кандидатогенерация на отсечке `cutoff`. Все запросы видят только события t <= cutoff.

Веса переводятся в целые числа перед суммированием: сумма float при параллельном
выполнении зависит от порядка строк, а сумма int воспроизводится бит в бит.
"""
from __future__ import annotations

import duckdb

from .config import DAY, HOUR, MESSAGE, Config

SCALE = 1_000_000


def build_context(con: duckdb.DuckDBPyConnection, cfg: Config, cutoff: int) -> None:
    """История покупателей из запросов, прошлые контакты, спрос по объявлениям."""
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE contacted AS
        SELECT DISTINCT user_id, item_id FROM events
        WHERE code = {MESSAGE} AND t <= {cutoff} AND user_id IN (SELECT user_id FROM req)
    """)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE ui AS
        SELECT user_id, item_id, microcat_id, region_id,
               count(*) FILTER (code = 1) AS views,
               count(*) FILTER (code = 2) AS favs,
               count(*) FILTER (code = 3) AS msgs,
               count(*) FILTER (t > {cutoff - 6 * HOUR}) AS events_6h,
               count(*) FILTER (t > {cutoff - DAY}) AS events_1d,
               count(DISTINCT ({cutoff} - t) // {DAY}) AS active_days,
               max(t) AS last_t,
               ({cutoff} - max(t)) / {float(HOUR)} AS age_h,
               ({cutoff} - min(t)) / {float(HOUR)} AS first_age_h,
               ({cutoff} - max(t) FILTER (code = 2)) / {float(HOUR)} AS fav_age_h
        FROM events
        WHERE t <= {cutoff} AND t > {cutoff - cfg.history_days * DAY}
          AND user_id IN (SELECT user_id FROM req)
          AND microcat_id IS NOT NULL AND region_id IS NOT NULL
        GROUP BY user_id, item_id, microcat_id, region_id
    """)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE stats AS
        SELECT item_id,
               count(*) FILTER (code = 1 AND t > {cutoff - HOUR}) AS views_1h,
               count(*) FILTER (code = 1 AND t > {cutoff - DAY}) AS views_1d,
               count(*) FILTER (code = 3 AND t > {cutoff - DAY}) AS msgs_1d,
               count(DISTINCT user_id) FILTER (t > {cutoff - DAY}) AS users_1d,
               count(DISTINCT user_id) AS users_7d,
               ({cutoff} - max(t)) / {float(HOUR)} AS item_age_h,
               count(*) FILTER (code = 1) AS views_7d,
               count(*) FILTER (code = 2) AS favs_7d,
               count(*) FILTER (code = 3) AS msgs_7d
        FROM events
        WHERE t <= {cutoff} AND t > {cutoff - 7 * DAY}
        GROUP BY item_id
    """)
    # Последние 10 объявлений покупателя в каждом сегменте: дополнительные "опоры".
    con.execute("""
        CREATE OR REPLACE TEMP TABLE seeds AS
        SELECT user_id, microcat_id, region_id, item_id,
               row_number() OVER (PARTITION BY user_id, microcat_id, region_id
                                  ORDER BY last_t DESC, item_id) AS pos
        FROM ui
        QUALIFY pos <= 10
    """)
    # Последние 30 объявлений в микрокатегории (все регионы) для широкого графа.
    con.execute("""
        CREATE OR REPLACE TEMP TABLE useeds AS
        WITH per_item AS (
            SELECT user_id, microcat_id, item_id, max(last_t) AS last_t,
                   sum(favs) > 0 AS is_fav, sum(msgs) > 0 AS is_msg
            FROM ui GROUP BY user_id, microcat_id, item_id
        )
        SELECT *, row_number() OVER (PARTITION BY user_id, microcat_id
                                     ORDER BY last_t DESC, item_id) AS pos
        FROM per_item
        QUALIFY pos <= 30
    """)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE uf AS
        SELECT user_id,
               count(*) AS events,
               count(*) FILTER (code = 2) AS favs,
               count(*) FILTER (code = 3) AS msgs,
               count(*) FILTER (code = 3 AND t > {cutoff - DAY}) AS msgs_1d,
               count(*) FILTER (t > {cutoff - HOUR // 2}) AS events_30m,
               ({cutoff} - max(t)) / {float(HOUR)} AS idle_h,
               ({cutoff} - max(t) FILTER (code = 3)) / {float(HOUR)} AS since_msg_h
        FROM events
        WHERE t <= {cutoff} AND t > {cutoff - cfg.history_days * DAY}
          AND user_id IN (SELECT user_id FROM req)
        GROUP BY user_id
    """)


def build_graph(con: duckdb.DuckDBPyConnection, cfg: Config, cutoff: int) -> None:
    """Item-to-item граф внутри сегмента, только для нужных опорных объявлений.

    Вес пары = sum(exp(-|dt|/24h) * exp(-возраст/7d) / ln(2 + активность покупателя)),
    нормированный на sqrt(популярности соседа), чтобы хиты не заполняли все списки.
    msg_score учитывает только пары, где соседу в итоге написали.
    """
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE ux AS
        WITH pairs AS (
            SELECT user_id, item_id, microcat_id, region_id, max(t) AS t, max(code) AS code
            FROM events
            WHERE t <= {cutoff} AND t > {cutoff - cfg.graph_days * DAY}
              AND microcat_id IS NOT NULL AND region_id IS NOT NULL
            GROUP BY user_id, item_id, microcat_id, region_id
        ), capped AS (
            SELECT * FROM pairs
            QUALIFY row_number() OVER (PARTITION BY user_id
                                       ORDER BY t DESC, item_id, region_id) <= {cfg.graph_user_cap}
        )
        SELECT *, count(*) OVER (PARTITION BY user_id) AS deg FROM capped
    """)
    con.execute("""
        CREATE OR REPLACE TEMP TABLE item_users AS
        SELECT item_id, count(DISTINCT user_id) AS n FROM ux GROUP BY item_id
    """)
    con.execute("""
        CREATE OR REPLACE TEMP TABLE graph_seeds AS
        SELECT anchor_item_id AS item_id FROM req UNION SELECT item_id FROM seeds
    """)
    con.execute("""CREATE OR REPLACE TEMP TABLE graph
                   (a BIGINT, b BIGINT, n_users BIGINT, score DOUBLE, msg_score DOUBLE)""")
    # Разбиение по объявлению-опоре: все пары одной опоры попадают в один чанк.
    for chunk in range(cfg.graph_chunks):
        con.execute(f"""
            INSERT INTO graph
            WITH left_side AS (
                SELECT ux.* FROM ux SEMI JOIN graph_seeds s USING (item_id)
                WHERE abs(hash(ux.item_id) % {cfg.graph_chunks}) = {chunk}
            ), weighted AS (
                SELECT l.item_id AS a, r.item_id AS b, l.user_id, r.code,
                       CAST(round({SCALE} * exp(-abs(l.t - r.t) / {float(DAY)})
                                  * exp(-({cutoff} - l.t) / {float(7 * DAY)})
                                  / ln(2 + l.deg)) AS BIGINT) AS w
                FROM left_side l JOIN ux r
                  ON l.user_id = r.user_id AND l.microcat_id = r.microcat_id
                 AND l.region_id = r.region_id AND l.item_id <> r.item_id
                WHERE abs(l.t - r.t) <= {3 * DAY}
            ), agg AS (
                SELECT a, b, count(DISTINCT user_id) AS n_users, sum(w) AS w,
                       coalesce(sum(w) FILTER (code = {MESSAGE}), 0) AS w_msg
                FROM weighted GROUP BY a, b
            ), scored AS (
                SELECT a, b, n_users,
                       g.w / {float(SCALE)} / sqrt(iu.n) AS score,
                       g.w_msg / {float(SCALE)} / sqrt(iu.n) AS msg_score
                FROM agg g JOIN item_users iu ON iu.item_id = g.b
                SEMI JOIN catalog c ON c.item_id = g.b
            )
            SELECT * FROM scored
            QUALIFY row_number() OVER (PARTITION BY a ORDER BY score DESC, b) <= {cfg.graph_top}
                 OR (msg_score > 0 AND
                     row_number() OVER (PARTITION BY a ORDER BY msg_score DESC, b) <= 50)
        """)


def build_wide_graph(con: duckdb.DuckDBPyConnection, cfg: Config, cutoff: int) -> None:
    """Косинусный item-item по всей истории и всем регионам микрокатегории.

    В отличие от `graph` не требует близости по времени и использует покупателей, которые
    смотрели объявления в разных регионах. Сжатие n / (n + 3) гасит случайные пары.
    """
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE wx AS
        WITH pairs AS (
            SELECT user_id, item_id, microcat_id, max(t) AS t FROM events
            WHERE t <= {cutoff} AND t > {cutoff - cfg.history_days * DAY}
              AND microcat_id IS NOT NULL
            GROUP BY user_id, item_id, microcat_id
        ), capped AS (
            SELECT * FROM pairs
            QUALIFY row_number() OVER (PARTITION BY user_id ORDER BY t DESC, item_id) <= {cfg.graph_user_cap}
        )
        SELECT *, count(*) OVER (PARTITION BY user_id) AS deg FROM capped
    """)
    con.execute("""CREATE OR REPLACE TEMP TABLE wpop AS
                   SELECT item_id, count(DISTINCT user_id) AS n FROM wx GROUP BY item_id""")
    con.execute("""
        CREATE OR REPLACE TEMP TABLE wseeds AS
        SELECT anchor_item_id AS item_id FROM req UNION SELECT item_id FROM useeds
    """)
    con.execute("""
        CREATE OR REPLACE TEMP TABLE targets AS
        SELECT c.item_id, c.microcat_id, c.region_id FROM catalog c
        SEMI JOIN req r ON r.microcat_id = c.microcat_id AND r.region_id = c.region_id
    """)
    con.execute("""CREATE OR REPLACE TEMP TABLE wide
                   (a BIGINT, b BIGINT, region_id BIGINT, n_users BIGINT, score DOUBLE)""")
    for chunk in range(cfg.graph_chunks):
        con.execute(f"""
            INSERT INTO wide
            WITH left_side AS (
                SELECT wx.* FROM wx SEMI JOIN wseeds s USING (item_id)
                WHERE hash(wx.item_id) % {cfg.graph_chunks} = {chunk}
            ), agg AS (
                SELECT l.item_id AS a, r.item_id AS b, count(DISTINCT l.user_id) AS n_users,
                       sum(CAST(round({SCALE} / ln(2 + l.deg)) AS BIGINT)) AS w
                FROM left_side l JOIN wx r
                  ON l.user_id = r.user_id AND l.microcat_id = r.microcat_id
                 AND l.item_id <> r.item_id
                GROUP BY l.item_id, r.item_id
            )
            SELECT g.a, g.b, t.region_id, g.n_users,
                   g.w / {float(SCALE)} / sqrt(pa.n * pb.n) * g.n_users / (g.n_users + 3)
            FROM agg g
            JOIN targets t ON t.item_id = g.b
            JOIN wpop pa ON pa.item_id = g.a
            JOIN wpop pb ON pb.item_id = g.b
            QUALIFY row_number() OVER (PARTITION BY g.a, t.region_id
                                       ORDER BY g.w / sqrt(pb.n) * g.n_users / (g.n_users + 3) DESC,
                                                g.b) <= {cfg.graph_top}
        """)


def build_support(con: duckdb.DuckDBPyConnection) -> None:
    """Насколько кандидата поддерживает вся история покупателя, а не только опора."""
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE nsupport AS
        SELECT r.request_id, g.b AS item_id,
               sum(CAST(round({SCALE} * g.score / s.pos) AS BIGINT)) AS n_sum,
               max(g.score) AS n_max, count(*) AS n_cnt,
               sum(CAST(round({SCALE} * g.msg_score / s.pos) AS BIGINT)) AS n_msg
        FROM req r JOIN seeds s USING (user_id, microcat_id, region_id)
        JOIN graph g ON g.a = s.item_id
        GROUP BY r.request_id, g.b
    """)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE wsupport AS
        SELECT r.request_id, w.b AS item_id,
               sum(CAST(round({SCALE} * w.score / s.pos) AS BIGINT)) FILTER (s.pos <= 10) AS w_sum,
               max(w.score) FILTER (s.pos <= 10) AS w_max,
               count(*) FILTER (s.pos <= 10) AS w_cnt,
               sum(CAST(round({SCALE} * w.score) AS BIGINT)) FILTER (s.is_fav) AS w_fav,
               sum(CAST(round({SCALE} * w.score) AS BIGINT)) FILTER (s.is_msg) AS w_msg
        FROM req r JOIN useeds s USING (user_id, microcat_id)
        JOIN wide w ON w.a = s.item_id AND w.region_id = r.region_id
        GROUP BY r.request_id, w.b
    """)


def build_user_cf(con: duckdb.DuckDBPyConnection, cutoff: int) -> None:
    """Похожие покупатели по последним 48 часам: короткий интерес, которого нет в i2i."""
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE recent AS
        SELECT user_id, item_id, max(code) AS code, max(t) AS t
        FROM events WHERE t <= {cutoff} AND t > {cutoff - 2 * DAY}
        GROUP BY user_id, item_id
        QUALIFY row_number() OVER (PARTITION BY user_id ORDER BY max(t) DESC, item_id) <= 50
    """)
    # Объявления с очень большой аудиторией не говорят о сходстве и раздувают join.
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE neighbours AS
        WITH informative AS (
            SELECT item_id, count(*) AS n FROM recent GROUP BY item_id HAVING count(*) BETWEEN 2 AND 200
        )
        SELECT mine.user_id, other.user_id AS v,
               sum(CAST(round({SCALE} / ln(1 + i.n)) AS BIGINT)) AS sim
        FROM recent mine
        JOIN informative i USING (item_id)
        JOIN recent other ON other.item_id = mine.item_id AND other.user_id <> mine.user_id
        WHERE mine.user_id IN (SELECT user_id FROM req)
        GROUP BY mine.user_id, other.user_id
        QUALIFY row_number() OVER (PARTITION BY mine.user_id ORDER BY sim DESC, v) <= 50
    """)
    con.execute("""
        CREATE OR REPLACE TEMP TABLE ucf AS
        SELECT n.user_id, c.microcat_id, c.region_id, r.item_id,
               sum(n.sim * r.code) AS score
        FROM neighbours n
        JOIN recent r ON r.user_id = n.v
        JOIN catalog c ON c.item_id = r.item_id
        GROUP BY n.user_id, c.microcat_id, c.region_id, r.item_id
    """)


def build_popular(con: duckdb.DuckDBPyConnection, cfg: Config) -> None:
    """Топы сегмента и локации. Объявления без событий тоже участвуют (cold start)."""
    pop_limit, loc_limit = cfg.sources["pop"][0], cfg.sources["loc"][0]
    con.execute("""
        CREATE OR REPLACE TEMP TABLE segment_items AS
        SELECT c.*, 10 * coalesce(s.msgs_7d, 0) + 3 * coalesce(s.favs_7d, 0)
                    + coalesce(s.views_7d, 0) AS score
        FROM catalog c
        SEMI JOIN req r ON r.microcat_id = c.microcat_id AND r.region_id = c.region_id
        LEFT JOIN stats s USING (item_id)
    """)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE fresh_top AS
        SELECT i.microcat_id, i.region_id, i.item_id, 1000 * s.msgs_1d + s.views_1d AS score
        FROM segment_items i JOIN stats s USING (item_id)
        WHERE s.msgs_1d > 0
        QUALIFY row_number() OVER (PARTITION BY i.microcat_id, i.region_id
                                   ORDER BY 1000 * s.msgs_1d + s.views_1d DESC, i.item_id)
                <= {cfg.sources["fresh"][0] + 30}
    """)
    # Берём с запасом: часть топа может быть опорой или уже контактированной.
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE pop_top AS
        SELECT * FROM segment_items
        QUALIFY row_number() OVER (PARTITION BY microcat_id, region_id
                                   ORDER BY score DESC, item_id) <= {pop_limit + 50}
    """)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE loc_top AS
        SELECT * FROM segment_items
        QUALIFY row_number() OVER (PARTITION BY microcat_id, region_id, location_id
                                   ORDER BY score DESC, item_id) <= {loc_limit + 30}
    """)


def build_pool(con: duckdb.DuckDBPyConnection, cfg: Config) -> None:
    """Объединение источников, бизнес-фильтры, ранги и RRF-отсечение до pool_size."""
    seg = "USING (microcat_id, region_id)"
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE raw AS
        SELECT r.request_id, 'hist' AS source, u.item_id,
               (1 + ln(1 + u.views) + 2 * (u.favs > 0)::INT) / (1 + u.age_h / 24) AS s
        FROM req r JOIN ui u USING (user_id, microcat_id, region_id)
        UNION ALL
        SELECT r.request_id, 'anchor', g.b, g.score
        FROM req r JOIN graph g ON g.a = r.anchor_item_id
        UNION ALL
        SELECT r.request_id, 'anchor_msg', g.b, g.msg_score
        FROM req r JOIN graph g ON g.a = r.anchor_item_id WHERE g.msg_score > 0
        UNION ALL
        SELECT request_id, 'nbr', item_id, n_sum FROM nsupport
        UNION ALL
        SELECT r.request_id, 'wanchor', w.b, w.score
        FROM req r JOIN wide w ON w.a = r.anchor_item_id AND w.region_id = r.region_id
        UNION ALL
        SELECT request_id, 'wide', item_id, w_sum FROM wsupport WHERE w_sum > 0
        UNION ALL
        SELECT r.request_id, 'ucf', u.item_id, u.score
        FROM req r JOIN ucf u USING (user_id, microcat_id, region_id)
        UNION ALL
        SELECT r.request_id, 'pop', p.item_id, p.score FROM req r JOIN pop_top p {seg}
        UNION ALL
        SELECT r.request_id, 'fresh', p.item_id, p.score FROM req r JOIN fresh_top p {seg}
        UNION ALL
        SELECT r.request_id, 'loc', p.item_id, p.score
        FROM req r JOIN loc_top p USING (microcat_id, region_id, location_id)
    """)
    limits = " ".join(f"WHEN '{n}' THEN {lim}" for n, (lim, _) in cfg.sources.items())
    pivot = ",\n".join(
        f"min(rnk) FILTER (source = '{n}') AS r_{n}, max(s) FILTER (source = '{n}') AS s_{n}"
        for n in cfg.sources)
    rrf = " + ".join(f"coalesce({w} / ({cfg.rrf_k} + r_{n}), 0)"
                     for n, (_, w) in cfg.sources.items())
    # Бизнес-правила: тот же сегмент, только активные, без опоры и прошлых контактов.
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE pool AS
        WITH eligible AS (
            SELECT x.* FROM raw x
            JOIN req r USING (request_id)
            JOIN catalog c ON c.item_id = x.item_id
                          AND c.microcat_id = r.microcat_id AND c.region_id = r.region_id
            WHERE x.item_id <> r.anchor_item_id
              AND NOT EXISTS (SELECT 1 FROM contacted m
                              WHERE m.user_id = r.user_id AND m.item_id = x.item_id)
        ), ranked AS (
            SELECT *, row_number() OVER (PARTITION BY request_id, source
                                         ORDER BY s DESC, item_id) AS rnk
            FROM eligible
        ), wide AS (
            SELECT request_id, item_id, {pivot}
            FROM ranked
            WHERE rnk <= CASE source {limits} END
            GROUP BY request_id, item_id
        ), fused AS (
            SELECT *, {rrf} AS rrf FROM wide
        )
        SELECT *, row_number() OVER (PARTITION BY request_id ORDER BY rrf DESC, item_id) AS pool_rank
        FROM fused
        QUALIFY pool_rank <= {cfg.pool_size}
    """)


def generate(con: duckdb.DuckDBPyConnection, cfg: Config, cutoff: int) -> None:
    """Ожидает таблицу `req`, создаёт таблицу `pool`."""
    build_context(con, cfg, cutoff)
    build_graph(con, cfg, cutoff)
    build_wide_graph(con, cfg, cutoff)
    build_support(con)
    build_user_cf(con, cutoff)
    build_popular(con, cfg)
    build_pool(con, cfg)

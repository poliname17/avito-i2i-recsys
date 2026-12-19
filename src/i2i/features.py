"""Признаки пары (запрос, кандидат). ID в модель не передаются.

Группы: позиции в источниках, история покупателя, его профиль, спрос на объявление,
связи с опорой и всей историей, география, положение кандидата внутри запроса.
"""
from __future__ import annotations

import duckdb
import pandas as pd

from .config import Config

KEYS = ["request_id", "item_id"]
SERVICE = KEYS + ["label", "graded", "group"]

# Для этих величин добавляется доля от максимума и место среди кандидатов запроса.
RELATIVE = ["rrf", "co_score", "w_anchor", "n_sum", "w_sum", "msgs_7d", "views_7d",
            "contact_rate"]


def feature_columns(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if c not in SERVICE]


def build_features(con: duckdb.DuckDBPyConnection, cfg: Config) -> pd.DataFrame:
    source_cols = ", ".join(f"p.r_{n}, p.s_{n}" for n in cfg.sources)
    n_sources = " + ".join(f"(p.r_{n} IS NOT NULL)::INT" for n in cfg.sources)
    relative = ", ".join(
        f"{c} / nullif(max({c}) OVER q, 0) AS {c}_share, "
        f"rank() OVER (PARTITION BY request_id ORDER BY {c} DESC NULLS LAST) AS {c}_place"
        for c in RELATIVE)
    frame = con.execute(f"""
        WITH geo AS (  -- какую долю интереса и сообщений покупатель отдаёт локации
            SELECT u.user_id, c.location_id,
                   count(*) / sum(count(*)) OVER (PARTITION BY u.user_id) AS share,
                   sum(u.msgs) / nullif(sum(sum(u.msgs)) OVER (PARTITION BY u.user_id), 0) AS msg_share
            FROM ui u JOIN catalog c USING (item_id)
            GROUP BY u.user_id, c.location_id
        ), seg AS (
            SELECT user_id, microcat_id, region_id, count(*) AS items, sum(views) AS views,
                   sum(favs) AS favs, sum(msgs) AS msgs,
                   count(*) FILTER (events_1d > 0) AS items_1d,
                   max(last_t) FILTER (msgs > 0) AS last_msg_t
            FROM ui GROUP BY user_id, microcat_id, region_id
        ), history_order AS (
            SELECT user_id, microcat_id, region_id, item_id,
                   row_number() OVER (PARTITION BY user_id, microcat_id, region_id
                                      ORDER BY last_t DESC, item_id) AS recency
            FROM ui
        ), after_msg AS (  -- сколько объявлений посмотрено после последнего сообщения
            SELECT u.user_id, u.microcat_id, u.region_id, count(*) AS items
            FROM ui u JOIN seg s USING (user_id, microcat_id, region_id)
            WHERE u.last_t > s.last_msg_t GROUP BY u.user_id, u.microcat_id, u.region_id
        ), prior AS (  -- средняя конверсия сегмента для сглаживания
            SELECT c.microcat_id, c.region_id,
                   sum(s.msgs_7d) / nullif(sum(s.views_7d), 0) AS rate
            FROM stats s JOIN catalog c USING (item_id)
            SEMI JOIN req r ON r.microcat_id = c.microcat_id AND r.region_id = c.region_id
            GROUP BY c.microcat_id, c.region_id
        ), base AS (
            SELECT p.request_id, p.item_id, {source_cols}, p.rrf, p.pool_rank,
                   {n_sources} AS n_sources,
                   -- действия покупателя с кандидатом
                   u.views AS u_views, u.favs AS u_favs, u.events_6h AS u_events_6h,
                   u.events_1d AS u_events_1d, u.active_days AS u_active_days,
                   u.age_h AS u_age_h, u.first_age_h AS u_first_age_h, u.fav_age_h AS u_fav_age_h,
                   h.recency AS u_recency, u.views / nullif(seg.views, 0) AS u_view_share,
                   -- профиль покупателя
                   uf.events AS uf_events, uf.favs AS uf_favs, uf.msgs AS uf_msgs,
                   uf.msgs_1d AS uf_msgs_1d, uf.events_30m AS uf_events_30m,
                   uf.idle_h AS uf_idle_h, uf.since_msg_h AS uf_since_msg_h,
                   coalesce(seg.items, 0) AS seg_items, coalesce(seg.items_1d, 0) AS seg_items_1d,
                   coalesce(seg.msgs, 0) AS seg_msgs, coalesce(seg.favs, 0) AS seg_favs,
                   am.items AS seg_items_after_msg,
                   -- спрос
                   coalesce(s.views_1h, 0) AS views_1h, coalesce(s.views_1d, 0) AS views_1d,
                   coalesce(s.views_7d, 0) AS views_7d, coalesce(s.favs_7d, 0) AS favs_7d,
                   coalesce(s.msgs_1d, 0) AS msgs_1d, coalesce(s.msgs_7d, 0) AS msgs_7d,
                   coalesce(s.users_1d, 0) AS users_1d, coalesce(s.users_7d, 0) AS users_7d,
                   s.item_age_h,
                   (coalesce(s.msgs_7d, 0) + 30 * coalesce(prior.rate, 0))
                       / (coalesce(s.views_7d, 0) + 30) AS contact_rate,
                   (coalesce(s.favs_7d, 0) + 1) / (coalesce(s.views_7d, 0) + 30) AS fav_rate,
                   coalesce(s.views_1d, 0) / (coalesce(s.views_7d, 0) / 7 + 1) AS trend,
                   -- связь с опорой
                   g.n_users AS co_users, g.score AS co_score, g.msg_score AS co_msg_score,
                   w.n_users AS w_users, w.score AS w_anchor,
                   coalesce(a.views_7d, 0) AS anchor_views_7d,
                   coalesce(a.msgs_7d, 0) / (coalesce(a.views_7d, 0) + 30) AS anchor_rate,
                   au.age_h AS anchor_age_h, au.views AS anchor_user_views,
                   -- связь со всей историей
                   ns.n_sum, ns.n_max, ns.n_cnt, ns.n_msg,
                   ws.w_sum, ws.w_max, ws.w_cnt, ws.w_fav, ws.w_msg,
                   -- география
                   (c.location_id = r.location_id)::INT AS same_location,
                   coalesce(geo.share, 0) AS u_location_share,
                   geo.msg_share AS u_location_msg_share
            FROM pool p
            JOIN req r USING (request_id)
            JOIN catalog c ON c.item_id = p.item_id
            LEFT JOIN ui u ON u.user_id = r.user_id AND u.item_id = p.item_id
                          AND u.microcat_id = r.microcat_id AND u.region_id = r.region_id
            LEFT JOIN history_order h ON h.user_id = r.user_id AND h.item_id = p.item_id
                          AND h.microcat_id = r.microcat_id AND h.region_id = r.region_id
            LEFT JOIN ui au ON au.user_id = r.user_id AND au.item_id = r.anchor_item_id
                           AND au.microcat_id = r.microcat_id AND au.region_id = r.region_id
            LEFT JOIN uf ON uf.user_id = r.user_id
            LEFT JOIN seg ON seg.user_id = r.user_id AND seg.microcat_id = r.microcat_id
                         AND seg.region_id = r.region_id
            LEFT JOIN after_msg am ON am.user_id = r.user_id AND am.microcat_id = r.microcat_id
                                  AND am.region_id = r.region_id
            LEFT JOIN stats s ON s.item_id = p.item_id
            LEFT JOIN stats a ON a.item_id = r.anchor_item_id
            LEFT JOIN prior ON prior.microcat_id = r.microcat_id AND prior.region_id = r.region_id
            LEFT JOIN geo ON geo.user_id = r.user_id AND geo.location_id = c.location_id
            LEFT JOIN graph g ON g.a = r.anchor_item_id AND g.b = p.item_id
            LEFT JOIN wide w ON w.a = r.anchor_item_id AND w.b = p.item_id
                            AND w.region_id = r.region_id
            LEFT JOIN nsupport ns ON ns.request_id = p.request_id AND ns.item_id = p.item_id
            LEFT JOIN wsupport ws ON ws.request_id = p.request_id AND ws.item_id = p.item_id
        ), extended AS (
            SELECT *, {relative} FROM base WINDOW q AS (PARTITION BY request_id)
        )
        SELECT request_id, item_id, COLUMNS(* EXCLUDE (request_id, item_id))::FLOAT
        FROM extended
        ORDER BY request_id, item_id  -- фиксированный порядок строк для LightGBM
    """).df()
    return frame

"""Маленький синтетический датасет с той же схемой: для тестов и проверки запуска."""
import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

DAY = 86_400_000_000


def make(out: Path, n_users=1500, n_items=3000, seed=0) -> None:
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    cluster = rng.integers(0, 60, n_items)          # скрытый "вкус", модель его не видит
    catalog = pd.DataFrame({
        "item_id": np.arange(n_items) - 100,        # id бывают отрицательными
        "microcat_id": cluster % 2,
        "location_id": cluster % 10,
        "region_id": (cluster // 2) % 3,
    })
    events = []
    by_cluster = [np.flatnonzero(cluster == c) for c in range(60)]
    for user in range(n_users):
        home = rng.integers(0, 60)
        for _ in range(int(rng.integers(3, 12))):
            start = -int(rng.integers(1, 28 * DAY))
            for step in range(int(rng.integers(2, 6))):
                item = int(rng.choice(by_cluster[home])) if rng.random() < 0.9 \
                    else int(rng.integers(0, n_items))
                t = min(start + step * 60_000_000, -1)
                events.append((user, item, "view", t))
                draw = rng.random()
                if draw < 0.08:
                    events.append((user, item, "favorite", min(t + 1, -1)))
                elif draw < 0.2:
                    events.append((user, item, "first_text_message", min(t + 2, -1)))
    history = pd.DataFrame(events, columns=["user_id", "item_id", "event_type", "event_time_offset_us"])
    meta = catalog.iloc[history["item_id"]].reset_index(drop=True)
    history["item_id"] = meta["item_id"]
    history[["microcat_id", "location_id", "region_id"]] = meta[["microcat_id", "location_id", "region_id"]]
    views = history[(history.event_type == "view") & (history.event_time_offset_us > -DAY // 4)]
    views = views.sort_values("event_time_offset_us").drop_duplicates(["user_id", "item_id"], keep="last")
    extra = pd.DataFrame({
        "request_id": "r_" + views.user_id.astype(str) + "_" + views.item_id.astype(str),
        "user_id": views.user_id, "anchor_item_id": views.item_id,
        "anchor_view_offset_us": views.event_time_offset_us,
    })
    req = extra.groupby("user_id").tail(1)          # основные запросы входят в расширенные
    con = duckdb.connect()
    for name, frame in [("catalog", catalog), ("history", history), ("requests", req), ("requests_extra", extra)]:
        con.register("frame", frame)
        con.execute(f"COPY frame TO '{(out / name).as_posix()}.parquet' (FORMAT PARQUET)")
        con.unregister("frame")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data_synthetic"))
    make(parser.parse_args().out)

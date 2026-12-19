"""Метрики ровно по формулам из условия (бинарная релевантность)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def evaluate(ranked: pd.DataFrame, labels: pd.DataFrame, ks=(10, 100)) -> dict[str, float]:
    """ranked: request_id, item_id, rank (с 1); labels: request_id, item_id.

    Усреднение по всем запросам с целями. Цели, не найденные поиском, остаются в знаменателе.
    """
    n_rel = labels.groupby("request_id").size()
    hits = ranked.merge(labels, on=["request_id", "item_id"])
    ideal = np.cumsum(1.0 / np.log2(np.arange(2, max(ks) + 2)))
    out = {}
    for k in ks:
        top = hits[hits["rank"] <= k]
        dcg = (1.0 / np.log2(top["rank"] + 1.0)).groupby(top["request_id"]).sum()
        idcg = pd.Series(ideal[np.minimum(n_rel.to_numpy(), k) - 1], index=n_rel.index)
        recall = top.groupby("request_id").size()
        out[f"ndcg@{k}"] = float((dcg.reindex(n_rel.index, fill_value=0) / idcg).mean())
        out[f"recall@{k}"] = float((recall.reindex(n_rel.index, fill_value=0) / n_rel).mean())
    return out

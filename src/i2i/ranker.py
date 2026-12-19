"""Ансамбль LightGBM: разные функции потерь дают разные ошибки, среднее устойчивее."""
from __future__ import annotations

import lightgbm as lgb
import pandas as pd

from .config import Config

# имя модели -> (параметры, колонка разметки для обучения)
MEMBERS = {
    # порядок внутри запроса, цель ровно из метрики
    "lambdarank": ({"objective": "lambdarank", "lambdarank_truncation_level": 30}, "label"),
    # сообщение = 2, будущий просмотр = 1: намного больше обучающего сигнала
    "graded": ({"objective": "lambdarank", "lambdarank_truncation_level": 30}, "graded"),
    # вероятность сообщения для каждой пары независимо
    "binary": ({"objective": "binary"}, "label"),
}


def params(cfg: Config, name: str) -> dict:
    return {
        "metric": "ndcg", "eval_at": [cfg.top_k], "learning_rate": 0.03, "num_leaves": 63,
        "min_data_in_leaf": 200, "feature_fraction": 0.7, "lambda_l2": 5.0,
        "seed": cfg.seed, "deterministic": True, "force_row_wise": True,
        "num_threads": cfg.threads, "verbosity": -1, **MEMBERS[name][0],
    }


def _dataset(frame: pd.DataFrame, cols: list[str], label: str, reference=None) -> lgb.Dataset:
    groups = frame.groupby("group", sort=False).size().to_numpy()
    return lgb.Dataset(frame[cols], label=frame[label], group=groups, reference=reference)


def train(cfg: Config, name: str, train_frame: pd.DataFrame, cols: list[str],
          valid_frame: pd.DataFrame | None = None, rounds: int = 3000) -> lgb.Booster:
    train_set = _dataset(train_frame, cols, MEMBERS[name][1])
    if valid_frame is None:
        return lgb.train(params(cfg, name), train_set, num_boost_round=rounds)
    # Останавливаемся по настоящей цели (сообщениям) для всех моделей, включая graded.
    return lgb.train(params(cfg, name), train_set, num_boost_round=rounds,
                     valid_sets=[_dataset(valid_frame, cols, "label", train_set)],
                     callbacks=[lgb.early_stopping(150, verbose=False)])


def predict(cfg: Config, models: dict[str, lgb.Booster], frame: pd.DataFrame) -> dict[str, pd.Series]:
    """Оценки каждой модели, стандартизированные внутри запроса: шкалы у них разные."""
    out = {}
    for name, model in models.items():
        raw = pd.Series(model.predict(frame[model.feature_name()], num_threads=cfg.threads),
                        index=frame.index)
        grouped = raw.groupby(frame["request_id"])
        std = grouped.transform("std")
        out[name] = ((raw - grouped.transform("mean")) / std.where(std > 0, 1.0)).fillna(0.0)
    return out


def blend(scores: dict[str, pd.Series]) -> pd.Series:
    return sum(scores.values()) / len(scores)


def rank(frame: pd.DataFrame, score: pd.Series) -> pd.DataFrame:
    """Сортировка по score, при равенстве по item_id (детерминизм)."""
    out = frame[["request_id", "item_id"]].assign(score=score)
    out = out.sort_values(["request_id", "score", "item_id"], ascending=[True, False, True])
    out["rank"] = out.groupby("request_id").cumcount() + 1
    return out

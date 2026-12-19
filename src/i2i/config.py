"""Все параметры решения в одном месте."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

HOUR = 3_600_000_000  # микросекунд
DAY = 24 * HOUR
VIEW, FAVORITE, MESSAGE = 1, 2, 3


@dataclass
class Config:
    data_dir: Path = Path("data")
    work_dir: Path = Path("artifacts")   # база DuckDB и временные файлы
    model_dir: Path = Path("models")
    report_dir: Path = Path("reports")
    output: Path = Path("answer.csv")
    output_extra: Path = Path("answer_extra.csv")
    # Инференс идёт порциями покупателей, чтобы память не зависела от числа запросов.
    chunk_requests: int = 20_000

    memory_limit: str = "6GB"
    threads: int = 4
    seed: int = 42

    # Окна истории (дни до отсечки). 10 дней разметки + 18 дней истории = 28 дней лога,
    # поэтому у всех срезов окна одинаковой длины и распределения признаков сопоставимы.
    history_days: int = 18               # у самого старого дня обучения ровно 18 дней истории
    graph_days: int = 14
    graph_user_cap: int = 100            # защита от ботов и квадратичного join
    graph_chunks: int = 8
    graph_top: int = 200                 # соседей на объявление

    # Отсечки в днях от конца лога: T = -day * DAY
    train_days: tuple[int, ...] = (10, 9, 8, 7, 6, 5, 4, 3)
    valid_day: int = 2                   # early stopping
    holdout_day: int = 1                 # не участвует ни в каком подборе

    pool_size: int = 200
    train_negatives: int = 100           # негативов на запрос при обучении (экономия памяти)
    top_k: int = 10
    rrf_k: int = 10
    # источник -> (лимит кандидатов, вес в RRF)
    sources: dict[str, tuple[int, float]] = field(default_factory=lambda: {
        "hist": (60, 3.0),        # своя история в сегменте
        "anchor": (100, 1.5),     # соседи опорного объявления
        "anchor_msg": (50, 1.0),  # "смотрели это -> написали по тому"
        "nbr": (100, 1.5),        # соседи последних объявлений покупателя
        "wanchor": (100, 1.0),    # соседи опоры по широкому графу (все регионы микрокатегории)
        "wide": (100, 1.2),       # широкий граф по всей истории покупателя
        "ucf": (50, 1.0),         # похожие покупатели за 48 часов
        "loc": (60, 0.8),         # популярное в локации опоры
        "fresh": (50, 0.5),       # кому писали за последние сутки
        "pop": (100, 0.5),        # популярное в сегменте
    })

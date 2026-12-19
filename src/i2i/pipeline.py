"""Сценарии: обучение с временной валидацией и инференс."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import lightgbm as lgb
import pandas as pd

from . import candidates, data, features, metrics, ranker, requests, submission
from .config import DAY, Config

log = logging.getLogger("i2i")


def build_day(con, cfg: Config, day: int):
    """Признаки и метки для отсечки `day` дней назад."""
    started = time.time()
    cutoff = -day * DAY
    requests.build_pseudo_requests(con, cutoff)
    candidates.generate(con, cfg, cutoff)
    frame = features.build_features(con, cfg)
    labels = con.execute("SELECT * FROM labels ORDER BY ALL").df()
    soft = con.execute("SELECT * FROM soft_labels ORDER BY ALL").df()
    hit = frame[features.KEYS].merge(labels.assign(label=1), on=features.KEYS, how="left")
    seen = frame[features.KEYS].merge(soft.assign(seen=1), on=features.KEYS, how="left")
    frame["label"] = hit["label"].fillna(0).astype("int8").to_numpy()
    frame["graded"] = (2 * frame["label"]).where(
        frame["label"] == 1, seen["seen"].fillna(0).to_numpy()).astype("int8")
    frame["group"] = f"{day}:" + frame["request_id"]
    log.info("T-%dd: запросов %d, строк %d, целей %d (%.0f с)", day,
             labels.request_id.nunique(), len(frame), len(labels), time.time() - started)
    return frame, labels


def _trainable(frame: pd.DataFrame, cfg: Config, cols: list[str]) -> pd.DataFrame:
    """Обучающая выборка: все позитивы и случайные (с фиксированным seed) негативы.

    Группы без единого позитива не дают LambdaRank ни одной пары. ID отбрасываются.
    """
    frame = frame[frame.groupby("group")["label"].transform("max") > 0]
    negatives = frame[frame["label"] == 0].sample(frac=1.0, random_state=cfg.seed)
    keep = negatives.groupby("group").head(cfg.train_negatives).index
    keep = keep.union(frame.index[frame["label"] == 1])
    return frame.loc[keep, cols + ["label", "graded", "group"]]  # индекс отсортирован: группы непрерывны


def evaluate_day(frame, labels, models, cfg: Config) -> dict:
    """Ablation на одном пуле: эвристики -> каждая модель -> ансамбль."""
    scores = ranker.predict(cfg, models, frame)
    variants = {
        "popularity": frame["msgs_7d"] * 10 + frame["favs_7d"] * 3 + frame["views_7d"],
        "rrf (кандидатогенерация)": frame["rrf"],
        **scores,
        "ансамбль": ranker.blend(scores),
    }
    return {name: metrics.evaluate(ranker.rank(frame, score), labels, (cfg.top_k, 100))
            for name, score in variants.items()}


def source_report(frame, labels, cfg: Config) -> dict:
    """Что даёт каждый источник: его полнота и цели, найденные только им."""
    hits = frame[frame["label"] == 1]
    n_rel = labels.groupby("request_id").size()
    out = {}
    for name in cfg.sources:
        found = hits[hits[f"r_{name}"].notna()]
        recall = found.groupby("request_id").size().reindex(n_rel.index, fill_value=0) / n_rel
        out[name] = {"recall": float(recall.mean()),
                     "unique_hits": int((found["n_sources"] == 1).sum())}
    full = hits.groupby("request_id").size().reindex(n_rel.index, fill_value=0) / n_rel
    out["весь пул"] = {"recall": float(full.mean()), "unique_hits": 0}
    return out


def train(cfg: Config) -> None:
    con = data.connect(cfg)
    data.load(con, cfg)

    parts, cols = [], []
    for day in cfg.train_days:
        frame = build_day(con, cfg, day)[0]
        cols = features.feature_columns(frame)
        parts.append(_trainable(frame, cfg, cols))
    train_frame = pd.concat(parts, ignore_index=True)
    del parts, frame
    valid_frame, valid_labels = build_day(con, cfg, cfg.valid_day)
    holdout_frame, holdout_labels = build_day(con, cfg, cfg.holdout_day)
    con.close()

    # Валидация на полном пуле, без сэмплирования: так же, как на инференсе.
    has_hit = valid_frame.groupby("group")["label"].transform("max") > 0
    models, rounds = {}, {}
    for name in ranker.MEMBERS:
        models[name] = ranker.train(cfg, name, train_frame, cols, valid_frame[has_hit])
        rounds[name] = models[name].best_iteration
        log.info("%s: %d деревьев", name, rounds[name])

    report = {
        "best_iteration": rounds,
        "features": len(cols),
        f"valid T-{cfg.valid_day}d": evaluate_day(valid_frame, valid_labels, models, cfg),
        f"holdout T-{cfg.holdout_day}d": evaluate_day(holdout_frame, holdout_labels, models, cfg),
        "sources (holdout)": source_report(holdout_frame, holdout_labels, cfg),
        "importance_gain": dict(sorted(
            zip(cols, models["lambdarank"].feature_importance("gain").round().tolist()),
            key=lambda x: -x[1])),
    }
    write_report(cfg, report)

    # Финальные модели: те же гиперпараметры, все размеченные дни, включая самые свежие.
    log.info("Переобучение на всех днях")
    recent = [_trainable(f, cfg, cols) for f in (valid_frame, holdout_frame)]
    del valid_frame, holdout_frame
    full = pd.concat([train_frame, *recent], ignore_index=True)
    del train_frame, recent
    cfg.model_dir.mkdir(parents=True, exist_ok=True)
    for name in ranker.MEMBERS:
        final = ranker.train(cfg, name, full, cols, rounds=rounds[name])
        final.save_model(str(cfg.model_dir / f"ranker_{name}.txt"))
    (cfg.model_dir / "ranker.txt").unlink(missing_ok=True)  # модель прошлой версии


def write_report(cfg: Config, report: dict) -> None:
    cfg.report_dir.mkdir(parents=True, exist_ok=True)
    (cfg.report_dir / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = []
    for split, variants in report.items():
        if not split.startswith(("valid", "holdout")):
            continue
        lines += [f"**{split}**", "", "| Вариант | NDCG@10 | Recall@10 | Recall@100 |",
                  "|---|---:|---:|---:|"]
        lines += [f"| {n} | {m['ndcg@10']:.4f} | {m['recall@10']:.4f} | {m['recall@100']:.4f} |"
                  for n, m in variants.items()]
        lines.append("")
    lines += ["**Источники кандидатов (holdout)**", "",
              "| Источник | Recall | Целей только из него |", "|---|---:|---:|"]
    lines += [f"| {n} | {m['recall']:.4f} | {m['unique_hits']} |"
              for n, m in report["sources (holdout)"].items()]
    table = "\n".join(lines)
    (cfg.report_dir / "metrics.md").write_text(table + "\n", encoding="utf-8")
    log.info("Метрики:\n%s", table)

    # Подставляем таблицы прямо в README, чтобы цифры не расходились с запуском.
    readme = Path(__file__).resolve().parents[2] / "README.md"
    start, end = "<!-- metrics:start -->", "<!-- metrics:end -->"
    if cfg.report_dir.resolve() == readme.parent / "reports" and readme.exists():
        text = readme.read_text(encoding="utf-8")
        if start in text and end in text:
            head, tail = text.split(start)[0], text.split(end)[1]
            readme.write_text(f"{head}{start}\n{table}\n{end}{tail}", encoding="utf-8")


def predict(cfg: Config, requests_file: str = "requests.parquet",
            output: Path | None = None) -> str:
    """Инференс порциями. Результат запроса не зависит от состава порции."""
    paths = {name: cfg.model_dir / f"ranker_{name}.txt" for name in ranker.MEMBERS}
    if not all(p.exists() for p in paths.values()):
        raise FileNotFoundError("Нет моделей. Сначала: python run.py train")
    models = {name: lgb.Booster(model_file=str(p)) for name, p in paths.items()}
    con = data.connect(cfg)
    data.load(con, cfg)
    data.load_requests(con, cfg, requests_file)
    requests.build_test_requests(con)
    total = con.execute("SELECT count(*) FROM all_req").fetchone()[0]
    n_chunks = max(1, -(-total // cfg.chunk_requests))
    submission.start(con)
    for chunk in range(n_chunks):
        started = time.time()
        # Делим по покупателям: его история читается один раз.
        con.execute(f"""CREATE OR REPLACE TEMP TABLE req AS
                        SELECT * FROM all_req WHERE hash(user_id) % {n_chunks} = {chunk}""")
        if con.execute("SELECT count(*) FROM req").fetchone()[0] == 0:
            continue
        candidates.generate(con, cfg, cutoff=0)
        frame = features.build_features(con, cfg)
        score = ranker.blend(ranker.predict(cfg, models, frame))
        submission.add_chunk(con, cfg, ranker.rank(frame, score))
        log.info("Порция %d/%d (%.0f с)", chunk + 1, n_chunks, time.time() - started)
    digest = submission.save(con, output or cfg.output)
    con.close()
    return digest


def predict_extra(cfg: Config) -> str:
    digest = predict(cfg, "requests_extra.parquet", cfg.output_extra)
    check_consistency(cfg.output, cfg.output_extra)
    return digest


def check_consistency(main: Path, extra: Path) -> None:
    """Общие запросы обоих файлов обязаны получить одинаковую выдачу."""
    if not main.exists():
        return
    frames = [pd.read_csv(p, dtype=str, keep_default_na=False) for p in (main, extra)]
    both = frames[0].merge(frames[1], on="request_id", suffixes=("_main", "_extra"))
    same = int((both["item_ids_main"] == both["item_ids_extra"]).sum())
    log.info("Совпадение с %s: %d из %d общих запросов", main.name, same, len(both))
    if same != len(both):
        raise ValueError("answer.csv и answer_extra.csv расходятся: запустите predict заново")

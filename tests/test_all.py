import csv
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from make_synthetic import make  # noqa: E402

from i2i import candidates, data, features, metrics, pipeline, requests  # noqa: E402
from i2i.config import DAY, Config  # noqa: E402


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    root = tmp_path_factory.mktemp("i2i")
    make(root / "data")
    return Config(data_dir=root / "data", work_dir=root / "work", model_dir=root / "models",
                  report_dir=root / "reports", output=root / "answer.csv",
                  output_extra=root / "answer_extra.csv",
                  memory_limit="1GB", threads=2)


def test_metrics_match_formulas():
    ranked = pd.DataFrame({"request_id": "q", "item_id": [1, 2, 3], "rank": [1, 2, 3]})
    labels = pd.DataFrame({"request_id": ["q", "q", "empty"], "item_id": [2, 9, 5]})
    got = metrics.evaluate(ranked, labels, (10,))
    q = (1 / 1.5849625) / (1 + 1 / 1.5849625)
    assert got["ndcg@10"] == pytest.approx(q / 2, rel=1e-6)   # "empty" даёт ноль
    assert got["recall@10"] == pytest.approx(0.25)


def test_no_future_leak(cfg):
    """Подмена всех событий после отсечки не меняет ни кандидатов, ни признаки."""
    cutoff = -2 * DAY
    con = data.connect(cfg)
    data.load(con, cfg)
    requests.build_pseudo_requests(con, cutoff)
    candidates.generate(con, cfg, cutoff)
    before = features.build_features(con, cfg)
    assert len(before) > 0
    # Запросы фиксируем (их отбор опирается на метки), портим только будущее.
    con.execute(f"UPDATE events SET code = 3, t = t + 1 WHERE t > {cutoff}")
    con.execute(f"""INSERT INTO events SELECT user_id, item_id, 2, 0, microcat_id,
                    location_id, region_id FROM events WHERE t <= {cutoff} LIMIT 500""")
    candidates.generate(con, cfg, cutoff)
    after = features.build_features(con, cfg)
    con.close()
    pd.testing.assert_frame_equal(before, after)


def test_end_to_end_is_reproducible(cfg):
    pipeline.train(cfg)
    first = pipeline.predict(cfg)
    assert pipeline.predict(cfg) == first
    pipeline.train(cfg)                      # переобучение с нуля даёт тот же файл
    assert pipeline.predict(cfg) == first
    with cfg.output.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows and all(len(r["item_ids"].split()) == len(set(r["item_ids"].split())) == 10
                        for r in rows)


def test_extra_does_not_depend_on_chunking(cfg):
    pipeline.predict(cfg)
    one_chunk = pipeline.predict_extra(cfg)          # внутри сверка с answer.csv
    small = replace(cfg, chunk_requests=20)
    assert pipeline.predict_extra(small) == one_chunk

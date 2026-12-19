"""Точка входа: python run.py {train,predict,extra,all} --data-dir data"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from i2i import pipeline  # noqa: E402
from i2i.config import Config  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="i2i рекомендации")
    parser.add_argument("command", choices=["train", "predict", "extra", "all"])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    parser.add_argument("--output-extra", type=Path, default=Path("answer_extra.csv"))
    parser.add_argument("--memory-limit", default="6GB")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    cfg = Config(data_dir=args.data_dir, output=args.output, output_extra=args.output_extra,
                 memory_limit=args.memory_limit, threads=args.threads)
    if args.command in ("train", "all"):
        pipeline.train(cfg)
    if args.command in ("predict", "all"):
        pipeline.predict(cfg)
    has_extra = (cfg.data_dir / "requests_extra.parquet").exists()
    if args.command == "extra" or (args.command == "all" and has_extra):
        pipeline.predict_extra(cfg)


if __name__ == "__main__":
    main()

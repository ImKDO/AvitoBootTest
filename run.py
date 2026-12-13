"""Command-line entry point. The default mode never fits or downloads a model."""
import argparse
from pathlib import Path

from price_model.pipeline import Settings, prepare, get_scores, finish


def configure():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["replay", "train"], default="replay")
    p.add_argument("--profile", choices=["services_v2", "context", "classic"], default="services_v2",
                   help="Training variant. Replay always uses classic.")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--catboost-device", choices=["cuda", "cpu"], default="cpu")
    p.add_argument("--precision", choices=["auto", "fp32", "bf16", "fp16"], default="auto")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--accumulation-steps", type=int, default=4)
    p.add_argument("--folds", type=int, default=3)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--output-dir", type=Path, help="New directory for this run")
    return Settings(root=Path(__file__).resolve().parent, **vars(p.parse_args()))


def main():
    cfg = configure()
    data = prepare(cfg)
    scores, runtime = get_scores(cfg, data)
    finish(cfg, data, scores, runtime)


if __name__ == "__main__":
    main()

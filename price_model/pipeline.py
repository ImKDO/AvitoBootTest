"""Shared stages for the notebook and the command-line interface."""
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

from .data import prepare_data, in_buyer_text, write_json
from .features import offer_inputs, numeric_inputs, likely_identifiers
from .scoring import calibrate
from .votes import combine_scores, ranker_votes, read_ranker

SCORE_FILES = ("train_oof.csv", "val_candidate_scores.csv", "test_candidate_scores.csv")
KEY = ["chat_id", "vertical", "message_id", "start", "end", "price"]


@dataclass
class Settings:
    root: Path
    mode: str = "replay"
    profile: str = "services_v2"
    device: str = "auto"
    catboost_device: str = "cpu"
    precision: str = "auto"
    folds: int = 3
    epochs: int = 3
    batch_size: int = 8
    accumulation_steps: int = 4
    model_name: str = "ai-forever/ruBert-base"
    max_length: int = 256
    learning_rate: float = 2e-5
    head_learning_rate: float = 1e-4
    warmup_ratio: float = 0.1
    output_dir: Path | None = None

    def __post_init__(self):
        if self.mode not in {"replay", "train"}:
            raise ValueError("Choose train or replay")
        if self.profile not in {"classic", "context", "services_v2"}:
            raise ValueError("Choose classic, context or services_v2")
        if self.mode == "replay":
            self.profile = "classic"
        if self.device not in {"cpu", "cuda", "auto"} or self.catboost_device not in {"cpu", "cuda"}:
            raise ValueError("Unsupported device")
        if self.precision not in {"auto", "fp32", "fp16", "bf16"}:
            raise ValueError("Unsupported precision")
        if self.folds < 2 or min(self.epochs, self.batch_size, self.accumulation_steps) < 1:
            raise ValueError("Need at least two folds and positive training parameters")
        if not 128 <= self.max_length <= 512 or self.max_length % 8:
            raise ValueError("max_length must be a multiple of 8 from 128 to 512")
        if self.output_dir is None:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            self.output_dir = self.root / "runs" / f"{self.mode}-{self.profile}-{stamp}"


@dataclass
class Dataset:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    chats: pd.DataFrame
    candidates: pd.DataFrame
    features: pd.DataFrame
    coverage: dict
    windows: list | None


def prepare(cfg):
    """Align the same buyer spans across all stages, without giving val labels to the models."""
    if cfg.mode == "train":
        from .training import resolve_device
        resolve_device(cfg)
    elif not (cfg.root / "reference/scores.zip").is_file():
        raise FileNotFoundError("Replay requires reference/scores.zip from the project archive")
    cfg.output_dir.mkdir(exist_ok=False, parents=True)
    print("Подготовка диалогов и кандидатов…", flush=True)
    train, val, test, tr, va, te, coverage = prepare_data(
        cfg.root / "data", cfg.output_dir, cfg.root / "label_fixes.csv",
        enhanced=cfg.profile == "services_v2")
    chats = pd.concat([train, val, test], ignore_index=True)[["chat_id", "payload"]]
    if not chats.chat_id.is_unique:
        raise ValueError("chat_id must be unique across splits after cleaning")
    candidates = pd.concat([tr, va.assign(label=np.nan), te.assign(label=np.nan)], ignore_index=True)
    windows = [] if cfg.mode == "train" else None
    features = offer_inputs(chats, candidates, windows=windows)
    print("Диалогов train / val / test", len(train), len(val), len(test))
    print("Кандидатов", len(candidates), "· Числовых признаков", numeric_inputs(features).shape[1])
    return Dataset(train, val, test, chats, candidates, features, coverage, windows)


def replay_scores(archive, data):
    """Match saved scores and freshly parsed candidates by exact source location."""
    parts = []
    with ZipFile(archive) as z:
        for name, split in zip(SCORE_FILES, (data.train, data.val, data.test)):
            with z.open(name) as stream:
                part = pd.read_csv(stream, dtype={"chat_id": str, "price": str}, keep_default_na=False,
                                   **({"float_precision": "round_trip"} if int(pd.__version__.split(".")[0]) < 3 else {}))
            if not part.chat_id.isin(split.chat_id).all():
                raise ValueError(f"{name} contains chats from another split")
            parts.append(part)
    scores = pd.concat(parts, ignore_index=True)
    expected = data.candidates[KEY].reset_index(drop=True)
    if not scores[KEY].equals(expected):
        raise ValueError("Saved scores do not match these data or candidate boundaries")
    flags = likely_identifiers(data.candidates, data.features)
    if not np.array_equal(scores.likely_identifier, flags):
        raise ValueError("Identifier filter differs from the saved run")
    if not np.allclose(scores.amount, data.candidates.amount) or not np.array_equal(
            scores.price_len, data.candidates.price_len):
        raise ValueError("Price normalization differs from the saved run")
    return scores


def get_scores(cfg, data):
    if cfg.mode == "replay":
        archive = cfg.root / "reference/scores.zip"
        scores = replay_scores(archive, data)
        top, saved_test = read_ranker(archive)
        runtime = {"mode": "replay", "profile": cfg.profile, "source": "reference/scores.zip"}
    else:
        from .training import AutoTokenizer, cross_fit, resolve_device, torch
        device, dtype = resolve_device(cfg)
        torch.set_num_threads(4)
        print(f"RuBERT {device} {dtype}, CatBoost {cfg.catboost_device}", flush=True)
        from .ranker import fit_ranker
        from .inputs import ruble_tokenizer
        tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, use_fast=True)
        if not tokenizer.is_fast:
            raise ValueError("A fast tokenizer with character offsets is required")
        if cfg.profile != "classic":
            tokenizer = ruble_tokenizer(tokenizer)
        print("Профиль", cfg.profile, "· Токены", tokenizer.tokenize("За 3500₽ заберу"), flush=True)
        top = fit_ranker(cfg, data)
        saved_test = None
        scores = cross_fit(data.train, data.chats, data.candidates, data.features,
                           tokenizer, cfg, device, dtype)
        runtime = {k: v for k, v in vars(cfg).items() if k not in ("root", "output_dir")}
        runtime.update(device=str(device), dtype=str(dtype))
    votes, prior_cut = ranker_votes(data.train, data.test, scores, top, saved_test)
    scores = combine_scores(scores, votes)
    runtime["prior_threshold"] = prior_cut
    test_ids = data.test.loc[data.test.vertical.eq("Services"), "chat_id"]
    # Preserve the same input format for replay of a new run.
    top.loc[~top.chat_id.isin(test_ids)].to_csv(cfg.output_dir / "ranker_top.csv", index=False)
    votes.reindex(test_ids, fill_value="NONE").rename_axis("chat_id").to_csv(
        cfg.output_dir / "ranker_test_votes.csv")
    print(f"Порог offer-ranker-v1 для Services {prior_cut:.6f}", flush=True)
    values = scores[["catboost", "bert", "bert_offer", "blend"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or values.min() < 0 or values.max() > 1.000001:
        raise ValueError("Invalid candidate probabilities")
    return scores, runtime


def validate_answer(test, answer):
    if list(answer.columns) != ["chat_id", "target_price"]:
        raise ValueError("Expected columns chat_id,target_price")
    if not answer.chat_id.is_unique or not answer.chat_id.reset_index(drop=True).equals(
            test.chat_id.reset_index(drop=True)):
        raise ValueError("IDs must exactly match test.csv in order")
    for chat_id, payload, text in zip(answer.chat_id, test.payload, answer.target_price):
        if not isinstance(text, str) or not text.strip() or (
                text != "NONE" and not in_buyer_text(payload, text)):
            raise ValueError(f"Answer is not an exact buyer span in chat {chat_id}")


def finish(cfg, data, scored, runtime):
    """Only train OOF predictions select thresholds. Never adjust them using validation."""
    out = cfg.output_dir
    models, validation, answer = calibrate(data.train, data.val, data.test, scored)
    validate_answer(data.test, answer)
    variant = "one_prior" if cfg.profile == "classic" else "one_prior_" + cfg.profile
    report = {"settings": runtime, "variant": variant, "threshold_source": "train_oof",
              "thresholds": models["blend"]["thresholds"], "prior_threshold": runtime["prior_threshold"],
              "weights": {"Services": {"bert": .4, "catboost": .4, "ranker_vote": .2},
                          "other": {"bert": .5, "catboost": .5}},
              "generator_upper_bound": data.coverage["val"], "models": models,
              "frozen_thresholds": models["blend"]["frozen_thresholds"]}
    if cfg.mode == "replay":
        ref = cfg.root / "reference"
        previous = pd.read_csv(ref / "answer.csv", dtype=str, keep_default_na=False)
        pd.testing.assert_frame_equal(previous, answer, check_dtype=False)
        saved = json.loads((ref / "metrics.json").read_text(encoding="utf-8"))
        if not np.isclose(report["prior_threshold"], saved["prior_threshold"], atol=1e-12, rtol=0.):
            raise ValueError("Ranker threshold differs from reference")
        for vertical, threshold in report["thresholds"].items():
            if not np.isclose(threshold, saved["thresholds"][vertical], atol=1e-12, rtol=0.):
                raise ValueError(f"Different threshold for {vertical}")
        if report["frozen_thresholds"] != saved["frozen_thresholds"]:
            raise ValueError("Validation differs from reference")
        print("Ответ и метрики совпали с контрольным запуском.")
    if cfg.mode == "train" and (cfg.root / "reference/metrics.json").is_file():
        control = json.loads((cfg.root / "reference/metrics.json").read_text(encoding="utf-8"))
        baseline = control["frozen_thresholds"]
        report["reference_val"] = baseline
        report["val_change"] = {v: report["frozen_thresholds"][v]["f1"] - stats["f1"]
                                for v, stats in baseline.items() if isinstance(stats, dict)}
        report["val_change"]["macro_f1"] = report["frozen_thresholds"]["macro_f1"] - baseline["macro_f1"]
    write_json(out / "metrics.json", report)
    validation[["chat_id", "vertical", "target", "target_price"]].to_csv(
        out / "val_predictions.csv", index=False)
    mistakes = validation.loc[validation.target.ne(validation.target_price)]
    mistakes[["chat_id", "vertical", "target", "target_price"]].to_csv(out / "val_errors.csv", index=False)
    answer.to_csv(out / "answer.csv", index=False)
    validate_answer(data.test, pd.read_csv(out / "answer.csv", dtype=str, keep_default_na=False))
    with ZipFile(out / "diagnostics.zip", "w", compression=ZIP_DEFLATED) as z:
        for name, split in zip(SCORE_FILES, (data.train, data.val, data.test)):
            z.writestr(name, scored.loc[scored.chat_id.isin(split.chat_id)].to_csv(index=False))
        for name in ("metrics.json", "history.json", "val_errors.csv", "val_predictions.csv",
                     "generator_upper_bound.json", "answer.csv",
                     "ranker_top.csv", "ranker_test_votes.csv"):
            if (out / name).is_file():
                z.write(out / name, name)
    print(f"Macro-F1 на val {report['frozen_thresholds']['macro_f1']:.6f}")
    print("Результаты", out)
    return report, validation, answer

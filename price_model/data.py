"""Read the three splits and clean training labels only."""
import json
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .candidates import VERTICALS, make_candidates
from .text import amount


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def in_buyer_text(payload, price):
    return any(price in m["text"] for m in json.loads(payload) if not m["side"])


def generator_report(frame, candidates):
    available = set(candidates[["chat_id", "price"]].itertuples(index=False, name=None))
    result = {}
    for vertical in VERTICALS:
        positives = frame.loc[frame.vertical.eq(vertical) & frame.target.ne("NONE")]
        total = len(positives)
        hits = sum((r.chat_id, r.target) in available for r in positives.itertuples())
        source = sum(in_buyer_text(r.payload, r.target) for r in positives.itertuples())
        result[vertical] = {"T": total, "covered": hits, "recall": hits / total if total else 0,
                            "oracle_f1": 2 * hits / (hits + total) if total else 0,
                            "source_covered": source,
                            "source_oracle_f1": 2 * source / (source + total) if total else 0}
    result["oracle_macro_f1"] = float(np.mean([result[v]["oracle_f1"] for v in VERTICALS]))
    return result


def clean_train(frame, candidates, fixes, forbidden_payloads=()):
    """Change train only, with an explicit ledger; quarantine uncertain repairs."""
    data, changes, review = frame.copy(), [], []
    def record(row, after, action, reason):
        if action != "set" or row.target != after:
            changes.append({"chat_id": row.chat_id, "before": row.target, "after": after,
                            "action": action, "reason": reason})
    for fix in fixes.itertuples(index=False):
        matched = data.loc[data.chat_id.eq(fix.chat_id)]
        for row in matched.itertuples():
            record(row, fix.new_target, fix.action, fix.reason)
        if fix.action == "drop":
            data = data.loc[~data.chat_id.eq(fix.chat_id)]
        elif fix.action == "set":
            if fix.new_target != "NONE":
                for row in matched.itertuples():
                    if not in_buyer_text(row.payload, fix.new_target):
                        raise ValueError(f"Manual target is not a buyer span: {fix.chat_id}")
            data.loc[data.chat_id.eq(fix.chat_id), "target"] = fix.new_target
        else:
            raise ValueError(f"Unknown label action: {fix.action}")
    duplicates = data.duplicated(["chat_id", "vertical", "payload", "target"])
    for row in data.loc[duplicates].itertuples():
        record(row, row.target, "drop", "identical copy of the same chat_id")
    data = data.loc[~duplicates]
    conflicts = data.chat_id.duplicated(keep=False)
    for row in data.loc[conflicts].itertuples():
        review.append({**row._asdict(), "reason": "unresolved_duplicate_id"})
        record(row, "", "drop", "unresolved_duplicate_id")
    data = data.loc[~conflicts]
    drop = []
    for row in data.itertuples():
        if row.target == "NONE" or in_buyer_text(row.payload, row.target):
            continue
        trimmed = "".join(c for c in row.target if not unicodedata.category(c).startswith("C")).strip()
        replacement = trimmed if trimmed and in_buyer_text(row.payload, trimmed) else None
        if replacement is None:
            value = amount(trimmed)[0]
            options = candidates.loc[candidates.chat_id.eq(row.chat_id) & candidates.raw_amount.eq(value)]
            canonical = options.sort_values("price_len", ascending=False).drop_duplicates(["message_id", "start"])
            surfaces = canonical.price.unique()
            if value > 0 and len(surfaces) == 1:
                replacement = surfaces[0]
        if replacement is not None:
            data.loc[row.Index, "target"] = replacement
            record(row, replacement, "set", "unambiguous buyer surface; exact source copy")
        else:
            drop.append(row.Index)
            review.append({**row._asdict(), "reason": "target_not_in_buyer; ambiguous or redacted"})
            record(row, "", "drop", "target_not_in_buyer; needs manual review")
    data = data.drop(index=drop)
    overlap = data.payload.isin(set(forbidden_payloads))
    for row in data.loc[overlap].itertuples():
        record(row, "", "drop", "exact dialogue also appears in val")
    return (data.loc[~overlap].reset_index(drop=True),
            pd.DataFrame(changes, columns=["chat_id", "before", "after", "action", "reason"]),
            pd.DataFrame(review, columns=[*frame.columns, "reason"]))


def prepare_data(data_dir, output_dir, fixes_path, *, enhanced=False):
    root, out = Path(data_dir), Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    train, val, test = [pd.read_csv(root / f"{name}.csv", dtype=str, keep_default_na=False)
                        for name in ("train", "val", "test")]
    for split, frame in (("train", train), ("val", val), ("test", test)):
        expected = {"chat_id", "vertical", "payload"}
        if split != "test":
            expected.add("target")
        if not expected.issubset(frame) or frame.empty:
            raise ValueError(f"{split}.csv must be nonempty and contain {sorted(expected)}")
        if frame.chat_id.eq("").any() or not frame.vertical.isin(VERTICALS).all():
            raise ValueError(f"Invalid ID or category in {split}.csv")
        if split != "train" and not frame.chat_id.is_unique:
            raise ValueError(f"Duplicate chat ID in {split}.csv")
    fixes = pd.read_csv(fixes_path, dtype=str, keep_default_na=False)
    # Only missing targets need candidate lookup before the full pass over clean train.
    repair_ids = {r.chat_id for r in train.itertuples()
                  if r.target != "NONE" and not in_buyer_text(r.payload, r.target)}
    raw_candidates = make_candidates(train.loc[train.chat_id.isin(repair_ids)])
    train, changes, review = clean_train(train, raw_candidates, fixes, val.payload)
    train_c, val_c, test_c = [make_candidates(frame, enhanced=enhanced) for frame in (train, val, test)]
    report = {name: generator_report(frame, candidates)
              for name, frame, candidates in (("train", train, train_c), ("val", val, val_c))}
    write_json(out / "generator_upper_bound.json", report)
    changes.to_csv(out / "train_label_changes.csv", index=False)
    review.to_csv(out / "train_label_review.csv", index=False)
    train.to_csv(out / "train_clean.csv", index=False)
    return train, val, test, train_c, val_c, test_c, report


def make_folds(frame, n_folds=3):
    strata = frame.vertical + "_" + frame.target.ne("NONE").astype(str)
    groups = frame.payload.map(lambda text: json.dumps(json.loads(text), sort_keys=True, ensure_ascii=False))
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=42)
    return list(splitter.split(frame, strata, groups))

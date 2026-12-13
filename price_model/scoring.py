"""Rank exact strings, choose category cutoffs on train OOF, evaluate the held-out chats."""

import numpy as np
import pandas as pd

from .candidates import VERTICALS


def choose_prices(frame, winners, thresholds):
    """Apply a cutoff to the single highest-scoring candidate in each chat."""
    best = winners.set_index("chat_id")
    if not best.index.is_unique:
        raise ValueError("Expected one winning price per chat")
    passing = best.prob.ge(best.vertical.map(thresholds))
    out = frame.copy()
    out["target_price"] = frame.chat_id.map(best.price[passing]).fillna("NONE")
    return out


def evaluate(frame):
    result = {}
    for vertical in VERTICALS:
        group = frame.loc[frame.vertical.eq(vertical)]
        p, t = int(group.target_price.ne("NONE").sum()), int(group.target.ne("NONE").sum())
        c = int((group.target_price.eq(group.target) & group.target.ne("NONE")).sum())
        result[vertical] = {"P": p, "T": t, "C": c, "f1": 2 * c / (p + t) if p + t else 0.0}
    result["macro_f1"] = float(np.mean([result[v]["f1"] for v in VERTICALS]))
    return result


def tune_thresholds(frame, winners):
    """Maximise exact F1 on OOF winners. Equal scores must enter together."""
    if not winners.chat_id.is_unique:
        raise ValueError("Rank candidates before calibration")
    thresholds = {}
    for vertical in VERTICALS:
        truth = frame.loc[frame.vertical.eq(vertical)].set_index("chat_id").target
        rows = winners[winners.vertical.eq(vertical)].sort_values("prob", ascending=False)
        correct = rows.price.eq(rows.chat_id.map(truth))
        if not correct.any():
            thresholds[vertical] = 1.01
            continue
        total = int(truth.ne("NONE").sum())
        f1 = 2 * correct.cumsum() / (total + np.arange(1, len(rows) + 1))
        complete = rows.prob.ne(rows.prob.shift(-1))
        thresholds[vertical] = float(rows.loc[f1[complete].idxmax(), "prob"])
    return thresholds


def top_prices(scored):
    """Scores estimate the chance of being the exact answer. Larger amounts break ties."""
    return scored.sort_values(["prob", "amount", "price_len"], ascending=False,
                              kind="stable").drop_duplicates("chat_id")


def diagnostics(predictions, top, candidates, *, offer_head=False):
    """Separate final presence decisions from exact ranking before thresholding."""
    best = top.set_index("chat_id")
    rows = predictions[["chat_id", "vertical", "target", "target_price"]].copy()
    rows["first"] = rows.chat_id.map(best.price)
    locations = ["chat_id", "message_id", "start", "end"]
    if set(locations).issubset(candidates):
        gold = rows.loc[rows.target.ne("NONE"), ["chat_id", "target"]]
        spans = candidates[locations + ["price"]].merge(
            gold, left_on=["chat_id", "price"], right_on=["chat_id", "target"])
        matched = top[locations].merge(spans, on=["chat_id", "message_id"], suffixes=("", "_gold"))
        inside = (matched.start.ge(matched.start_gold) & matched.end.le(matched.end_gold)
                  & (matched.start.gt(matched.start_gold) | matched.end.lt(matched.end_gold)))
        rows["truncated"] = rows.chat_id.isin(matched.loc[inside, "chat_id"])
    if offer_head:
        rows["offer"] = rows.chat_id.map(best.bert_offer).fillna(0.).ge(.5)

    def presence_f1(actual, detected):
        total = int(actual.sum() + detected.sum())
        return 2 * int((actual & detected).sum()) / total if total else 0.

    result = {}
    for vertical, part in rows.groupby("vertical", sort=False):
        actual = part.target.ne("NONE")
        detected = part.target_price.ne("NONE")
        stats = {
            "presence_f1": presence_f1(actual, detected),
            "top1_exact": int((actual & part["first"].eq(part.target)).sum()),
            "extra": int((~actual & detected).sum()),
            "miss": int((actual & ~detected).sum()),
            "wrong_price": int((actual & detected & part.target_price.ne(part.target)).sum()),
        }
        if "truncated" in part:
            stats["truncated_top1"] = int(part.truncated.sum())
        if offer_head:
            stats["offer_head_f1_at_0_5"] = presence_f1(actual, part.offer)
        result[vertical] = stats
    return result


def calibrate(train, val, test, scored):
    """Choose one winner per chat, then fit independent train-only thresholds."""
    report = {}
    eligible = scored.loc[~scored.likely_identifier]
    winners = {name: top_prices(eligible.assign(prob=eligible[name]))
               for name in ("bert", "catboost", "shared", "blend")}
    for name, top in winners.items():
        oof = top.loc[top.chat_id.isin(train.chat_id)]
        thresholds = tune_thresholds(train, oof)
        fitted = choose_prices(train, oof, thresholds)
        report[name] = {
            "thresholds": thresholds,
            "train_oof_calibration": evaluate(fitted),
            "diagnostics": {"train_oof": diagnostics(
                fitted, oof, eligible, offer_head=name == "bert" and "bert_offer" in top)},
        }
    predictions = {}
    for name, top in winners.items():
        predictions[name] = choose_prices(val, top, report[name]["thresholds"])
        report[name]["frozen_thresholds"] = evaluate(predictions[name])
        report[name]["diagnostics"]["val"] = diagnostics(
            predictions[name], top, eligible, offer_head=name == "bert" and "bert_offer" in top)
    answer = choose_prices(test, winners["blend"], report["blend"]["thresholds"])
    return report, predictions["blend"], answer[["chat_id", "target_price"]]

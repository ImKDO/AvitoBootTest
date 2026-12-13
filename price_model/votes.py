"""Combine exact-string votes with base scores, using training labels only."""
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .scoring import tune_thresholds


def read_ranker(archive):
    """The original test export contains the thresholded price, not per-candidate scores."""
    csv_options = {"float_precision": "round_trip"} if int(pd.__version__.split(".")[0]) < 3 else {}
    with ZipFile(archive) as z:
        with z.open("ranker_top.csv") as f:
            top = pd.read_csv(f, dtype={"chat_id": str, "price": str},
                              keep_default_na=False, **csv_options)
        with z.open("ranker_test_votes.csv") as f:
            test = pd.read_csv(f, dtype=str, keep_default_na=False).set_index("chat_id").target_price
    return top, test


def ranker_votes(train, test, scores, top, saved_test=None):
    """Training tops are OOF. Validation targets never participate in voting."""
    top = top.copy()
    top["vertical"] = "Services"
    if not top.chat_id.is_unique or top.price.isin(["", "NONE"]).any():
        raise ValueError("Invalid ranker winners")
    components = top[["ranker", "exact", "offer"]].to_numpy(dtype=float)
    if not np.isfinite(components).all() or (components < 0).any() or (components > 1.000001).any():
        raise ValueError("Invalid ranker branch probabilities")
    average = components.mean(axis=1)
    if not np.allclose(average, top.prob, atol=1e-12, rtol=0.):
        raise ValueError("Ranker score must be the mean of three branch scores")
    top["prob"] = average
    eligible = scores.loc[scores.vertical.eq("Services") & ~scores.likely_identifier]
    available = set(zip(eligible.chat_id, eligible.price))
    test_ids = test.loc[test.vertical.eq("Services"), "chat_id"]
    expected = set(eligible.chat_id)
    if saved_test is not None:
        expected.difference_update(test_ids)
        if not saved_test.index.is_unique or set(test_ids) != set(saved_test.index):
            raise ValueError("Missing or duplicate test votes")
    if set(top.chat_id) != expected or not set(zip(top.chat_id, top.price)) <= available:
        raise ValueError("Ranker winners do not match the candidate set")
    learn = train.loc[train.vertical.eq("Services")]
    oof = top.loc[top.chat_id.isin(learn.chat_id)]
    cutoff = tune_thresholds(learn, oof)["Services"]
    chosen = top.set_index("chat_id")
    votes = chosen.price.where(chosen.prob.ge(cutoff), "NONE")
    if saved_test is not None:
        votes = pd.concat([votes, saved_test], verify_integrity=True)
    votes = votes.rename("target_price")
    if not set(votes[votes.ne("NONE")].items()) <= available:
        raise ValueError("Ranker voted for a non-candidate")
    return votes, cutoff


def combine_scores(scores, votes):
    """A missing or rejected vote contributes zero. It never gives 20% to NONE."""
    out = scores.copy()
    out["shared"] = 0.5 * (scores.bert + scores.catboost)
    service = scores.vertical.eq("Services")
    proposed = scores.chat_id.map(votes).fillna("NONE")
    out["ranker_vote"] = (service & proposed.ne("NONE") & scores.price.eq(proposed)).astype(int)
    out["blend"] = out.shared.where(~service, 0.8 * out.shared + 0.2 * out.ranker_vote)
    return out

"""Training of offer-ranker-v1. No need to import this module for CPU replay."""
import os

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn

from .candidates import CAT_FEATURES
from .features import likely_identifiers, numeric_inputs
from .data import make_folds
from .scoring import top_prices
from .training import tree_scores

RANKER_MODEL = "cointegrated/rubert-tiny2"
RANKER_BRANCHES = ["ranker", "exact", "offer"]


@torch.inference_mode()
def context_embeddings(windows, model_name):
    """Keep the original amounts in features and use a common number inside BERT."""
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).eval()
    marker = tokenizer.encode("1000", add_special_tokens=False)
    if len(marker) != 1 or marker[0] == tokenizer.unk_token_id:
        raise ValueError("The encoder must tokenize '1000' as one known token")
    parts = tokenizer([part for window in windows for part in window],
                      add_special_tokens=False, verbose=False)["input_ids"]
    sequences, positions = [], []
    sep = [tokenizer.sep_token_id]
    for i in range(0, len(parts), 4):
        prev, left, right, reply = parts[i:i + 4]
        prefix = [tokenizer.cls_token_id] + prev[-18:] + sep + left[-20:]
        positions.append(len(prefix))
        sequences.append(torch.tensor(prefix + marker + right[:20] + sep + reply[:18] + sep))

    # Pool the whole window, the marked number and both boundaries. Sort to reduce padding.
    output = np.empty((len(windows), 4 * model.config.hidden_size), dtype=np.float32)
    order = np.argsort([len(seq) for seq in sequences])
    for start in range(0, len(order), 64):
        rows = order[start:start + 64]
        ids = nn.utils.rnn.pad_sequence([sequences[i] for i in rows], batch_first=True,
                                       padding_value=tokenizer.pad_token_id)
        states = model(ids, attention_mask=ids.ne(tokenizer.pad_token_id).long()).last_hidden_state
        pos = torch.tensor([positions[i] for i in rows])
        output[rows] = torch.cat([states[torch.arange(len(rows)), j]
                                 for j in (0, pos, pos - 1, pos + 1)], dim=1).numpy()
    return output


def ranker_inputs(features, embeddings, fit):
    """Fit the transforms on the training dialogues of this fold only."""
    numeric = numeric_inputs(features)
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False, min_frequency=25,
                            dtype=np.float32).fit(features.loc[fit, CAT_FEATURES])
    matrix = np.hstack((numeric.to_numpy(dtype=np.float32),
                        encoder.transform(features[CAT_FEATURES]), embeddings))
    scaler = StandardScaler().fit(matrix[fit])
    return torch.from_numpy(scaler.transform(matrix)).clamp_(-5, 5)


def dialogue_loss(logits, exact, sizes):
    """One loss per chat. Sum probability over occurrences of the same gold string."""
    padded = nn.utils.rnn.pad_sequence(logits.split(sizes), batch_first=True, padding_value=-torch.inf)
    matches = nn.utils.rnn.pad_sequence(exact.split(sizes), batch_first=True, padding_value=False)
    # NONE has a fixed logit of zero. It wins the training label only for negative chats.
    all_logits = torch.cat([padded.new_zeros((len(sizes), 1)), padded], dim=1)
    gold = torch.cat([~matches.any(dim=1, keepdim=True), matches], dim=1)
    correct = all_logits.masked_fill(~gold, -torch.inf)
    return (all_logits.logsumexp(dim=1) - correct.logsumexp(dim=1)).mean()


def price_probabilities(candidates, logits):
    """Softmax with NONE, marginalised over identical surface strings in one chat."""
    scores = pd.Series(logits, index=candidates.index)
    offsets = scores.groupby(candidates.chat_id).transform("max").clip(lower=0)
    weights = np.exp(scores - offsets)
    total = np.exp(-offsets) + weights.groupby(candidates.chat_id).transform("sum")
    return (weights.groupby([candidates.chat_id, candidates.price]).transform("sum") / total).to_numpy()


def train_ranker(inputs, candidates, fit, predict, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    groups = list(candidates.loc[fit].groupby("chat_id", sort=False).groups.values())
    exact = torch.tensor(candidates.label.eq(1).to_numpy())
    model = nn.Sequential(
        nn.Dropout(.15), nn.Linear(inputs.shape[1], 128), nn.BatchNorm1d(128), nn.GELU(),
        nn.Dropout(.4), nn.Linear(128, 64), nn.BatchNorm1d(64), nn.GELU(), nn.Dropout(.4),
        nn.Linear(64, 1),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0025)
    logits = []
    for epoch in range(9):
        model.train()
        rng.shuffle(groups)
        batches = [groups[i:i + 96] for i in range(0, len(groups), 96)]
        # BatchNorm needs two rows. Merge a singleton tail with the preceding batch.
        if len(batches) > 1 and sum(map(len, batches[-1])) == 1:
            tail = batches.pop()
            batches[-1].extend(tail)
        for batch in batches:
            idx = np.concatenate(batch)
            output = model(inputs[idx]).flatten()
            loss = dialogue_loss(output, exact[idx], [len(group) for group in batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        # A fixed average over epochs 3–9, without early stopping on held-out labels.
        if epoch >= 2:
            model.eval()
            with torch.no_grad():
                logits.append(model(inputs[predict]).flatten().numpy())
    return price_probabilities(candidates.loc[predict], np.mean(logits, axis=0))


def score_ranker_folds(train, candidates, features, embeddings, folds, device):
    """Score each training chat once and average held-out predictions across folds."""
    covered = candidates.loc[candidates.label.eq(1), "chat_id"]
    usable = train.target.eq("NONE") | train.chat_id.isin(covered)
    external = ~candidates.chat_id.isin(train.chat_id).to_numpy()
    scores = np.zeros((len(candidates), len(RANKER_BRANCHES)))
    for k, (learn, dev) in enumerate(folds):
        fit_ids = train.iloc[learn].loc[usable.iloc[learn], "chat_id"]
        fit = candidates.chat_id.isin(fit_ids).to_numpy()
        predict = external | candidates.chat_id.isin(train.iloc[dev].chat_id).to_numpy()
        x = ranker_inputs(features, embeddings, fit)
        scores[predict, 0] += train_ranker(x, candidates, fit, predict, 42 + k)
        scores[predict, 1] += tree_scores(features, candidates, fit, predict, exact=True, device=device)
        scores[predict, 2] += tree_scores(features, candidates, fit, predict, exact=False, device=device)
        print(f"offer-ranker-v1 · Fold {k + 1}/{len(folds)} complete", flush=True)
    scores[external] /= len(folds)
    fields = ["chat_id", "vertical", "price", "amount", "price_len"]
    return candidates[fields].assign(**dict(zip(RANKER_BRANCHES, scores.T)), prob=scores.mean(axis=1))


def fit_ranker(cfg, data):
    """Learn on all categories. Only Services uses the resulting prices."""
    print(f"offer-ranker-v1 · {RANKER_MODEL} · {len(data.windows)} windows", flush=True)
    embeddings = context_embeddings(data.windows, RANKER_MODEL)
    splits = make_folds(data.train, cfg.folds)
    raw = score_ranker_folds(data.train, data.candidates, data.features, embeddings,
                             splits, cfg.catboost_device)
    valid = ~likely_identifiers(data.candidates, data.features)
    best = top_prices(raw.loc[valid & raw.vertical.eq("Services")])
    return best[["chat_id", "price", *RANKER_BRANCHES, "prob"]].reset_index(drop=True)

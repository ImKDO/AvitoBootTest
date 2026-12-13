"""Fast-tokenizer character alignment, context windows, RuBERT heads and losses."""
import json
import math
from bisect import bisect_left, bisect_right
from functools import partial

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .candidates import VERTICALS
from .text import tokenize
from .inputs import pack_context


def context_turns(messages, index):
    meaningful = [j for j, m in enumerate(messages)
                  if j != index and any(t.kind != "punct" for t in tokenize(m["text"]))]
    before = [j for j in meaningful if j < index]
    after = [j for j in meaningful if j > index]
    previous_seller = [j for j in before if messages[j]["side"]][-1:]
    next_seller = [j for j in after if messages[j]["side"]][:1]
    buyer = [j for j in before if not messages[j]["side"]][-1:]
    buyer = buyer or [j for j in after if not messages[j]["side"]][:1]
    return [("Предыдущий" if j < index else "Следующий") +
            (" продавец: " if messages[j]["side"] else " покупатель: ") + messages[j]["text"]
            for j in sorted(set(previous_seller + next_seller + buyer))]


def mention_ids(candidates):
    """IDs are unique across chats, including when a chat spans several windows."""
    groups = candidates.groupby(["chat_id", "message_id", "anchor"], sort=False).ngroup()
    return groups.where(candidates.anchor.ge(0), -1).to_numpy(dtype=np.int64)


def make_examples(frame, candidates, tokenizer, scaler, max_length=256, context_length=96,
                  *, numeric_features, profile="classic"):
    """Tokenize once. A long message gets windows; each candidate belongs to one."""
    body_length = max_length - context_length - 3  # CLS, SEP, SEP for a BERT pair.
    if body_length < 16:
        raise ValueError("Leave at least 16 tokens for the buyer message")
    if candidates.empty:
        return []
    if not numeric_features.index.equals(candidates.index):
        raise ValueError("Numeric features must follow the candidate row order")
    values = scaler.transform(numeric_features).astype(np.float32).clip(-5, 5)
    categories = candidates.vertical.map({v: i for i, v in enumerate(VERTICALS)}).to_numpy()
    values = np.c_[values, np.eye(len(VERTICALS), dtype=np.float32)[categories]]
    groups = mention_ids(candidates) if profile == "services_v2" else None
    weak = candidates.weak_money.to_numpy(np.float32) if groups is not None else None
    payloads = {r.chat_id: json.loads(r.payload) for r in frame.itertuples()}
    examples = []
    for (chat_id, message_id), positions in candidates.groupby(["chat_id", "message_id"], sort=False).indices.items():
        messages = payloads[chat_id]
        message = messages[int(message_id)]
        if message["side"]:
            raise ValueError("A price candidate must belong to the buyer")
        body = tokenizer(message["text"], add_special_tokens=False, return_offsets_mapping=True)
        offsets = body["offset_mapping"]
        starts, ends = [a for a, _ in offsets], [b for _, b in offsets]
        spans = []
        for position in positions:
            row = candidates.iloc[position]
            a, b = bisect_right(ends, row.start), bisect_left(starts, row.end)
            if a >= b or row.price != message["text"][row.start:row.end]:
                raise ValueError(f"Cannot align candidate: {chat_id}, {row.price!r}")
            if b - a > body_length:
                raise ValueError(f"Price exceeds the token window: {chat_id}")
            spans.append((a, b, int(position)))
        lines = context_turns(messages, int(message_id))
        dynamic = profile != "classic" and candidates.vertical.iat[positions[0]] == "Services"
        stats = {}
        if dynamic:
            context, stats = pack_context(messages, int(message_id), lines, tokenizer,
                                          min(len(starts), body_length), max_length, context_length)
        else:
            context = []
            budget = (context_length - max(0, len(lines) - 1)) // max(1, len(lines))
            for line in lines:
                ids = tokenizer(line, add_special_tokens=False)["input_ids"]
                if len(ids) > budget:
                    tail = max(1, budget // 3)
                    ids = ids[:budget - tail] + ids[-tail:]
                if context:
                    context.append(tokenizer.sep_token_id)
                context.extend(ids)
        pending = sorted(spans)
        while pending:
            a, b, _ = pending[0]
            lo = max(0, min(a - (body_length - (b - a)) // 2, len(starts) - body_length))
            hi = lo + body_length
            selected = [s for s in pending if lo <= s[0] and s[1] <= hi]
            pending = [s for s in pending if not (lo <= s[0] and s[1] <= hi)]
            # BERT pair: CLS + buyer + SEP + context + SEP. Works with Transformers 4 and 5.
            ids = body["input_ids"][lo:hi]
            input_ids = [tokenizer.cls_token_id] + ids + [tokenizer.sep_token_id] + context + [tokenizer.sep_token_id]
            encoded = {"input_ids": input_ids, "attention_mask": [1] * len(input_ids),
                       "token_type_ids": [0] * (len(ids) + 2) + [1] * (len(context) + 1)}
            if len(input_ids) > max_length:
                raise ValueError("Context exceeded the encoder window")
            row_ids = [s[2] for s in selected]
            examples.append({"tokens": encoded, "context_stats": stats,
                             "groups": groups[row_ids] if groups is not None else None,
                             "weak_money": weak[row_ids] if weak is not None else None,
                             "spans": [(1 + x - lo, 1 + y - lo) for x, y, _ in selected],
                             "features": values[row_ids],
                             "labels": candidates.iloc[row_ids].label.to_numpy(dtype=np.float32),
                             "rows": row_ids})
    return examples


def collate_examples(rows, tokenizer):
    tokens = tokenizer.pad([r["tokens"] for r in rows], padding=True,
                           pad_to_multiple_of=8, return_tensors="pt")
    owners = [i for i, r in enumerate(rows) for _ in r["spans"]]
    return {"tokens": tokens, "owners": torch.tensor(owners, dtype=torch.long),
            "spans": torch.tensor([s for r in rows for s in r["spans"]], dtype=torch.long),
            "features": torch.from_numpy(np.concatenate([r["features"] for r in rows])),
            "labels": torch.from_numpy(np.concatenate([r["labels"] for r in rows])),
            "rows": [i for r in rows for i in r["rows"]]}


def batches(examples, tokenizer, batch_size, shuffle=False):
    order = sorted(range(len(examples)), key=lambda i: len(examples[i]["tokens"]["input_ids"]))
    groups = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    if shuffle:
        np.random.shuffle(groups)
    return DataLoader(examples, batch_sampler=groups,
                      collate_fn=partial(collate_examples, tokenizer=tokenizer))


def span_means(hidden, owners, spans):
    prefix = F.pad(hidden.float().cumsum(dim=1), (0, 0, 1, 0))
    return (prefix[owners, spans[:, 1]] - prefix[owners, spans[:, 0]]) / (spans[:, 1] - spans[:, 0]).unsqueeze(1)


def forward_batch(model, batch, device):
    return model({k: v.to(device) for k, v in batch["tokens"].items()},
                 batch["owners"].to(device), batch["spans"].to(device), batch["features"].to(device))


def optimizer_groups(model, learning_rate, head_learning_rate):
    groups = []
    for module, rate in ((model.encoder, learning_rate), (model.head, head_learning_rate)):
        named = [(name, p) for name, p in module.named_parameters() if p.requires_grad]
        for decay in (True, False):
            params = [p for name, p in named
                      if (not (name.endswith("bias") or "LayerNorm" in name or "layer_norm" in name)) == decay]
            if params:
                groups.append({"params": params, "lr": rate, "weight_decay": 0.01 if decay else 0.})
    return groups


# The additional boundary penalty applies only during training.
BOUNDARY_WEIGHT = 2.0


def span_vectors(hidden, owners, spans):
    """Spans are half-open token intervals inside each candidate's own window."""
    return torch.cat([
        hidden[owners, 0].float(),
        hidden[owners, spans[:, 0]].float(),
        hidden[owners, spans[:, 1] - 1].float(),
        span_means(hidden, owners, spans),
    ], dim=1)


class OfferPriceBert(nn.Module):
    """A shared encoder with an optional money head for Services."""

    def __init__(self, encoder, feature_count, *, money_head=False):
        super().__init__()
        self.encoder = encoder
        # Keep all non-encoder parameters under head for optimizer_groups.
        self.head = nn.ModuleDict({
            "text": nn.Sequential(nn.Linear(4 * encoder.config.hidden_size, 192),
                                  nn.LayerNorm(192), nn.GELU(), nn.Dropout(0.1)),
            "numeric": nn.Sequential(nn.Linear(feature_count, 96),
                                     nn.LayerNorm(96), nn.GELU(), nn.Dropout(0.1)),
            "offer": nn.Sequential(nn.Linear(288, 64), nn.GELU(), nn.Linear(64, 1)),
            "price": nn.Sequential(nn.Linear(288, 64), nn.GELU(), nn.Linear(64, 1)),
        })

        if money_head:
            self.head["money"] = nn.Sequential(nn.Linear(288, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, tokens, owners, spans, features):
        hidden = self.encoder(**tokens).last_hidden_state
        text = self.head["text"](span_vectors(hidden, owners, spans))
        numeric = self.head["numeric"](features)
        shared = torch.cat([text, numeric], dim=1)
        outputs = [self.head["offer"](shared), self.head["price"](shared)]
        if "money" in self.head:
            outputs.append(self.head["money"](shared))
        return torch.cat(outputs, dim=1)


def multitask_losses(logits, labels, sizes):
    """Return mean detection and conditional ranking losses per chat, in FP32.

    make_candidates marks every exact copy as 1. In a positive chat, 0 means
    an overlapping spelling of the same mention. Other amounts have NaN labels.
    They compete in ranking but do not receive the extra boundary penalty.
    """
    pad = nn.utils.rnn.pad_sequence
    values = pad(logits.float().split(sizes), batch_first=True, padding_value=-torch.inf)
    targets = pad(labels.float().split(sizes), batch_first=True, padding_value=torch.nan)
    exact = targets.eq(1)
    present = exact.any(dim=1)
    # Max pooling ignores padding and does not reward repeated copies of an offer.
    offer_logits = values[:, :, 0].amax(dim=1)
    detection = F.binary_cross_entropy_with_logits(offer_logits, present.float())

    rank = values[:, :, 1]
    hard = targets.eq(0) & present[:, None]
    denominator = (rank + hard.float() * math.log(BOUNDARY_WEIGHT)).logsumexp(dim=1)
    # NONE chats have no ranking target. Give them a finite numerator even in
    # all-negative batches so backward never differentiates logsumexp(-inf, ...).
    correct = rank.masked_fill(present[:, None] & ~exact, -torch.inf).logsumexp(dim=1)
    ranking = (denominator - correct).masked_fill(~present, 0.).mean()
    return detection, ranking


def multitask_probabilities(candidates, logits):
    """Return P(exact price) and P(any offer) in original candidate order."""
    if logits.shape != (len(candidates), 2):
        raise ValueError("Expected one pair of logits per candidate")
    chat = candidates.chat_id
    offer = pd.Series(logits[:, 0], index=candidates.index, dtype=np.float64)
    strongest = offer.groupby(chat, sort=False).transform("max")
    presence = np.exp(-np.logaddexp(0., -strongest))
    rank = pd.Series(logits[:, 1], index=candidates.index, dtype=np.float64)
    weights = np.exp(rank - rank.groupby(chat, sort=False).transform("max"))
    exact = weights.groupby([chat, candidates.price], sort=False).transform("sum")
    conditional = exact / weights.groupby(chat, sort=False).transform("sum")
    return (presence * conditional).to_numpy(), presence.to_numpy()

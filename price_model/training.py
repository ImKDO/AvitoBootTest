"""Fold training with a single shared RuBERT and a single CatBoost per split."""
import math
import os

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import StandardScaler
from torch.utils.checkpoint import checkpoint
from tqdm.auto import tqdm

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from .candidates import VERTICALS
from .data import make_folds, write_json
from .hierarchy import MONEY_LOSS_WEIGHT, grouped_logits
from .features import CATEGORIES, likely_identifiers, numeric_inputs
from .rubert import (OfferPriceBert, batches, collate_examples, forward_batch, mention_ids,
                     make_examples, multitask_losses, multitask_probabilities, optimizer_groups)


def tree_scores(features, candidates, fit, predict, *, exact=True, device="cpu"):
    """Two related targets. The exact branch also sees lower offers as competitors."""
    if exact:
        words = CountVectorizer(binary=True, max_features=600, dtype=np.uint8)
        words.fit(candidates.loc[fit, "text"])
        bag = words.transform(candidates.text)
        features = pd.concat([features, pd.DataFrame(bag.toarray(), columns=words.get_feature_names_out())], axis=1)
    else:
        fit = fit & candidates.label.notna().to_numpy()
    backend = {"task_type": "GPU", "devices": "0"} if device == "cuda" else {"task_type": "CPU"}
    model = CatBoostClassifier(
        iterations=500 if exact else 380, depth=6, learning_rate=.08 if exact else .075,
        l2_leaf_reg=5, bootstrap_type="Bernoulli", subsample=.9,
        cat_features=CATEGORIES, thread_count=4, random_seed=42, verbose=False,
        allow_writing_files=False, **backend,
    )
    model.fit(features.loc[fit], candidates.loc[fit, "label"].eq(1).astype(int))
    return model.predict_proba(features.loc[predict])[:, 1]


def resolve_device(args):
    """Fail before data preparation when a requested CUDA runtime is missing."""
    cuda = torch.cuda.is_available()
    if not cuda and "cuda" in (args.device, args.catboost_device):
        raise RuntimeError("CUDA недоступна. Выберите GPU в Colab или проверьте установку PyTorch с CUDA.")
    name = ("cuda" if cuda else "cpu") if args.device == "auto" else args.device
    bf16 = (name == "cuda" and torch.cuda.get_device_capability()[0] >= 8
            and torch.cuda.is_bf16_supported())
    precision = args.precision
    if precision == "auto":
        precision = "fp32" if name == "cpu" else ("bf16" if bf16 else "fp16")
    if name == "cpu" and precision != "fp32":
        raise ValueError("Use --precision auto or fp32 on CPU")
    if precision == "bf16" and not bf16:
        raise ValueError("This GPU does not support bf16. Use --precision auto or fp16.")
    return torch.device(name), {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]


def dialogue_batches(examples, candidates, window_limit):
    """Group all windows of a chat before packing minibatches with similar lengths."""
    ids = candidates.chat_id.to_numpy()
    groups = {}
    for window in examples:
        key = ids[window["rows"][0]]
        groups.setdefault(key, []).append(window)
    ordered = sorted(groups.values(), key=lambda chat: max(len(w["tokens"]["input_ids"]) for w in chat))
    packed, current, size = [], [], 0
    for chat in ordered:
        if current and size + len(chat) > window_limit:
            packed.append(current)
            current, size = [], 0
        current.append(chat)
        size += len(chat)
    if current:
        packed.append(current)
    return packed


def batch_loss(model, tokenizer, chats, window_limit, device, dtype, *, components=False):
    """Encode long chats in chunks, then compute the objectives on complete chats."""
    windows = [window for chat in chats for window in chat]
    sizes = [sum(len(window["rows"]) for window in chat) for chat in chats]
    logits, labels = [], []
    for i in range(0, len(windows), window_limit):
        batch = collate_examples(windows[i:i + window_limit], tokenizer)
        labels.append(batch["labels"])
        with torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32):
            if len(windows) > window_limit:
                # Retain only the inputs of oversized chats until backward. Keep CUDA
                # tensors as checkpoint arguments so dropout can replay the same RNG.
                inputs = {k: v.to(device) for k, v in batch["tokens"].items()}
                output = checkpoint(model, inputs, batch["owners"].to(device),
                                    batch["spans"].to(device), batch["features"].to(device),
                                    use_reentrant=False)
            else:
                output = forward_batch(model, batch, device)
        logits.append(output.float())
    values = torch.cat(logits)
    targets = torch.cat(labels).to(device)
    extra = ()
    if values.shape[1] == 3:
        groups = np.concatenate([w["groups"] for w in windows])
        hints = np.concatenate([w["weak_money"] for w in windows])
        values, aux, _ = grouped_logits(values, groups, targets, hints)
        extra = (MONEY_LOSS_WEIGHT * aux,)
    losses = torch.stack((*multitask_losses(values, targets, sizes), *extra))
    return losses if components else losses.sum()


def fine_tune(model, tokenizer, packed, args, device, dtype, seed):
    if not packed:
        raise ValueError("No training chats with usable candidates")
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.AdamW(optimizer_groups(model, args.learning_rate, args.head_learning_rate))
    updates = math.ceil(len(packed) / args.accumulation_steps) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(updates * args.warmup_ratio), updates)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    model.train()
    history = {"loss": [], "offer_loss": [], "price_loss": []}
    if args.profile == "services_v2":
        history["weighted_money_loss"] = []
    for epoch in range(args.epochs):
        rng.shuffle(packed)
        total_loss = torch.zeros(len(history) - 1, device=device)
        total_chats = 0
        starts = range(0, len(packed), args.accumulation_steps)
        for start in tqdm(starts, desc=f"Epoch {epoch + 1}/{args.epochs}"):
            step = packed[start:start + args.accumulation_steps]
            # A long chat may occupy a whole minibatch. Give each chat the same
            # weight within the optimizer update, including the final short step.
            n_chats = sum(map(len, step))
            optimizer.zero_grad(set_to_none=True)
            for chats in step:
                losses = batch_loss(model, tokenizer, chats, args.batch_size, device, dtype,
                                    components=True)
                scaler.scale(losses.sum() * (len(chats) / n_chats)).backward()
                total_loss += losses.detach() * len(chats)
            total_chats += n_chats
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                scheduler.step()
        means = (total_loss / total_chats).tolist()
        history["loss"].append(sum(means))
        history["offer_loss"].append(means[0])
        history["price_loss"].append(means[1])
        if len(means) == 3:
            history["weighted_money_loss"].append(means[2])
        print("  ".join(f"{name} {values[-1]:.5f}" for name, values in history.items()), flush=True)
    return history


@torch.inference_mode()
def predict(model, tokenizer, examples, candidates, args, device, dtype):
    model.eval()
    shape = (len(candidates), 3 if args.profile == "services_v2" else 2)
    logits = np.full(shape, np.nan, dtype=np.float32)
    for batch in batches(examples, tokenizer, args.batch_size):
        with torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32):
            values = forward_batch(model, batch, device)
        logits[batch["rows"]] = values.float().cpu().numpy()
    if not np.isfinite(logits).all():
        raise ValueError("Missing or non-finite BERT logits")
    if args.profile == "services_v2":
        adjusted, _, money = grouped_logits(torch.from_numpy(logits), mention_ids(candidates))
        return (*multitask_probabilities(candidates, adjusted.numpy()), money.numpy())
    return multitask_probabilities(candidates, logits)


def bert_fold(chats, candidates, fit, score, tokenizer, args, device, dtype, seed,
              *, numeric_features):
    torch.manual_seed(seed)
    train_c, predict_c = candidates.loc[fit], candidates.loc[score]
    train_x, predict_x = numeric_features.loc[fit], numeric_features.loc[score]
    scaler = StandardScaler().fit(train_x)
    model = OfferPriceBert(AutoModel.from_pretrained(args.model_name),
                           train_x.shape[1] + len(VERTICALS), money_head=args.profile == "services_v2").to(device)
    if args.max_length > model.encoder.config.max_position_embeddings:
        raise ValueError("Requested length exceeds the encoder's maximum sequence length")
    train_windows = make_examples(chats, train_c, tokenizer, scaler, args.max_length,
                                  numeric_features=train_x, profile=args.profile)
    packed = dialogue_batches(train_windows, train_c, args.batch_size)
    history = fine_tune(model, tokenizer, packed, args, device, dtype, seed)
    predict_windows = make_examples(chats, predict_c, tokenizer, scaler, args.max_length,
                                    numeric_features=predict_x, profile=args.profile)
    for name, windows in (("fit", train_windows), ("predict", predict_windows)):
        stats = [w["context_stats"] for w in windows if w["context_stats"]]
        history[name + "_context"] = {"windows": len(stats), **{
            key: sum(int(s[key]) for s in stats) for key in ("old_cut", "neighbor_cut", "opener_added")}}
    return predict(model, tokenizer, predict_windows, predict_c, args, device, dtype), history


def cross_fit(train, chats, candidates, features, tokenizer, args, device, dtype):
    covered = candidates.loc[candidates.label.eq(1), "chat_id"]
    # A missing gold span must not become an artificial NONE label.
    usable = train.target.eq("NONE") | train.chat_id.isin(covered)
    external = ~candidates.chat_id.isin(train.chat_id).to_numpy()
    scored = candidates[["chat_id", "vertical", "message_id", "start", "end",
                         "price", "amount", "price_len"]].copy()
    scored["likely_identifier"] = likely_identifiers(candidates, features)
    numeric = numeric_inputs(features)
    offer_scores = np.zeros(len(scored))
    money_scores = np.zeros(len(scored))
    scores = np.zeros((len(scored), 2))
    history = []
    for fold, (learn, dev) in enumerate(make_folds(train, args.folds)):
        print(f"Fold {fold + 1}/{args.folds}", flush=True)
        fit_ids = train.iloc[learn].loc[usable.iloc[learn], "chat_id"]
        fit = candidates.chat_id.isin(fit_ids).to_numpy()
        score = external | candidates.chat_id.isin(train.iloc[dev].chat_id).to_numpy()
        # Fit the single exact-answer tree before allocating RuBERT on the GPU.
        scores[score, 1] += tree_scores(features, candidates, fit, score,
                                        device=args.catboost_device)
        outputs, losses = bert_fold(chats, candidates, fit, score, tokenizer,
                                    args, device, dtype, 42 + fold, numeric_features=numeric)
        probabilities, presence = outputs[:2]
        if args.profile == "services_v2":
            money_scores[score] += outputs[2]
        scores[score, 0] += probabilities
        offer_scores[score] += presence
        history.append({"fold": fold + 1, **losses})
        write_json(args.output_dir / "history.json", history)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    scores[external] /= args.folds
    scored["bert"], scored["catboost"] = scores.T
    offer_scores[external] /= args.folds
    scored["bert_offer"] = offer_scores
    if args.profile == "services_v2":
        money_scores[external] /= args.folds
        if not np.isfinite(money_scores[scored.vertical.eq("Services")]).all():
            raise ValueError("Missing Services money probabilities")
        scored["bert_money"] = money_scores
        for field in ("anchor", "variant_rule", "weak_money"):
            scored[field] = candidates[field]
    scored["bert_price_given_offer"] = np.divide(
        scores[:, 0], offer_scores, out=np.zeros_like(offer_scores), where=offer_scores > 0)
    scored["blend"] = 0.5 * (scored.bert + scored.catboost)
    return scored

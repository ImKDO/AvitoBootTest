"""Build exact buyer spans, features and weak labels from one split."""

import json
import math

import numpy as np
import pandas as pd
from .mentions import buyer_mentions, mention_amount
from .text import (amount, candidate_signals, cue_distance,
                                has_cue, mask_numbers, nuisance_before,
                                preprocess_turn, price_mentions, tokenize)

VERTICALS = ["Goods", "Transport", "Realty", "Services"]
CUES = {
    "offer_distance": ("забер", "забра", "купл", "готов", "предлаг", "предлож", "отдад", "отдам", "устро", "возьм"),
    "budget_distance": ("бюджет", "максимум", "потолок", "рассчитыв", "располага", "на руках", "улож", "думал", "ожидал", "планировал"),
    "discount_distance": ("скидк", "скин", "сброс", "уступ"),
    "delivery_distance": ("доставк", "пересыл", "сдэк", "курьер"),
    "exchange_distance": ("обмен", "доплат"),
    "quantity_distance": ("шт", "см", "мм", "м²", "м2", "км", "час", "лет", "год"),
    "past_distance": ("покупал", "купил", "продан", "продал", "уехал", "нашел", "нашёл"),
    "confirmation_distance": ("верно", "правильно", "окончательн", "все так же", "всё так же", "то есть"),
    "comparison_distance": ("у них", "рыночн", "предлагают", "нашел", "нашёл", "перепродаж"),
    "rejection_distance": ("дорого", "дороговато", "многовато", "не потяну", "не устраивает", "не готов"),
}
CAT_FEATURES = ["vertical", "unit_form", "context_hint"]
FEATURES = ["text", *CAT_FEATURES, "log_amount", "has_unit", "price_len", "position",
            "prev_price_question", "prev_measure_question", "same_as_seller",
            "direct_offer", "measure_context",
            "ends_period", "next_is_period", "currency_mixed", "scale_inferred",
            "amount_rank", "higher_count", "ratio_to_max", "ratio_to_median",
            "ratio_to_seller", "message_max", "candidate_count", *CUES]
PRICE_QUESTION = ("цена", "цены", "цену", "цене", "ценой", "бюджет", "сумм", "край")
MEASURE_QUESTION = ("пробег", "одометр", "температур", "градус", "вес", "рост", "мощност", "размер", "площад", "метраж", "диаметр", "объем", "объём", "штук", "лет", "час", "км", "год")


def comparison_features(candidates):
    """Normalize once per dialogue; array operations avoid repeated DataFrame copies."""
    result = candidates.copy()
    count = len(result)
    values = result.amount.to_numpy(dtype=float, copy=True)
    currencies = result.currency.to_numpy(copy=True)
    nuisance = result.nuisance.to_numpy(dtype=bool)
    explicit = result.explicit.to_numpy(dtype=bool)
    seller = result.seller_anchor.to_numpy(dtype=float)
    money_cue = result[["offer_distance", "budget_distance"]].min(axis=1).to_numpy(dtype=float)
    quantity = result.quantity_distance.to_numpy(dtype=float)
    messages = result.message_id.to_numpy()
    features = {name: np.zeros(count) for name in (
        "currency_mixed", "scale_inferred", "amount_rank", "higher_count", "ratio_to_max",
        "ratio_to_median", "ratio_to_seller", "message_max", "candidate_count")}
    for positions in result.groupby("chat_id", sort=False).indices.values():
        known = set(currencies[positions]) - {"unknown"}
        replacement = next(iter(known)) if len(known) == 1 else "RUB"
        currencies[positions] = [replacement if c == "unknown" else c for c in currencies[positions]]
        features["currency_mixed"][positions] = int(len(known) > 1)
        for code in set(currencies[positions]):
            at = positions[currencies[positions] == code]
            current = values[at].copy()
            anchors = np.unique(current[~nuisance[at] & explicit[at] & (current >= 1000)])
            if not len(anchors):
                eligible = ~nuisance[at] & (current >= 10000) & (money_cue[at] <= 25) & (quantity[at] > money_cue[at])
                anchors = np.unique(current[eligible])
            anchors = np.r_[anchors, np.unique(seller[at][seller[at] >= 1000])]
            anchor = float(np.exp(np.median(np.log(anchors)))) if len(anchors) else 0
            if anchor >= 1000:
                small = ~explicit[at] & (current > 0) & (current < 10000)
                factors = np.array([1., 1000., 1e6])
                distances = np.abs(np.log(current[small, None] * factors / anchor))
                order = distances.argsort(axis=1)
                selected = factors[order[:, 0]]
                gap = np.take_along_axis(distances, order, axis=1)
                selected[gap[:, 1] - gap[:, 0] <= math.log(2)] = 1
                current[small] *= selected
                features["scale_inferred"][at[small]] = selected != 1
            values[at] = current
            unique, ranks = np.unique(current, return_inverse=True)
            features["amount_rank"][at] = ranks / max(1, len(unique) - 1)
            features["higher_count"][at] = len(unique) - 1 - ranks
            features["ratio_to_max"][at] = np.log1p(current) - np.log1p(unique.max())
            features["ratio_to_median"][at] = np.log1p(current) - np.log1p(np.median(unique))
            features["ratio_to_seller"][at] = np.log1p(current) - np.log1p(seller[at])
            maxima = {}
            for message, value in zip(messages[at], current):
                maxima[message] = max(maxima.get(message, 0), value)
            features["message_max"][at] = current == [maxima[message] for message in messages[at]]
            features["candidate_count"][at] = len(unique)
    result["amount"], result["currency"] = values, currencies
    result["log_amount"] = np.log1p(values)
    for name, value in features.items():
        result[name] = value
    return result


def build_context(messages, turns, index, start, end):
    """Nearby buyer/seller turns, including the first seller reply after the offer."""
    before = [j for j in range(index) if turns[j]]
    after = [j for j in range(index + 1, len(messages)) if turns[j]]
    previous_seller = [j for j in before if messages[j]["side"]][-1:]
    next_seller = [j for j in after if messages[j]["side"]][:1]
    selected = sorted(set(before[-3:] + after[:3] + previous_seller + next_seller + [index]))
    parts = []
    for j in selected:
        if j == index:
            text = messages[j]["text"]
            local = f"{text[max(0, start - 120):start]} ЦЕНА {text[start:end]} КОНЕЦ {text[end:end + 120]}"
            parts.append("текущий " + preprocess_turn(local, False))
        else:
            parts.append(("предыдущий " if j < index else "следующий ") + turns[j])
    return " ".join(parts)


def make_candidates(frame, *, enhanced=False):
    """Keep ambiguous mentions. Both branches use the same candidates."""
    rows = []
    for row in frame.itertuples(index=False):
        messages, target = json.loads(row.payload), getattr(row, "target", None)
        buyer_spans = [[] if m["side"] else buyer_mentions(m["text"], enhanced and row.vertical == "Services")
                       for m in messages]
        if not any(buyer_spans):
            continue
        turns = [preprocess_turn(m["text"], m["side"]) for m in messages]
        seller, awaiting_number = "", False
        for i, message in enumerate(messages):
            text = message["text"]
            if message["side"]:
                if turns[i]:
                    seller, awaiting_number = text, True
                continue
            reply_expected = awaiting_number
            number_count = sum(t.kind == "number" for t in tokenize(text))
            if number_count:
                awaiting_number = False
            if not buyer_spans[i]:
                continue
            gold_spans = [(a, b) for a, b, *_ in buyer_spans[i] if text[a:b] == target]
            previous = seller if reply_expected else ""
            prev_price = has_cue(PRICE_QUESTION, seller) or ("сколько" in seller.casefold() and has_cue(("хот", "готов"), seller))
            prev_measure = has_cue(MEASURE_QUESTION, previous)
            seller_amounts = {amount(seller[a:b])[0] for a, b, hint in price_mentions(seller) if hint == "ordinary"}
            seller_anchor = max(seller_amounts, default=0) if not prev_measure and (prev_price or has_cue(CUES["offer_distance"], seller)) else 0
            short_measure = prev_measure and not prev_price and len(text.strip()) < 30 and number_count == 1
            for start, end, unit_hint, anchor, rule, weak_money in buyer_spans[i]:
                price = text[start:end]
                signals = candidate_signals(text, start, end, previous, reply_expected)
                hint = signals["context_hint"] if unit_hint == "ordinary" else unit_hint
                value, explicit, code = mention_amount(price, rule)
                # Ambiguous numbers can be scored, but never set the scale for other offers.
                nuisance = hint != "ordinary" or short_measure or nuisance_before(text[max(0, start - 45):start])
                if hint == "ordinary" and signals["past_mention"]:
                    hint = "past_price"
                # Only a different spelling of the same mention is an unambiguous negative.
                overlaps_target = any(start < b and end > a for a, b in gold_spans)
                label = np.nan
                if price == target:
                    label = 1
                elif target is not None and (target == "NONE" or overlaps_target):
                    label = 0
                context = build_context(messages, turns, i, start, end) + " " + signals["local_text"]
                rows.append({"chat_id": row.chat_id, "vertical": row.vertical, "price": price,
                             "amount": value, "raw_amount": value, "explicit": explicit, "label": label,
                             "message_id": i, "start": start, "end": end, "currency": code,
                             "anchor": anchor, "variant_rule": rule, "weak_money": weak_money,
                             "seller_anchor": seller_anchor, "nuisance": bool(nuisance),
                             "text": row.vertical.casefold() + " " + context, "context_hint": hint,
                             "log_amount": math.log1p(value), "has_unit": int(explicit),
                             "price_len": len(price), "position": i / max(1, len(messages) - 1),
                             "unit_form": " ".join(mask_numbers(price.casefold()).split()),
                             "ends_period": int(price.endswith(".")), "next_is_period": int(text[end:end + 1] == "."),
                             "prev_price_question": int(prev_price), "prev_measure_question": int(prev_measure),
                             "direct_offer": signals["direct_offer"], "measure_context": signals["measure_context"],
                             "same_as_seller": int(any(value in (x, x * 1000, x / 1000) for x in seller_amounts)),
                             **{name: cue_distance(pattern, text, start, end) for name, pattern in CUES.items()}})
    columns = ["chat_id", "price", "amount", "raw_amount", "explicit", "label", "message_id",
               "start", "end", "currency", "seller_anchor", "nuisance",
               "anchor", "variant_rule", "weak_money", *FEATURES]
    return comparison_features(pd.DataFrame(rows, columns=list(dict.fromkeys(columns))))

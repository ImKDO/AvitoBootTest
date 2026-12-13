"""Dialogue and boundary features for predicting the exact winning offer."""

import json
import math
from functools import lru_cache

import numpy as np
import pandas as pd

from .candidates import FEATURES, CAT_FEATURES
from .text import (CURRENCIES, SCALES, amount, near_words,
                                price_mentions, tokenize)

NEIGHBORS = ["left_word", "right_word"]
UNITS = SCALES.keys() | CURRENCIES.keys()
MONEY = ("цен", "стоимост", "сумм", "деньг", "деньж", "денег", "оплат", "заплат", "налич", "край")
BUDGET = ("бюдж", "макс", "потолок", "рассчит", "рассчёт", "расчит", "планир",
          "ориентир", "улож", "располаг", "лимит")
BARGAIN = ("забер", "забрат", "возьм", "взят", "купл", "купит", "отда", "выкуп",
           "прода", "предлаг", "предлож", "договор", "сойд", "устро", "соглас",
           "могу", "готов", "давай", "дам", "сделае", "заплач", "пойд")
DESIRE = ("хот", "хоч", "нужно", "думал", "надо", "надеял", "желал", "мог", "интерес")
QUOTE = ("верно", "правил", "актуаль", "получает", "выход", "итого", "вход", "указан",
         "написан", "объявлен", "стоит", "почем", "скольк")
REPORTED = ("покупал", "купил", "взял", "брали", "предлагали", "предложили",
            "нашел", "нашёл", "нашла", "заплатил", "продал", "обошл", "стоил")
MEASURE = ("пробег", "одометр", "размер", "длин", "ширин", "высот", "площад",
           "телефон", "комнат", "этаж", "час", "минут", "дней", "дня", "суток",
           "человек", "возраст", "метр", "куб", "квадрат", "мощност", "температур",
           "сантиметр", "экран", "памят", "секунд", "градус", "года", "месяц")
REACTION = ("мало", "дорог", "дешев", "неинтерес", "извин", "сожален", "меньш",
            "больш", "миним", "крайн", "смож", "реальн", "низк", "готов", "соглас",
            "предло", "подум", "устро", "дам", "возьм", "отда", "забер", "торг")


def has(words, prefixes):
    return int(any(word.startswith(prefixes) for word in words))


@lru_cache(maxsize=12000)
def speaker_turn(text):
    words = [t.text.casefold() for t in tokenize(text) if t.kind == "word"]
    # Compare numbers as written and in thousands, without using seller spans as answers.
    values = set()
    for a, b, hint in price_mentions(text):
        if hint == "ordinary":
            value = amount(text[a:b])[0]
            if value > 0:
                values.add(value)
    return words, values


def relative_price(value, others):
    """Signed distance to the closest seller amount, allowing shorthand like 25 vs 25000."""
    ratios = (math.log(value) - math.log(x) for x in others) if value > 0 else ()
    return min((r + k * math.log(1000) for r in ratios for k in (-1, 0, 1)),
               key=abs, default=10.)


def mention_features(row, text, previous, following):
    left, right = near_words(text, row.start, row.end)
    local = left[-5:] + right[:5]
    before, after = text[:row.start].rstrip(), text[row.end:].lstrip()
    tokens = tokenize(row.price)
    next_token = next(iter(tokenize(after)), None)
    prev_token = next(iter(reversed(tokenize(before))), None)
    digits = "".join(c for c in row.price if c.isdecimal())
    prev_words, prev_values = speaker_turn(previous)
    next_words, next_values = speaker_turn(following)
    prior = relative_price(row.raw_amount, prev_values)
    response = relative_price(row.raw_amount, next_values)
    return {
        "left_word": left[-1][:6] if left else "-",
        "right_word": right[0][:6] if right else "-",
        "left_length": len(before), "right_length": len(after),
        "question": int("?" in text), "followed_by_question": int(after.startswith("?")),
        "digits": len(digits), "trailing_zeros": len(digits) - len(digits.rstrip("0")),
        "multiple_of_five": int(row.raw_amount % 5 == 0),
        "raw_log": math.log1p(row.raw_amount),
        "year": int(1900 <= row.raw_amount <= 2035),
        "currency_mark": int(any(t.text.casefold() in CURRENCIES for t in tokens)),
        "missing_unit": int(bool(next_token and next_token.text.casefold() in UNITS)),
        "preceded_by_scale": int(bool(prev_token and prev_token.text.casefold() in SCALES)),
        "follows_number": int(bool(prev_token and prev_token.kind == "number")),
        "range_low": int(after.startswith(("-", "–", "—", "до "))),
        "range_high": int(before.endswith(("-", "–", "—", " до"))),
        "full_range": int(any(t.text in ("-", "–", "—", "до") for t in tokens)),
        "for_price": int(bool(left and left[-1] in ("за", "по"))),
        "cap": int(bool(left and left[-1] in ("до", "максимум", "больше", "более", "выше"))),
        "money": has(local, MONEY), "budget": has(local, BUDGET),
        "bargain": has(local, BARGAIN), "desire": has(local, DESIRE),
        "quote": has(local, QUOTE), "reported": has(local, REPORTED),
        "quantity": has(left[-2:] + right[:2], MEASURE),
        "seller_asks_money": has(prev_words, MONEY + BUDGET),
        "seller_asks_offer": has(prev_words, BARGAIN + DESIRE),
        "seller_asks_quantity": has(prev_words, MEASURE),
        "seller_previous_length": len(prev_words), "seller_following_length": len(next_words),
        "seller_counter": has(next_words, REACTION + BUDGET),
        "seller_yes": int("да" in next_words), "seller_no": int("нет" in next_words or "не" in next_words),
        "prior_ratio": prior, "response_ratio": response,
        "same_prior": int(abs(prior) < 1e-6), "same_response": int(abs(response) < 1e-6),
    }


def offer_inputs(frame, candidates, *, windows=None):
    """Build aligned feature rows without reading labels."""
    messages = {r.chat_id: json.loads(r.payload) for r in frame.itertuples()}
    extra = []
    for row in candidates.itertuples():
        chat = messages[row.chat_id]
        i = row.message_id
        text = chat[i]["text"]
        if chat[i]["side"] or text[row.start:row.end] != row.price:
            raise ValueError(f"Invalid buyer span in chat {row.chat_id}")
        previous = next((m["text"] for m in reversed(chat[:i]) if m["side"] and tokenize(m["text"])), "")
        following = next((m["text"] for m in chat[i + 1:] if m["side"] and tokenize(m["text"])), "")
        extra.append(mention_features(row, text, previous, following))
        if windows is not None:
            windows.append((previous[-180:], text[max(0, row.start - 128):row.start],
                            text[row.end:row.end + 128], following[:180]))
    result = candidates[[col for col in FEATURES if col != "text"]].copy()
    grouped = candidates.groupby("chat_id", sort=False)
    result["last_message_gap"] = grouped.message_id.transform("max") - candidates.message_id
    result["first_message_gap"] = candidates.message_id - grouped.message_id.transform("min")
    result["repeated"] = candidates.groupby(["chat_id", "price"], sort=False).price.transform("size")
    return pd.concat([result, pd.DataFrame(extra, index=candidates.index)], axis=1)


CATEGORIES = CAT_FEATURES + NEIGHBORS


def numeric_inputs(features):
    """Keep all structured numeric CatBoost inputs, compressing long-tailed counts."""
    numeric = features.drop(columns=CATEGORIES).copy()
    for col in numeric:
        if col.endswith(("_distance", "_length", "_gap", "_count")) or col in ("price_len", "repeated"):
            numeric[col] = np.log1p(numeric[col])
    return numeric


def likely_identifiers(candidates, features):
    """Unbroken 10+ digit codes need some evidence that money is being discussed."""
    plain = candidates.price.str.rstrip(".")
    money = (features.direct_offer.eq(1) | features.prev_price_question.eq(1)
             | features.missing_unit.eq(1) | features.seller_asks_money.eq(1)
             | features.offer_distance.lt(999) | features.budget_distance.lt(999))
    return plain.str.isdecimal() & plain.str.len().ge(10) & ~money

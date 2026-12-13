"""Services-specific variants, local hints and grouping. Never reads the target."""
from .text import CURRENCIES, SCALES, VALUES, amount, currency, price_mentions, tokenize


DATE_WORDS = set("января февраля марта апреля мая июня июля августа сентября октября ноября декабря".split())
QUANTITY = set(("метр метра метров м² м2 кв квадратов километров километра километр "
                "человек человека чел комнаты комнат комната штуки штук "
                "дня дней день недели недель неделя месяцев пассажира пассажиров "
                "слайда слайдов этаж этажа этажей").split())
RATES = {"человека", "час", "сутки", "ночь", "день", "месяц", "метр", "км", "м2", "м²",
         "штуку", "рейс", "заказ", "смену", "сеанс", "урок", "слайд", "точку"}



def extra_spans(text, original):
    """Propose additional exact surfaces only. No prices or scores are invented."""
    items = tokenize(text)
    extra = {}
    for i, first in enumerate(items[:-1]):
        nxt = items[i+1]
        gap = text[first.end:nxt.start]
        if gap.strip() or "\n" in gap:
            continue
        if first.text.casefold() in {"пару", "пара"}:
            if nxt.text.casefold() in {"т", "тыс", "тысяч", "тыщ", "тр", "к", "млн", "миллионов"}:
                extra[first.start, nxt.end] = "pair"
        if first.kind != "number" or (first.start, first.end) not in original:
            continue
        if nxt.text.casefold() in FOREIGN_CODES:
            extra[first.start, nxt.end] = "currency"
        if nxt.text.casefold() != "за":
            continue
        j = i + 2
        if j < len(items) and items[j].text == "1":
            j += 1
        if j == len(items):
            continue
        end = None
        if items[j].text.casefold() in RATES:
            end = items[j].end
        elif items[j].text.casefold() == "кв":
            j += 1
            if j < len(items) and items[j].text == ".":
                j += 1
            if j < len(items) and items[j].text.casefold() in {"м", "метр"}:
                end = items[j].end
        if end and all(not text[x.end:y.start].strip() and "\n" not in text[x.end:y.start]
                       for x, y in zip(items[i:j], items[i+1:j+1])):
            extra[first.start, end] = "rate"
    return {key: value for key, value in extra.items() if key not in original}


def nonmoney_hint(text, start):
    """Conservative local flag. Apply to variants starting at the same number."""
    items = tokenize(text[start:])
    if len(items) < 2 or items[0].kind != "number":
        return ""
    first, following = items[:2]
    if text[start + first.end:start + following.start].strip():
        return ""
    after = following.text.casefold()
    if after in QUANTITY:
        return "quantity"
    if (after == "м" and len(items) >= 3 and items[2].text in {"3", "³"}
            and items[2].start == following.end):
        return "volume"
    if after in DATE_WORDS and first.text.isdecimal() and 1 <= int(first.text) <= 31:
        return "date"
    if after == "мл":
        nearby = text[max(0, start - 60):start + 60].casefold()
        if any(s in nearby for s in ("губ", "объём", "объем", "флакон", "филлер", "шприц", "жидк")):
            return "volume"
    if after == "к" and len(items) >= 3 and items[2].text.casefold() in {"вечеру", "утру", "обеду"}:
        return "time"
    return ""



FOREIGN_CODES = {word: code for code, forms in [
    ("AED", "дирхам дирхама дирхамов aed"), ("KZT", "тенге kzt"), ("CNY", "юань юаня юаней cny")
] for word in forms.split()}


def mention_amount(price, rule):
    """The '1' in '1500 за 1 кв. м' is a quantity. Keep the entire surface."""
    parts = tokenize(price)
    if rule == "rate":
        return amount(parts[0].text)[0], True, "unknown"
    if rule == "pair":
        return 2 * SCALES[parts[-1].text.casefold()], True, "unknown"
    if rule == "currency":
        return amount(parts[0].text)[0], True, FOREIGN_CODES[parts[-1].text.casefold()]
    value, explicit = amount(price)
    return value, explicit, currency(price)


def _anchor(parts, rule):
    """Use a character coordinate, never a normalized monetary value."""
    if rule in ("rate", "pair"):
        return parts[0].start
    # Assign the full range to the right endpoint, preserving both endpoints.
    for i, t in enumerate(parts):
        if t.text.casefold() in {"-", "–", "—", "до"}:
            parts = parts[i + 1:]
            break
    return next((t.start for t in parts if t.kind == "number" or t.text.casefold() in VALUES),
                parts[0].start)


def buyer_mentions(text, enhanced=False):
    """Return original locations, model hints, mention keys, rule and weak money label."""
    spans = price_mentions(text)
    if not enhanced:
        return [(a, b, hint, -1, "", float("nan")) for a, b, hint in spans]
    extra = extra_spans(text, {(a, b) for a, b, _ in spans})
    spans = sorted(spans + [(a, b, "ordinary") for a, b in extra])
    tokens = tokenize(text)
    groups = {}
    for a, b, hint in spans:
        rule = extra.get((a, b), "")
        parts = [t for t in tokens if a <= t.start and t.end <= b]
        key = _anchor(parts, rule)
        groups.setdefault(key, []).append((a, b, hint, rule, parts))
    # A standalone suffix within a larger amount belongs to that same mention.
    for key in list(groups):
        rows = groups[key]
        if all(all(t.text.casefold() in SCALES or t.text == "." for t in parts)
               for _, _, _, _, parts in rows):
            owners = [k for k, alternatives in groups.items() if k < key and
                      any(a <= key < b for a, b, *_ in alternatives)]
            if owners:
                groups[max(owners)].extend(groups.pop(key))
    result = []
    for key, rows in groups.items():
        negative = nonmoney_hint(text, key)
        strong_unit = any(t.text.casefold() in CURRENCIES or t.text.casefold() in
                          {"тыс", "тысяч", "тысячи", "тысячу", "тысяча", "млн", "миллион"}
                          for *_, parts in rows for t in parts)
        positive = strong_unit or any(rule in {"rate", "currency"} for _, _, _, rule, _ in rows)
        # A foreign quote is money even if no buyer offer exists in this chat.
        weak = 0. if negative else 1. if positive else float("nan")
        for a, b, hint, rule, _ in rows:
            result.append((a, b, negative or hint, key, rule, weak))
    return sorted(result)

"""Tokenization, dictionary lemmatization and money spans. No regular expressions."""

from collections import namedtuple
from functools import lru_cache

Token = namedtuple("Token", "text start end kind")
VALUES = {
    "один": 1, "одну": 1, "два": 2, "две": 2, "три": 3, "четыре": 4,
    "пять": 5, "шесть": 6, "семь": 7, "восемь": 8, "девять": 9,
    "десять": 10, "одиннадцать": 11, "двенадцать": 12, "тринадцать": 13,
    "четырнадцать": 14, "пятнадцать": 15, "шестнадцать": 16, "семнадцать": 17,
    "восемнадцать": 18, "девятнадцать": 19, "двадцать": 20, "тридцать": 30,
    "сорок": 40, "пятьдесят": 50, "шестьдесят": 60, "семьдесят": 70,
    "восемьдесят": 80, "девяносто": 90, "сто": 100, "двести": 200,
    "триста": 300, "четыреста": 400, "пятьсот": 500, "шестьсот": 600,
    "семьсот": 700, "восемьсот": 800, "девятьсот": 900, "полтора": 1.5,
    "полторы": 1.5, "полмиллиона": 500000, "сотку": 100, "полтинник": 50,
    "десятку": 10, "трехсот": 300, "трёхсот": 300, "двестиписят": 250,
}
SCALES = dict.fromkeys("к k т тыс тысяч тысяча тысячи тысячу тыщ тыща тыщи тысч тр".split(), 1000)
SCALES.update(dict.fromkeys("м млн мл мил миллион миллиона миллионов мильон лям".split(), 1000000))
CURRENCIES = dict.fromkeys("р руб рубль рубля рублей рэ ₽ тр".split(), "RUB")
CURRENCIES.update(dict.fromkeys("$ usd доллар доллара долларов".split(), "USD"))
CURRENCIES.update(dict.fromkeys("€ евро eur".split(), "EUR"))
PHYSICAL = {"см", "мм", "км", "м2", "м²", "гб", "ггц", "мгц", "лс", "шт", "мин", "лет", "год", "года", "годов",
            "кг", "гр", "г", "л", "вт", "квт", "mah", "мач", "ml", "kg", "cm", "mm", "gb", "°", "%"}
PHYSICAL_STEMS = ("штук", "слайд", "карточ", "страниц", "минут", "час", "грамм", "килограмм", "литр", "градус", "вольт", "ватт", "тонн", "сантиметр", "миллиметр")
VOLUME_CUES = ("объем", "объём", "емкост", "ёмкост", "стакан", "бутыл", "флакон", "миллилитр", "жидк", "кружк", "шприц")
MEASURE_CUES = ("пробег", "одометр", "температур", "градус", "размер", "диаметр", "метраж", "площад", "мощност", "ёмкост", "емкост", "объём", "объем", "вес", "рост")
MODEL_CUES = ("артикул", "маркиров", "контроллер", "микросхем", "серийн", "модел")
MONEY_CUES = ("цен", "бюджет", "руб", "сумм", "стоим", "заплат", "предлаг", "предлож", "забер", "купл", "возьм", "налич", "расчет", "расчёт", "окончательн", "крайн")
OFFER_CUES = ("предлаг", "предлож", "забер", "купл", "возьм", "отдам", "отдад", "заплат")
# Keep negation, personal pronouns and price prepositions: they carry intent.
STOPWORDS = set("и в с а к для что как это вот там тут бы ли же то ну очень еще ещё спасибо пожалуйста здравствуйте привет добрый день вечер утро".split())
MONEY_PREFIXES = set("за до от по на максимум бюджет цена сумму сумма".split())
_morph = None


@lru_cache(maxsize=20000)
def tokenize(text):
    tokens, i = [], 0
    while i < len(text):
        c, start = text[i], i
        if c.isspace():
            i += 1
            continue
        if c == "<" and text.find(">", i) != -1:
            i = text.find(">", i) + 1
            continue
        if text[i:i + 2] == "\\u" and len(text[i + 2:i + 6]) == 4 and all(c in "0123456789abcdefABCDEF" for c in text[i + 2:i + 6]):
            i += 6
            continue
        if c.isdecimal():
            while i < len(text) and text[i].isdecimal():
                i += 1
            while i < len(text):
                separator, j = text[i], i + 1
                if separator not in " \xa0\u202f.,’':":
                    break
                while j < len(text) and text[j] in " \xa0\u202f":
                    j += 1
                end = j
                while end < len(text) and text[end].isdecimal():
                    end += 1
                if end == j or (separator in " \xa0\u202f:" and end - j != 3):
                    break
                i = end
            raw = text[start:i]
            parts = raw.split(".")
            is_date = len(parts) == 3 and all(p.isdecimal() for p in parts) and 1 <= int(parts[0]) <= 31 and 1 <= int(parts[1]) <= 12 and len(parts[2]) == 4
            if i + 2 < len(text) and text[i] == ":" and len(raw) <= 2 and int(raw) < 24:
                end = i + 1
                while end < len(text) and text[end].isdecimal():
                    end += 1
                if end - i == 3 and int(text[i + 1:end]) < 60:
                    i = end
                    tokens.append(Token(text[start:i], start, i, "time"))
                    continue
            tokens.append(Token(raw, start, i, "date" if is_date else "number"))
        elif c.isalpha():
            while i < len(text) and text[i].isalpha():
                i += 1
            if text[start:i].casefold() == "м" and text[i:i + 1] in ("2", "²") and not text[i + 1:i + 2].isdecimal():
                i += 1
            tokens.append(Token(text[start:i], start, i, "word"))
        else:
            i += 1
            tokens.append(Token(c, start, i, "currency" if c in "$€₽" else "punct"))
    return tuple(tokens)


@lru_cache(maxsize=100000)
def analyse_word(word):
    global _morph
    if not any("а" <= c <= "я" or c == "ё" for c in word):
        return word, None
    if _morph is None:
        import pymorphy3
        _morph = pymorphy3.MorphAnalyzer()
    parsed = _morph.parse(word)[0]
    return parsed.normal_form, parsed.tag.tense


def preprocess_text(text):
    result = []
    for token in tokenize(text):
        word = token.text.casefold()
        if token.kind in ("number", "date", "time"):
            result.append({"number": "число", "date": "дата", "time": "время"}[token.kind])
        elif token.kind == "word" and word not in STOPWORDS:
            lemma, tense = analyse_word(word)
            if lemma not in STOPWORDS:
                result.append(lemma)
                if tense:
                    result.append("глагол_" + tense)
        elif token.kind == "currency":
            result.append("валюта_" + CURRENCIES[word].lower())
    return " ".join(result)


def preprocess_turn(text, side):
    """Keep the speaker on every lemma; bound long turns by their start and end."""
    words = preprocess_text(text).split()
    if len(words) > 120:
        words = words[:80] + words[-40:]
    role = "продавец" if side else "покупатель"
    return role + " " + " ".join(role + "_" + word for word in words) if words else ""


def numeric_value(raw):
    clean = "".join(c for c in raw if not c.isspace())
    for separator in ",’':":
        clean = clean.replace(separator, ".")
    parts = clean.split(".")
    return float("".join(parts)) if len(parts) == 1 or all(len(p) == 3 for p in parts[1:]) else float("".join(parts[:-1]) + "." + parts[-1])


def _scalar(tokens):
    parts = [t for t in tokens if t.kind == "number" or t.text.casefold() in VALUES or t.text.casefold() in SCALES]
    explicit = any(t.text.casefold() in SCALES or t.text.casefold() in CURRENCIES for t in tokens)
    if len(parts) > 1 and parts[0].text.casefold() in SCALES and parts[1].kind == "number" and parts[0].text.casefold() not in ("миллион", "тысяча"):
        parts[0], parts[1] = parts[1], parts[0]
    total, current, last_scale = 0, 0, 1
    numbers = []
    for token in parts:
        word = token.text.casefold()
        if word in SCALES:
            last_scale = SCALES[word]
            total += (current or 1) * last_scale
            current = 0
        else:
            value = numeric_value(token.text) if token.kind == "number" else VALUES[word]
            numbers.append(value)
            current += value
            explicit |= word == "полмиллиона"
    if last_scale >= 1000000 and 0 < current < 1000:
        current *= 100000 if current < 10 and parts[-1].kind == "number" else 1000
    if not total and len(numbers) == 2 and numbers[0] < 10 and numbers[1] >= 100:
        current = numbers[0] * 1000 + numbers[1]
    return total + current, bool(explicit)


def amount(text):
    tokens = tokenize(text)
    for i, token in enumerate(tokens):
        if token.text.casefold() in ("-", "–", "—", "до") and any(t.kind == "number" for t in tokens[:i]) and any(t.kind == "number" for t in tokens[i + 1:]):
            left, left_explicit = _scalar(tokens[:i])
            right, right_explicit = _scalar(tokens[i + 1:])
            scale = max((SCALES.get(t.text.casefold(), 1) for t in tokens[i + 1:]), default=1)
            return max(left if left_explicit else left * scale, right), left_explicit or right_explicit
    return _scalar(tokens)


def _number(token):
    return token.kind == "number" or token.text.casefold() in VALUES or token.text.casefold() in SCALES


def _same_line(text, left, right):
    return all(c.isspace() and c not in "\r\n" for c in text[left.end:right.start])


def _physical(tokens, i, text):
    """Skip explicit units, dimensions and numbers inside identifiers."""
    if i + 1 < len(tokens) and _same_line(text, tokens[i], tokens[i + 1]):
        after = tokens[i + 1].text.casefold()
        if after in PHYSICAL or after.startswith(PHYSICAL_STEMS):
            return True
        if tokens[i + 1].kind == "word" and tokens[i].end == tokens[i + 1].start:
            identifier = any("a" <= c <= "z" for c in after) or tokens[i + 1].text.isupper()
            if identifier and after not in SCALES and after not in CURRENCIES and after not in MONEY_PREFIXES and not after.startswith(OFFER_CUES):
                return True
    if i and tokens[i - 1].kind == "word" and tokens[i - 1].end == tokens[i].start:
        before = tokens[i - 1].text.casefold()
        if before not in MONEY_PREFIXES and before not in SCALES:
            return True
    return (i > 0 and tokens[i - 1].text.casefold() in ("x", "х", "×")) or (i + 1 < len(tokens) and tokens[i + 1].text.casefold() in ("x", "х", "×"))


def _unit_hint(tokens, i, text):
    """Ambiguous units and model names are still possible prices."""
    after = tokens[i + 1].text.casefold() if i + 1 < len(tokens) else ""
    if after == "мл" and _same_line(text, tokens[i], tokens[i + 1]):
        if has_cue(VOLUME_CUES, text[max(0, tokens[i].start - 100):tokens[i + 1].end + 100]):
            return "volume_ml"
    if i and tokens[i - 1].kind == "word":
        before = tokens[i - 1].text.casefold()
        brand = before not in ("max", "usd", "eur") and any("a" <= c <= "z" for c in before)
        if brand and after not in SCALES and after not in CURRENCIES and not after.startswith(OFFER_CUES):
            return "identifier"
    return "ordinary"


def price_mentions(text):
    """Keep every plausible spelling, including variants with and without a unit."""
    tokens = tokenize(text)
    spans = []
    for i, first in enumerate(tokens):
        if not _number(first) or _physical(tokens, i, text):
            continue
        if first.text.casefold() in SCALES and len(first.text) <= 3 and first.text.casefold() != "лям":
            following = tokens[i + 1:i + 3]
            has_number = following and (following[0].kind == "number" or (len(following) == 2 and following[0].text == "." and following[1].kind == "number"))
            if len(first.text) == 1 or not has_number:
                continue
        starts = [first.start]
        if i and tokens[i - 1].kind == "currency" and _same_line(text, tokens[i - 1], first):
            starts.append(tokens[i - 1].start)
        ends = [first.end]
        j, can_number = i + 1, first.text.casefold() in SCALES
        while j < len(tokens):
            if not _same_line(text, tokens[j - 1], tokens[j]):
                break
            token, word = tokens[j], tokens[j].text.casefold()
            if word == ".":
                ends.append(token.end)
                if j + 1 == len(tokens) or (not can_number and tokens[j + 1].text.casefold() not in SCALES and tokens[j + 1].text.casefold() not in CURRENCIES):
                    break
            elif word in SCALES or word in CURRENCIES:
                can_number = word in SCALES
                ends.append(token.end)
            elif word in VALUES or (token.kind == "number" and can_number):
                can_number = False
                ends.append(token.end)
            elif word in ("-", "–", "—", "до") and j + 1 < len(tokens) and _number(tokens[j + 1]):
                can_number = True
            elif (word in ("/", "в", "+") and j + 1 < len(tokens) and _same_line(text, token, tokens[j + 1])
                  and tokens[j + 1].text.casefold() in ("мес", "месяц", "сутки", "час", "ку")):
                j += 1
                ends.append(tokens[j].end)
            else:
                break
            j += 1
        hint = _unit_hint(tokens, i, text)
        spans.extend((start, end, hint) for start in starts for end in ends)
    return sorted(spans)


def price_spans(text):
    return [(start, end) for start, end, _ in price_mentions(text)]


def find_occurrences(text, fragment):
    if not fragment:
        return []
    found, position = [], text.find(fragment)
    while position != -1:
        found.append((position, position + len(fragment)))
        position = text.find(fragment, position + 1)
    return found


def cue_spans(terms, text):
    found = []
    short = {"см", "мм", "км", "шт", "м²", "м2", "лс", "гб"}
    tokens = tokenize(text)
    for term in terms:
        if " " in term:
            words = term.split()
            for i in range(len(tokens) - len(words) + 1):
                chunk = tokens[i:i + len(words)]
                if all(t.kind == "word" and (t.text.casefold().startswith(w) if j == len(words) - 1 else t.text.casefold() == w)
                       for j, (t, w) in enumerate(zip(chunk, words))):
                    found.append((chunk[0].start, chunk[-1].end))
        else:
            found.extend((t.start, t.end) for t in tokens if t.kind == "word" and (t.text.casefold() == term if term in short else t.text.casefold().startswith(term)))
    return found


def has_cue(terms, text):
    return bool(cue_spans(terms, text))


def cue_distance(terms, text, start, end):
    return min((max(start - b, a - end, 0) for a, b in cue_spans(terms, text)), default=999)


def nuisance_before(text):
    words = [t.text.casefold() for t in tokenize(text) if t.kind == "word"]
    if not words:
        return False
    last = words[-2] if words[-1] in ("за", "на", "стоит", "будет") and len(words) > 1 else words[-1]
    return last.startswith(("покупал", "купил", "продан", "продал", "уехал", "скидк", "скин", "уступ", "доставк", "пересылк"))


def near_words(text, start, end):
    """Words attached to this amount, bounded by punctuation and other numbers."""
    tokens = tokenize(text)
    result = []
    for selected, backwards in (([t for t in tokens if t.end <= start][::-1], True),
                                ([t for t in tokens if t.start >= end], False)):
        words = []
        for token in selected:
            word = token.text.casefold()
            if not words and not backwards and (word in SCALES or word in CURRENCIES or word == "."):
                continue
            if token.kind in ("number", "date", "time") or word in VALUES or word in ",.;!?":
                break
            if token.kind == "word":
                words.append(word)
            if len(words) == 8:
                break
        result.append(list(reversed(words)) if backwards else words)
    return result


def candidate_signals(text, start, end, previous="", reply_expected=True):
    """Context clues for a single mention, independent of the dialogue target."""
    left, right = near_words(text, start, end)
    before, after = " ".join(left), " ".join(right)
    own_money = (bool(left and left[-1] in ("за", "по")) or has_cue(MONEY_CUES, before)
                 or has_cue((*OFFER_CUES, "на руки", "налич", "цен"), " ".join(right[:3])) or currency(text[start:end]) != "unknown")
    own_measure = has_cue(MEASURE_CUES, " ".join(left[-4:]))
    prev_measure = has_cue(MEASURE_CUES, previous) and not has_cue(MONEY_CUES, previous)
    bare_reply = sum(t.kind == "number" for t in tokenize(text)) == 1 and len(text) < 80
    explicit_money = has_cue(("тыс", "тысяч", "руб", "млн", "тр"), text[start:end])
    expected_measure = reply_expected and prev_measure and ("?" in previous or has_cue(("пробег", "одометр", "градус", "температур"), previous))
    measure = not own_money and (own_measure or (expected_measure and bare_reply and not explicit_money))
    hint = "measurement" if measure else "ordinary"
    suffix = [t.text.casefold() for t in tokenize(text[start:end])]
    following = next((t.text.casefold() for t in tokenize(text[end:]) if t.text != "."), "")
    model_reply = reply_expected and bare_reply and has_cue(MODEL_CUES, previous) and not has_cue(MONEY_CUES, previous)
    if not own_money and (has_cue(MODEL_CUES, " ".join(left[-2:])) or model_reply):
        hint = "identifier"
    if "мл" in suffix or following == "мл":
        surroundings = text[max(0, start - 100):end + 100]
        value = next((numeric_value(t.text) for t in tokenize(text[start:end]) if t.kind == "number"), 0)
        if has_cue(VOLUME_CUES, surroundings) or (value >= 100 and not (own_money or has_cue(MONEY_CUES, previous))):
            hint = "volume_ml"
    # A seller's refusal does not cancel a buyer's offer. Only this buyer mention is checked.
    rejected = has_cue(("дорого", "дороговато", "многовато", "не потяну", "не устраивает"), " ".join(right[:4]))
    personal = "мне" in right[:4] or "меня" in left[-3:] or "меня" in right[:4]
    bound = any(w in ("больше", "выше", "меньше", "ниже") for w in left[-3:])
    accepted = has_cue(("но беру", "но возьму", "но куплю", "но давай", "но согласен", "но готов", "все равно беру", "всё равно беру"), text[end:end + 100])
    next_word = next((t.text.casefold() for t in tokenize(text[end:]) if t.kind == "word" and t.text.casefold() not in SCALES and t.text.casefold() not in CURRENCIES), "")
    counteroffer = ((left == ["не"] or left[-2:] == ["не", "за"]) and "?" not in text
                    or bool(left and left[-1] == "не" and next_word == "а"))
    if (rejected and personal and not bound and not accepted) or counteroffer:
        hint = "buyer_rejected"
    if has_cue(("хотел", "просил"), before) and has_cue(("но могу отдать", "но отдам", "но продам", "но готов отдать"), after):
        hint = "past_price"
    local = " ".join("доцены_" + word for word in preprocess_text(before).split())
    local += " " + " ".join("послецены_" + word for word in preprocess_text(after).split())
    return {"context_hint": hint, "direct_offer": int(own_money),
            "measure_context": int(own_measure or prev_measure or hint == "volume_ml"),
            "past_mention": has_cue(("покупал", "купил", "продал", "стоил", "просил", "хотел"), before),
            "local_text": local.strip()}


def mask_numbers(text, marker="#"):
    parts, cursor = [], 0
    for token in tokenize(text):
        if token.kind == "number":
            parts.extend((text[cursor:token.start], marker))
            cursor = token.end
    return "".join(parts) + text[cursor:]


def currency(text):
    return next((CURRENCIES[t.text.casefold()] for t in tokenize(text) if t.text.casefold() in CURRENCIES), "unknown")

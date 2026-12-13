"""Fast-tokenizer normalization and variable context within the same BERT limit."""
from copy import deepcopy

from tokenizers import normalizers

from .text import STOPWORDS, tokenize


def ruble_tokenizer(base):
    """Expand ₽ only in the fast tokenizer; offsets still point into the original text."""
    result = deepcopy(base)
    backend = result.backend_tokenizer
    old = backend.normalizer
    rewrite = normalizers.Replace("₽", " руб ")
    backend.normalizer = normalizers.Sequence([rewrite, old]) if old else rewrite
    return result


def _opening(messages, index, lines):
    for message in messages[:index]:
        if message["side"]:
            continue
        text = message["text"]
        words = [t for t in tokenize(text) if t.kind == "word" and t.text.casefold() not in STOPWORDS]
        if len(words) >= 2:
            if "Предыдущий покупатель: " + text in lines:
                return None
            return "Начало диалога, покупатель: " + text
    return None


def pack_context(messages, index, lines, tokenizer, body_tokens, max_length=256, reserved=96):
    """Use space left by short buyer turns. Keep at least the old budget for neighbors."""
    capacity = max_length - 3 - body_tokens
    if capacity < reserved:
        raise ValueError("Pass the actual length of the selected buyer window")
    quota = (reserved - max(0, len(lines) - 1)) // max(1, len(lines))
    if quota < 3:
        raise ValueError("Too few tokens for neighbors")
    def encode(line):
        return tokenizer(line, add_special_tokens=False, verbose=False)["input_ids"]
    chunks = [encode(line) for line in lines]
    sizes = [min(len(chunk), quota) for chunk in chunks]
    old_cut = any(n < len(x) for n, x in zip(sizes, chunks))
    free = capacity - sum(sizes) - max(0, len(chunks) - 1)
    opening = _opening(messages, index, lines)
    added = bool(opening and free >= 20)
    if added:
        intro = encode(opening)
        cost = int(bool(chunks))
        n = min(len(intro), free - cost, 40)
        chunks.append(intro)
        sizes.append(n)
        free -= n + cost
    # Grow the shortest allocations first. An extra opener never displaces a neighbor.
    while free:
        available = [i for i in range(len(chunks)) if sizes[i] < len(chunks[i])]
        if not available:
            break
        i = min(available, key=sizes.__getitem__)
        sizes[i] += 1
        free -= 1
    ids = []
    for i, (n, chunk) in enumerate(zip(sizes, chunks)):
        if i:
            ids.append(tokenizer.sep_token_id)
        if n < len(chunk):
            tail = max(1, n // 3)
            chunk = chunk[:n-tail] + chunk[-tail:]
        ids.extend(chunk)
    if len(ids) > capacity:
        raise ValueError("Exceeded the context budget")
    return ids, dict(old_cut=old_cut, neighbor_cut=any(
        sizes[i] < len(chunks[i]) for i in range(len(lines))),
        opener_missing=bool(opening), opener_added=added,
        opener_complete=added and sizes[-1] == len(chunks[-1]))

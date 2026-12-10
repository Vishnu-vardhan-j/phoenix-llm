"""Lexical QA metrics. These are proxies, not clinical accuracy measures."""

from __future__ import annotations

import re
import unicodedata


def normalize(text: str) -> str:
    value = unicodedata.normalize("NFKC", text or "").casefold()
    value = re.sub(r"[^a-z0-9\s]", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def exact_match(prediction: str, gold: str) -> bool:
    return bool(normalize(gold)) and normalize(prediction) == normalize(gold)


def answer_contained(prediction: str, gold: str) -> bool:
    normalized_gold = normalize(gold)
    if not normalized_gold:
        return False
    return re.search(rf"(?<!\w){re.escape(normalized_gold)}(?!\w)", normalize(prediction)) is not None

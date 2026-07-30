from __future__ import annotations

import re


def summarize_article(text: str, max_sentences: int = 3, max_chars: int = 280) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return ""
    sentences = re.split(r"(?<=[.!?。！？])\s+", cleaned)
    summary = " ".join(sentences[:max_sentences]).strip()
    return summary[:max_chars].rstrip()

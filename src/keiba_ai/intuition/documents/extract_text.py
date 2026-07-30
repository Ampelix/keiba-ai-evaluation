from __future__ import annotations

import hashlib
import re
from datetime import UTC, datetime
from html import unescape
from html.parser import HTMLParser
from urllib.parse import urlparse

from keiba_ai.intuition.schemas import SourceDocument


class _HTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._chunks: list[str] = []
        self._title: str | None = None
        self._in_title = False

    @property
    def text(self) -> str:
        text = " ".join(chunk.strip() for chunk in self._chunks if chunk.strip())
        return re.sub(r"\s+", " ", unescape(text)).strip()

    @property
    def title(self) -> str | None:
        return self._title

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "title":
            self._in_title = True

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._title = (self._title or "") + data
        self._chunks.append(data)


def extract_text_from_html(html: str) -> tuple[str, str]:
    parser = _HTMLTextExtractor()
    parser.feed(html)
    title = (parser.title or "").strip()
    return title, parser.text


def content_hash_for_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_source_document(
    *,
    source_url: str,
    source_type: str,
    html_or_text: str,
    fetched_at: datetime | None = None,
    title: str | None = None,
    published_at: datetime | None = None,
    summary: str = "",
) -> SourceDocument:
    resolved_title = title or ""
    text = html_or_text
    if "<html" in html_or_text.lower() or "<body" in html_or_text.lower():
        parsed_title, parsed_text = extract_text_from_html(html_or_text)
        resolved_title = resolved_title or parsed_title
        text = parsed_text
    fetched = fetched_at or datetime.now(UTC)
    return SourceDocument(
        source_url=source_url,
        source_domain=urlparse(source_url).netloc,
        title=resolved_title or "untitled",
        published_at=published_at,
        fetched_at=fetched,
        source_type=source_type,
        content_hash=content_hash_for_text(text),
        summary=summary,
        raw_stored=False,
    )

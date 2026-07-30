from __future__ import annotations

from html.parser import HTMLParser
from urllib.parse import urlparse

from keiba_ai.intuition.documents.extract_text import content_hash_for_text, extract_text_from_html


class _LinkExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "a":
            return
        for key, value in attrs:
            if key.lower() == "href" and value:
                self.links.append(value)


def extract_document_payload(raw_text: str, source_url: str) -> dict[str, str | list[str]]:
    title = ""
    cleaned_text = raw_text
    discovered_links: list[str] = []
    if "<html" in raw_text.lower() or "<body" in raw_text.lower():
        title, cleaned_text = extract_text_from_html(raw_text)
        parser = _LinkExtractor()
        parser.feed(raw_text)
        discovered_links = parser.links
    return {
        "source_domain": urlparse(source_url).netloc or "manual",
        "title": title or "untitled",
        "cleaned_text": cleaned_text.strip(),
        "content_hash": content_hash_for_text(cleaned_text.strip()),
        "discovered_links": discovered_links,
    }

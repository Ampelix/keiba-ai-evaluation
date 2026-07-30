from __future__ import annotations

from urllib import robotparser
from urllib.parse import urljoin, urlparse


def is_fetch_allowed(url: str, *, user_agent: str) -> bool:
    parsed = urlparse(url)
    robots_url = urljoin(f"{parsed.scheme}://{parsed.netloc}", "/robots.txt")
    parser = robotparser.RobotFileParser()
    parser.set_url(robots_url)
    try:
        parser.read()
    except Exception:
        return False
    return bool(parser.can_fetch(user_agent, url))

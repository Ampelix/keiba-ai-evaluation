from __future__ import annotations

import random
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from keiba_ai.intuition.crawler.crawl_state import CrawlState
from keiba_ai.intuition.crawler.robots_checker import RobotsChecker
from keiba_ai.intuition.schemas import CrawlerPolicy, SourceDefinition


@dataclass
class FetchResult:
    url: str
    status_code: int
    content_type: str
    body: str
    fetched_at: datetime


class PoliteFetcher:
    def __init__(self, policy: CrawlerPolicy, robots_checker: RobotsChecker, state: CrawlState | None = None) -> None:
        self.policy = policy
        self.robots_checker = robots_checker
        self.state = state or CrawlState()

    def _sleep_if_needed(self, domain: str) -> None:
        domain_state = self.state.state_for(domain)
        if domain_state.is_disabled():
            raise RuntimeError(f"domain disabled: {domain}")
        if domain_state.last_request_at is None:
            return
        elapsed = (datetime.now(UTC) - domain_state.last_request_at).total_seconds()
        delay = self.policy.default_delay_seconds + random.uniform(0, self.policy.jitter_seconds)
        if elapsed < delay:
            time.sleep(delay - elapsed)

    def fetch_text(self, source: SourceDefinition, url: str) -> FetchResult:
        if not source.enabled:
            raise RuntimeError(f"source disabled: {source.name}")
        if not self.robots_checker.can_fetch(source, url):
            raise RuntimeError(f"robots disallow: {url}")
        domain = urlparse(url).netloc or source.domain
        self._sleep_if_needed(domain)
        headers = {"User-Agent": self.policy.user_agent}
        if self.policy.user_contact:
            headers["From"] = self.policy.user_contact
        request = Request(url, headers=headers)
        try:
            with urlopen(request, timeout=self.policy.timeout_seconds) as response:
                body = response.read().decode("utf-8", errors="ignore")
                content_type = response.headers.get_content_type()
                fetched_at = datetime.now(UTC)
                self.state.state_for(domain).mark_success(fetched_at)
                return FetchResult(
                    url=url,
                    status_code=int(getattr(response, "status", 200)),
                    content_type=content_type,
                    body=body,
                    fetched_at=fetched_at,
                )
        except HTTPError as exc:
            self._handle_http_error(domain, exc.code)
            raise
        except URLError:
            self.state.state_for(domain).mark_failure(self.policy.backoff.status_503_initial_minutes)
            raise

    def _handle_http_error(self, domain: str, status_code: int) -> None:
        domain_state = self.state.state_for(domain)
        if status_code == 429:
            domain_state.mark_failure(self.policy.backoff.status_429_minutes)
            return
        if status_code == 403 and self.policy.backoff.status_403_disable_domain:
            domain_state.mark_failure(24 * 60)
            return
        if status_code == 503:
            domain_state.mark_failure(self.policy.backoff.status_503_initial_minutes)
            return
        domain_state.mark_failure(self.policy.backoff.status_503_initial_minutes)

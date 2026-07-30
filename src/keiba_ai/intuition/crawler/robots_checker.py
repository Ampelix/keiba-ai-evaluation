from __future__ import annotations

from dataclasses import dataclass, field
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

from keiba_ai.intuition.schemas import CrawlerPolicy, SourceDefinition


@dataclass
class RobotsChecker:
    policy: CrawlerPolicy
    parsers: dict[str, RobotFileParser] = field(default_factory=dict)
    blocked_domains: set[str] = field(default_factory=set)

    def _parser_for(self, source: SourceDefinition) -> RobotFileParser:
        if source.domain not in self.parsers:
            parser = RobotFileParser()
            parser.set_url(urljoin(f"https://{source.domain}", "/robots.txt"))
            try:
                parser.read()
            except Exception:
                self.blocked_domains.add(source.domain)
            self.parsers[source.domain] = parser
        return self.parsers[source.domain]

    def can_fetch(self, source: SourceDefinition, url: str) -> bool:
        parsed = urlparse(url)
        if parsed.netloc and parsed.netloc != source.domain:
            return False
        if source.allowed_paths and not any(parsed.path.startswith(path) for path in source.allowed_paths):
            return False
        if not self.policy.respect_robots_txt:
            return True
        if source.domain in self.blocked_domains:
            return False
        parser = self._parser_for(source)
        return parser.can_fetch(self.policy.user_agent, url)

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta


@dataclass
class DomainState:
    last_request_at: datetime | None = None
    disabled_until: datetime | None = None
    consecutive_failures: int = 0

    def is_disabled(self, now: datetime | None = None) -> bool:
        current = now or datetime.now(UTC)
        return self.disabled_until is not None and self.disabled_until > current

    def mark_success(self, now: datetime | None = None) -> None:
        self.last_request_at = now or datetime.now(UTC)
        self.consecutive_failures = 0
        self.disabled_until = None

    def mark_failure(self, cooldown_minutes: int, now: datetime | None = None) -> None:
        current = now or datetime.now(UTC)
        self.last_request_at = current
        self.consecutive_failures += 1
        self.disabled_until = current + timedelta(minutes=cooldown_minutes)


@dataclass
class CrawlState:
    domains: dict[str, DomainState] = field(default_factory=dict)

    def state_for(self, domain: str) -> DomainState:
        if domain not in self.domains:
            self.domains[domain] = DomainState()
        return self.domains[domain]

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


@dataclass
class URLFrontier:
    pending: deque[str] = field(default_factory=deque)
    visited: set[str] = field(default_factory=set)

    def add(self, url: str) -> None:
        if url not in self.visited:
            self.pending.append(url)

    def pop(self) -> str | None:
        while self.pending:
            url = self.pending.popleft()
            if url in self.visited:
                continue
            self.visited.add(url)
            return url
        return None

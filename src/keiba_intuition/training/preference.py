from __future__ import annotations

from typing import Any

from keiba_intuition.db.repository import IntuitionRepository


def add_preference(intuition_repo: IntuitionRepository, payload: dict[str, Any]) -> str:
    return intuition_repo.add_preference_pair(payload)

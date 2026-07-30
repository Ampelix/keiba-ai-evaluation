from __future__ import annotations

import hashlib
import json
from datetime import date, datetime
from typing import Any


def _normalize(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _normalize(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        normalized = [_normalize(item) for item in value]
        try:
            return sorted(normalized, key=lambda item: json.dumps(item, sort_keys=True, ensure_ascii=True))
        except TypeError:
            return normalized
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return value


def stable_hash(payload: Any) -> str:
    blob = json.dumps(_normalize(payload), sort_keys=True, default=str, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


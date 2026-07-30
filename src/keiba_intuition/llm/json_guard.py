from __future__ import annotations

import json


def extract_json_text(text: str) -> str:
    stripped = text.strip()
    if not stripped:
        raise ValueError("empty response")
    if stripped[0] in "{[":
        return stripped
    start_positions = [pos for pos in [stripped.find("{"), stripped.find("[")] if pos >= 0]
    if not start_positions:
        raise ValueError("no json object found")
    start = min(start_positions)
    end_object = stripped.rfind("}")
    end_array = stripped.rfind("]")
    end = max(end_object, end_array)
    if end < start:
        raise ValueError("unterminated json payload")
    return stripped[start : end + 1]


def parse_json_response(text: str) -> dict[str, object] | list[object]:
    return json.loads(extract_json_text(text))

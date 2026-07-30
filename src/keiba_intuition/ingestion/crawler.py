from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib import request
from urllib.parse import urlparse

import yaml

from keiba_intuition.ingestion.extractor import extract_document_payload
from keiba_intuition.ingestion.robots import is_fetch_allowed


def source_allowed(source_url: str, source_config: dict[str, object]) -> tuple[bool, str]:
    parsed = urlparse(source_url)
    sources = source_config.get("sources", [])
    if not isinstance(sources, list):
        return False, "invalid source config"
    for item in sources:
        if not isinstance(item, dict):
            continue
        domain = str(item.get("domain", ""))
        enabled = bool(item.get("enabled", False))
        allowed_paths = item.get("allowed_paths", [])
        blocked_paths = item.get("blocked_paths", [])
        if not enabled or domain != parsed.netloc:
            continue
        if isinstance(blocked_paths, list) and any(parsed.path.startswith(str(path)) for path in blocked_paths):
            return False, "blocked_by_source_policy"
        if not allowed_paths:
            return True, str(item.get("source_type", "external_note"))
        if any(parsed.path.startswith(str(path)) for path in allowed_paths):
            return True, str(item.get("source_type", "external_note"))
    if (
        source_url.startswith("file://")
        or source_url.startswith("manual://")
        or source_url.startswith("social://")
    ):
        return True, "manual_note"
    return False, "blocked_by_source_policy"


def fetch_document(
    *,
    source_url: str,
    crawler_policy_path: str | Path,
    source_config_path: str | Path | None = None,
    inline_text: str | None = None,
) -> dict[str, Any]:
    policy = yaml.safe_load(Path(crawler_policy_path).read_text(encoding="utf-8")) or {}
    source_config = (
        yaml.safe_load(Path(source_config_path).read_text(encoding="utf-8")) or {}
        if source_config_path is not None
        else {}
    )
    user_agent = str(policy.get("user_agent", "KeibaIntuitionResearchBot/0.1"))
    allowed, policy_source_type = source_allowed(source_url, source_config)
    if not allowed:
        raise PermissionError(f"source policy blocked fetch: {source_url}")
    if inline_text is not None:
        raw_text = inline_text
    elif source_url.startswith("file://"):
        raw_text = Path(source_url[7:]).read_text(encoding="utf-8")
    else:
        respect_robots = bool(policy.get("respect_robots_txt", True))
        if respect_robots and not is_fetch_allowed(source_url, user_agent=user_agent):
            raise PermissionError(f"robots.txt blocked fetch: {source_url}")
        req = request.Request(source_url, headers={"User-Agent": user_agent}, method="GET")
        timeout_seconds = int(policy.get("timeout_seconds", 20))
        with request.urlopen(req, timeout=timeout_seconds) as response:
            raw_text = response.read().decode("utf-8", errors="replace")
    extracted = extract_document_payload(raw_text, source_url)
    extracted["fetched_at"] = datetime.now(UTC).isoformat()
    recrawl_hours = int(policy.get("recrawl_hours", 24))
    extracted["next_fetch_after"] = (datetime.now(UTC) + timedelta(hours=recrawl_hours)).isoformat()
    extracted["raw_text"] = raw_text
    extracted["source_type"] = policy_source_type
    return extracted

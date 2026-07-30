from __future__ import annotations

import argparse
import csv
import html
import json
import re
from pathlib import Path
from typing import Any
from urllib import request
from urllib.parse import urljoin, urlparse

import yaml

from keiba_intuition.ingestion.robots import is_fetch_allowed

_RSS_LINK_RE = re.compile(
    r"""<link[^>]+type=["']application/(?:rss|atom)\+xml["'][^>]+href=["']([^"']+)["']""",
    re.IGNORECASE,
)
_TITLE_RE = re.compile(r"<title>(.*?)</title>", re.IGNORECASE | re.DOTALL)

_DEFAULT_SEED_PATHS = [
    "/",
    "/rss",
    "/rss.xml",
    "/feed",
    "/feed.xml",
    "/news/",
    "/news/rss.xml",
    "/sitemap.xml",
]


def _load_candidates(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if isinstance(payload, dict):
            candidates = payload.get("candidates", [])
            if isinstance(candidates, list):
                return [item for item in candidates if isinstance(item, dict)]
        return []
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            return [item for item in payload if isinstance(item, dict)]
        if isinstance(payload, dict):
            candidates = payload.get("candidates", [])
            if isinstance(candidates, list):
                return [item for item in candidates if isinstance(item, dict)]
        return []
    delimiter = "\t" if suffix == ".tsv" else ","
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle, delimiter=delimiter)]


def _fetch_text(
    url: str,
    *,
    user_agent: str,
    timeout_seconds: int,
    respect_robots: bool,
) -> tuple[bool, str | None, str | None]:
    parsed = urlparse(url)
    if parsed.scheme == "file":
        try:
            return True, Path(parsed.path).read_text(encoding="utf-8"), None
        except OSError as exc:
            return False, None, str(exc)
    if respect_robots and not is_fetch_allowed(url, user_agent=user_agent):
        return False, None, "robots_blocked"
    req = request.Request(url, headers={"User-Agent": user_agent}, method="GET")
    try:
        with request.urlopen(req, timeout=timeout_seconds) as response:
            return True, response.read().decode("utf-8", errors="replace"), None
    except Exception as exc:
        return False, None, str(exc)


def _extract_feed_links(raw_text: str, base_url: str) -> list[str]:
    urls: list[str] = []
    for match in _RSS_LINK_RE.findall(raw_text):
        normalized = html.unescape(str(match)).strip()
        if not normalized:
            continue
        urls.append(urljoin(base_url, normalized))
    return _dedupe(urls)


def _extract_title(raw_text: str) -> str:
    match = _TITLE_RE.search(raw_text)
    if not match:
        return ""
    return html.unescape(match.group(1)).strip()


def _dedupe(values: list[str]) -> list[str]:
    unique: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        unique.append(value)
    return unique


def _candidate_seed_urls(candidate: dict[str, Any]) -> list[str]:
    explicit = candidate.get("seed_urls", [])
    urls: list[str] = []
    if isinstance(explicit, list):
        urls.extend(str(item).strip() for item in explicit if str(item).strip())
    base_url = str(candidate.get("base_url", "")).strip()
    if base_url:
        for path in _DEFAULT_SEED_PATHS:
            urls.append(urljoin(base_url, path))
    extra_paths = candidate.get("seed_paths", [])
    if base_url and isinstance(extra_paths, list):
        urls.extend(urljoin(base_url, str(path).strip()) for path in extra_paths if str(path).strip())
    return _dedupe(urls)


def _normalize_allowed_paths(candidate: dict[str, Any]) -> list[str]:
    allowed_paths = candidate.get("allowed_paths", [])
    if isinstance(allowed_paths, list):
        values = [str(item).strip() for item in allowed_paths if str(item).strip()]
        if values:
            return values
    return ["/"]


def _normalize_blocked_paths(candidate: dict[str, Any]) -> list[str]:
    blocked_paths = candidate.get("blocked_paths", [])
    if not isinstance(blocked_paths, list):
        return []
    return [str(item).strip() for item in blocked_paths if str(item).strip()]


def _matches_allowed_path(url: str, domain: str, allowed_paths: list[str]) -> bool:
    parsed = urlparse(url)
    if parsed.netloc != domain:
        return False
    if not allowed_paths:
        return True
    return any(parsed.path.startswith(path) for path in allowed_paths)


def _probe_candidate(
    candidate: dict[str, Any],
    *,
    user_agent: str,
    timeout_seconds: int,
    respect_robots: bool,
    max_working_seeds: int,
) -> dict[str, Any]:
    name = str(candidate.get("name", "")).strip() or str(candidate.get("domain", "candidate"))
    base_url = str(candidate.get("base_url", "")).strip()
    domain = str(candidate.get("domain", "")).strip()
    if not domain and base_url:
        domain = urlparse(base_url).netloc

    attempted: list[dict[str, str]] = []
    working_seed_urls: list[str] = []
    autodiscovered_feeds: list[str] = []
    home_title = ""
    home_fetch_ok = False
    home_robots_ok = False

    for seed_url in _candidate_seed_urls(candidate):
        parsed = urlparse(seed_url)
        if parsed.scheme in {"http", "https"}:
            home_robots_ok = home_robots_ok or is_fetch_allowed(seed_url, user_agent=user_agent)
        ok, raw_text, error = _fetch_text(
            seed_url,
            user_agent=user_agent,
            timeout_seconds=timeout_seconds,
            respect_robots=respect_robots,
        )
        attempted.append(
            {
                "url": seed_url,
                "status": "ok" if ok else "error",
                "error": error or "",
            }
        )
        if not ok or raw_text is None:
            continue
        if seed_url.rstrip("/").endswith(domain) or parsed.path in {"", "/"}:
            home_fetch_ok = True
            if not home_title:
                home_title = _extract_title(raw_text)
            autodiscovered_feeds.extend(_extract_feed_links(raw_text, seed_url))
        working_seed_urls.append(seed_url)
        if len(working_seed_urls) >= max_working_seeds:
            break

    allowed_paths = _normalize_allowed_paths(candidate)
    filtered_seed_urls = [
        url for url in _dedupe(working_seed_urls + autodiscovered_feeds) if _matches_allowed_path(url, domain, allowed_paths)
    ]
    recommended_source = {
        "name": name,
        "domain": domain,
        "allowed_paths": allowed_paths,
        "blocked_paths": _normalize_blocked_paths(candidate),
        "seed_urls": filtered_seed_urls[:max_working_seeds],
        "source_type": str(candidate.get("source_type", "news_or_review")),
        "enabled": bool(filtered_seed_urls),
        "priority_score": float(str(candidate.get("priority_score", 0.6))),
        "max_discovered_links": int(str(candidate.get("max_discovered_links", 50))),
    }
    if not recommended_source["blocked_paths"]:
        recommended_source.pop("blocked_paths")
    return {
        "name": name,
        "domain": domain,
        "base_url": base_url,
        "home_title": home_title,
        "home_robots_ok": home_robots_ok,
        "home_fetch_ok": home_fetch_ok,
        "attempted_seed_urls": attempted,
        "autodiscovered_feeds": _dedupe(autodiscovered_feeds),
        "working_seed_urls": filtered_seed_urls[:max_working_seeds],
        "recommended_source": recommended_source,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-path", default="configs/source_candidates.yaml")
    parser.add_argument("--output-yaml", default="artifacts/intuition/probed_sources.yaml")
    parser.add_argument("--output-json", default="artifacts/intuition/probed_sources_report.json")
    parser.add_argument("--user-agent", default="KeibaIntuitionResearchBot/0.1")
    parser.add_argument("--timeout-seconds", type=int, default=15)
    parser.add_argument("--max-working-seeds", type=int, default=8)
    parser.add_argument("--ignore-robots", action="store_true")
    args = parser.parse_args()

    candidates = _load_candidates(Path(args.input_path))
    results = [
        _probe_candidate(
            candidate,
            user_agent=args.user_agent,
            timeout_seconds=args.timeout_seconds,
            respect_robots=not args.ignore_robots,
            max_working_seeds=args.max_working_seeds,
        )
        for candidate in candidates
    ]

    yaml_payload = {
        "sources": [
            item["recommended_source"]
            for item in results
            if isinstance(item.get("recommended_source"), dict)
            and bool(item["recommended_source"].get("seed_urls"))
        ]
    }
    output_yaml = Path(args.output_yaml)
    output_yaml.parent.mkdir(parents=True, exist_ok=True)
    output_yaml.write_text(
        yaml.safe_dump(yaml_payload, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )

    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    successful = sum(1 for item in results if item["working_seed_urls"])
    print(f"candidates={len(results)}")
    print(f"successful={successful}")
    print(output_yaml)
    print(output_json)


if __name__ == "__main__":
    main()

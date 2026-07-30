from __future__ import annotations

import argparse
import csv
import html
import re
from pathlib import Path
from typing import Any
from urllib import request
from urllib.parse import urljoin, urlparse

import yaml

from keiba_intuition.db.repository import IntuitionRepository
from keiba_intuition.ingestion.crawler import source_allowed
from keiba_intuition.ingestion.extractor import extract_document_payload
from keiba_intuition.ingestion.robots import is_fetch_allowed

_XML_URL_RE = re.compile(r"<(?:loc|link)>(.*?)</(?:loc|link)>", re.IGNORECASE | re.DOTALL)


def _fetch_text(url: str, *, crawler_policy: dict[str, Any]) -> str:
    parsed = urlparse(url)
    if parsed.scheme == "file":
        return Path(parsed.path).read_text(encoding="utf-8")
    user_agent = str(crawler_policy.get("user_agent", "KeibaIntuitionResearchBot/0.1"))
    respect_robots = bool(crawler_policy.get("respect_robots_txt", True))
    if respect_robots and not is_fetch_allowed(url, user_agent=user_agent):
        raise PermissionError(f"robots.txt blocked fetch: {url}")
    req = request.Request(url, headers={"User-Agent": user_agent}, method="GET")
    timeout_seconds = int(crawler_policy.get("timeout_seconds", 20))
    with request.urlopen(req, timeout=timeout_seconds) as response:
        return response.read().decode("utf-8", errors="replace")


def _extract_candidate_urls(raw_text: str, source_url: str) -> list[str]:
    candidates: list[str] = []
    payload = extract_document_payload(raw_text, source_url)
    discovered_links = payload.get("discovered_links", [])
    if isinstance(discovered_links, list):
        candidates.extend(str(item) for item in discovered_links if str(item).strip())
    for match in _XML_URL_RE.findall(raw_text):
        stripped = str(match).strip()
        if stripped:
            candidates.append(stripped)
    unique: list[str] = []
    seen: set[str] = set()
    for item in candidates:
        normalized_item = html.unescape(item).strip()
        if not normalized_item or normalized_item in {"#", "javascript:void(0);", "javascript:void(0)"}:
            continue
        absolute = urljoin(source_url, normalized_item)
        parsed = urlparse(absolute)
        if parsed.fragment:
            absolute = absolute.split("#", 1)[0]
        if absolute in seen:
            continue
        seen.add(absolute)
        unique.append(absolute)
    return unique


def _write_csv(rows: list[dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["source_url", "source_type", "priority_score", "title", "published_at"],
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-config", default="configs/intuition_sources.yaml")
    parser.add_argument("--crawler-policy", default="configs/crawler_policy.yaml")
    parser.add_argument("--output-path", default="artifacts/intuition/discovered_seed_urls.csv")
    parser.add_argument("--db-path", default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--limit-per-source", type=int, default=100)
    parser.add_argument("--enqueue", action="store_true")
    args = parser.parse_args()

    source_config = yaml.safe_load(Path(args.source_config).read_text(encoding="utf-8")) or {}
    crawler_policy = yaml.safe_load(Path(args.crawler_policy).read_text(encoding="utf-8")) or {}
    sources = source_config.get("sources", [])

    rows: list[dict[str, object]] = []
    repo = IntuitionRepository(args.db_path) if args.enqueue and args.db_path else None
    try:
        for item in sources:
            if not isinstance(item, dict) or not bool(item.get("enabled", False)):
                continue
            seed_urls = item.get("seed_urls", [])
            if not isinstance(seed_urls, list):
                continue
            discovered_for_source = 0
            for seed_url in seed_urls:
                if not isinstance(seed_url, str) or not seed_url.strip():
                    continue
                raw_priority_score = item.get("priority_score", 0.5)
                try:
                    priority_score = float(raw_priority_score)
                except (TypeError, ValueError):
                    priority_score = 0.5
                try:
                    raw_text = _fetch_text(seed_url, crawler_policy=crawler_policy)
                except Exception:
                    continue
                for candidate in _extract_candidate_urls(raw_text, seed_url):
                    absolute_candidate = urljoin(seed_url, candidate)
                    allowed, discovered_source_type = source_allowed(absolute_candidate, source_config)
                    if not allowed:
                        continue
                    parsed = urlparse(absolute_candidate)
                    if parsed.scheme not in {"http", "https"}:
                        continue
                    row = {
                        "source_url": absolute_candidate,
                        "source_type": str(discovered_source_type or item.get("source_type", "external_note")),
                        "priority_score": priority_score,
                        "title": None,
                        "published_at": None,
                    }
                    rows.append(row)
                    discovered_for_source += 1
                    if repo is not None:
                        repo.upsert_frontier_url(
                            source_url=str(row["source_url"]),
                            source_domain=parsed.netloc,
                            source_type=str(row["source_type"]),
                            priority_score=priority_score,
                            allowed=True,
                        )
                        repo.enqueue_job(
                            job_type="fetch_document",
                            target_type="document",
                            target_id=str(row["source_url"]),
                            payload={
                                "source_url": row["source_url"],
                                "source_type": row["source_type"],
                                "title": row["title"],
                                "published_at": row["published_at"],
                                "text": None,
                                "race_id": None,
                                "horse_id": None,
                                "data_dir": args.data_dir,
                                "top_k": args.top_k,
                                "priority_score": row["priority_score"],
                                "max_discovered_links": int(item.get("max_discovered_links", 10)),
                            },
                        )
                    if discovered_for_source >= args.limit_per_source:
                        break
                if discovered_for_source >= args.limit_per_source:
                    break
        deduped: list[dict[str, object]] = []
        seen_urls: set[str] = set()
        for row in rows:
            source_url = str(row["source_url"])
            if source_url in seen_urls:
                continue
            seen_urls.add(source_url)
            deduped.append(row)
        _write_csv(deduped, Path(args.output_path))
        print(f"discovered_urls={len(deduped)}")
        print(args.output_path)
    finally:
        if repo is not None:
            repo.close()


if __name__ == "__main__":
    main()

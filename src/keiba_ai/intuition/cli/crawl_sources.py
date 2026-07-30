from __future__ import annotations

import csv
from pathlib import Path

from keiba_ai.intuition.crawler.crawl_state import CrawlState
from keiba_ai.intuition.crawler.polite_fetcher import PoliteFetcher
from keiba_ai.intuition.crawler.robots_checker import RobotsChecker
from keiba_ai.intuition.crawler.source_config import load_crawler_policy, load_source_config


def run_crawl_sources(
    *,
    source_config_path: str,
    crawler_policy_path: str,
    url_list_path: str,
    output_csv: str,
) -> int:
    sources = load_source_config(source_config_path)
    policy = load_crawler_policy(crawler_policy_path)
    fetcher = PoliteFetcher(policy, RobotsChecker(policy), CrawlState())
    urls = [line.strip() for line in Path(url_list_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    rows: list[dict[str, object]] = []
    for url in urls:
        source = next((item for item in sources.sources if item.enabled and item.domain in url), None)
        if source is None:
            rows.append({"url": url, "status": "skipped_unknown_source"})
            continue
        try:
            result = fetcher.fetch_text(source, url)
            rows.append({"url": url, "status": result.status_code, "content_type": result.content_type, "fetched_at": result.fetched_at.isoformat()})
        except Exception as exc:
            rows.append({"url": url, "status": "error", "error": str(exc)})
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    with Path(output_csv).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted({key for row in rows for key in row.keys()}))
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)

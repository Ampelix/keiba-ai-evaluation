from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml

from keiba_intuition.cli.discover_seed_urls import _extract_candidate_urls, _fetch_text
from keiba_intuition.cli.probe_sources import _probe_candidate

_BLOCKED_DOMAIN_PATTERNS = (
    "google.",
    "gstatic.com",
    "doubleclick.net",
    "facebook.com",
    "twitter.com",
    "x.com",
    "instagram.com",
    "youtube.com",
    "line.me",
    "tiktok.com",
    "cdn.",
)


def _slugify_domain(domain: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", domain.lower()).strip("_") or "candidate"


def _guess_allowed_path(sample_urls: list[str]) -> list[str]:
    prefixes: list[str] = []
    for url in sample_urls:
        path = urlparse(url).path.strip()
        if not path or path == "/":
            prefixes.append("/")
            continue
        parts = [part for part in path.split("/") if part]
        if not parts:
            prefixes.append("/")
            continue
        prefixes.append(f"/{parts[0]}/")
    unique: list[str] = []
    seen: set[str] = set()
    for prefix in prefixes:
        if prefix in seen:
            continue
        seen.add(prefix)
        unique.append(prefix)
    return unique[:3] or ["/"]


def _is_candidate_domain(domain: str, existing_domains: set[str]) -> bool:
    normalized = domain.lower().strip()
    if not normalized or normalized in existing_domains:
        return False
    return not any(pattern in normalized for pattern in _BLOCKED_DOMAIN_PATTERNS)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-config", default="configs/intuition_sources.yaml")
    parser.add_argument("--crawler-policy", default="configs/crawler_policy.yaml")
    parser.add_argument("--output-candidates", default="artifacts/intuition/source_candidates_auto.yaml")
    parser.add_argument("--output-report", default="artifacts/intuition/source_candidates_auto_report.json")
    parser.add_argument("--output-probed-yaml", default="artifacts/intuition/source_candidates_auto_probed.yaml")
    parser.add_argument("--output-probed-report", default="artifacts/intuition/source_candidates_auto_probed.json")
    parser.add_argument("--limit-per-source", type=int, default=200)
    parser.add_argument("--limit-domains", type=int, default=20)
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()

    source_config = yaml.safe_load(Path(args.source_config).read_text(encoding="utf-8")) or {}
    crawler_policy = yaml.safe_load(Path(args.crawler_policy).read_text(encoding="utf-8")) or {}
    sources = source_config.get("sources", [])
    existing_domains = {
        str(item.get("domain", "")).strip().lower()
        for item in sources
        if isinstance(item, dict) and str(item.get("domain", "")).strip()
    }

    discovered_by_domain: dict[str, list[dict[str, str]]] = defaultdict(list)
    for item in sources:
        if not isinstance(item, dict) or not bool(item.get("enabled", False)):
            continue
        source_name = str(item.get("name", "unknown"))
        seed_urls = item.get("seed_urls", [])
        if not isinstance(seed_urls, list):
            continue
        remaining = args.limit_per_source
        for seed_url in seed_urls:
            if remaining <= 0:
                break
            if not isinstance(seed_url, str) or not seed_url.strip():
                continue
            try:
                raw_text = _fetch_text(seed_url, crawler_policy=crawler_policy)
            except Exception:
                continue
            for candidate_url in _extract_candidate_urls(raw_text, seed_url):
                parsed = urlparse(candidate_url)
                if parsed.scheme not in {"http", "https"}:
                    continue
                domain = parsed.netloc.lower().strip()
                if not _is_candidate_domain(domain, existing_domains):
                    continue
                discovered_by_domain[domain].append({"url": candidate_url, "source_name": source_name})
                remaining -= 1
                if remaining <= 0:
                    break

    ranked_domains = sorted(
        discovered_by_domain.items(),
        key=lambda item: (-len(item[1]), item[0]),
    )[: args.limit_domains]
    candidates: list[dict[str, Any]] = []
    report_rows: list[dict[str, Any]] = []
    for domain, rows in ranked_domains:
        sample_urls = [row["url"] for row in rows[:5]]
        allowed_paths = _guess_allowed_path(sample_urls)
        base_url = f"https://{domain}/"
        candidate = {
            "name": _slugify_domain(domain),
            "domain": domain,
            "base_url": base_url,
            "allowed_paths": allowed_paths,
            "seed_urls": [base_url, *sample_urls[:2]],
            "source_type": "news_or_review",
            "priority_score": 0.55,
            "max_discovered_links": 30,
        }
        candidates.append(candidate)
        report_rows.append(
            {
                "domain": domain,
                "sample_urls": sample_urls,
                "referring_sources": sorted({row["source_name"] for row in rows}),
                "discovered_count": len(rows),
                "candidate": candidate,
            }
        )

    output_candidates = Path(args.output_candidates)
    output_candidates.parent.mkdir(parents=True, exist_ok=True)
    output_candidates.write_text(
        yaml.safe_dump({"candidates": candidates}, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )

    output_report = Path(args.output_report)
    output_report.parent.mkdir(parents=True, exist_ok=True)
    output_report.write_text(json.dumps(report_rows, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"candidate_domains={len(candidates)}")
    print(output_candidates)
    print(output_report)

    if args.probe:
        probed_results = [
            _probe_candidate(
                candidate,
                user_agent=str(crawler_policy.get("user_agent", "KeibaIntuitionResearchBot/0.1")),
                timeout_seconds=int(crawler_policy.get("timeout_seconds", 20)),
                respect_robots=bool(crawler_policy.get("respect_robots_txt", True)),
                max_working_seeds=8,
            )
            for candidate in candidates
        ]
        probed_yaml = {
            "sources": [
                item["recommended_source"]
                for item in probed_results
                if isinstance(item.get("recommended_source"), dict)
                and bool(item["recommended_source"].get("seed_urls"))
            ]
        }
        output_probed_yaml = Path(args.output_probed_yaml)
        output_probed_yaml.parent.mkdir(parents=True, exist_ok=True)
        output_probed_yaml.write_text(
            yaml.safe_dump(probed_yaml, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        output_probed_report = Path(args.output_probed_report)
        output_probed_report.parent.mkdir(parents=True, exist_ok=True)
        output_probed_report.write_text(
            json.dumps(probed_results, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(output_probed_yaml)
        print(output_probed_report)


if __name__ == "__main__":
    main()

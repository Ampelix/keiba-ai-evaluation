from __future__ import annotations

from pathlib import Path

import yaml

from keiba_ai.intuition.schemas import CrawlerPolicy, SourceConfig


def load_source_config(path: str | Path) -> SourceConfig:
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return SourceConfig.model_validate(payload)


def load_crawler_policy(path: str | Path) -> CrawlerPolicy:
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return CrawlerPolicy.model_validate(payload)

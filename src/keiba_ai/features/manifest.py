from __future__ import annotations

from keiba_ai.schemas.feature import FeatureDomain, FeatureManifestEntry


def manifest_entry(
    feature_name: str,
    domain: FeatureDomain,
    source_table: str,
    source_columns: list[str],
    description: str,
    available_at_rule: str = "available_at <= as_of",
) -> FeatureManifestEntry:
    return FeatureManifestEntry(
        feature_name=feature_name,
        domain=domain,
        source_table=source_table,
        source_columns=source_columns,
        available_at_rule=available_at_rule,
        description=description,
    )


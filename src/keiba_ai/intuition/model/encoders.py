from __future__ import annotations

from collections.abc import Mapping


def build_horse_context_text(row: Mapping[str, object]) -> str:
    parts = [
        f"horse_id={row.get('horse_id', '')}",
        f"race_id={row.get('race_id', '')}",
        f"popularity={row.get('popularity', '')}",
        f"odds={row.get('odds', '')}",
        f"distance={row.get('distance', '')}",
        f"course={row.get('course', '')}",
        f"field_size={row.get('field_size', '')}",
        f"public_rank={row.get('public_rank', '')}",
        f"no_market_rank={row.get('no_market_rank', '')}",
        f"market_rank={row.get('market_rank', '')}",
        f"condition_change={row.get('condition_change', '')}",
        f"recent_note={row.get('recent_note', '')}",
    ]
    return " ".join(str(part) for part in parts if part)


def build_race_context_text(row: Mapping[str, object]) -> str:
    parts = [
        f"race_id={row.get('race_id', '')}",
        f"field_size={row.get('field_size', '')}",
        f"distance={row.get('distance', '')}",
        f"course={row.get('course', '')}",
        f"surface={row.get('surface', '')}",
        f"public_confidence={row.get('public_confidence_score', '')}",
        f"public_broken={row.get('public_broken_prob', '')}",
        f"chaos={row.get('chaos_prob', '')}",
        f"upset7={row.get('upset_7plus_prob', '')}",
    ]
    return " ".join(str(part) for part in parts if part)


def build_interaction_text(race_row: Mapping[str, object], horse_row: Mapping[str, object]) -> str:
    return " ".join(
        [
            build_race_context_text(race_row),
            build_horse_context_text(horse_row),
            f"public_gap={horse_row.get('public_vs_no_market_gap', '')}",
            f"market_gap={horse_row.get('public_vs_market_gap', '')}",
        ]
    ).strip()

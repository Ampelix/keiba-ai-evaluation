from __future__ import annotations

from keiba_ai.experts import (
    AbilityExpert,
    DataAuditExpert,
    FormExpert,
    HistoricalTrendExpert,
    MarketExpert,
    PaceExpert,
    RaceArchetypeExpert,
    SuitabilityExpert,
    TrackBiasExpert,
    UncertaintyExpert,
)


def build_experts() -> list:
    return [
        DataAuditExpert(),
        AbilityExpert(),
        FormExpert(),
        SuitabilityExpert(),
        PaceExpert(),
        RaceArchetypeExpert(),
        HistoricalTrendExpert(),
        TrackBiasExpert(),
        MarketExpert(),
        UncertaintyExpert(),
    ]

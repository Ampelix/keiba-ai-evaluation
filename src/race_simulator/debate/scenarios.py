from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    probability: float
    description: str
    score_adjustments: dict[str, float] = field(default_factory=dict)
    feasibility_relaxation: float = 0.0
    strictness: float = 0.0


def default_scenarios() -> list[Scenario]:
    return [
        Scenario(
            "normal",
            0.43,
            "平常運行の想定",
            {"win_candidate": 0.0, "top3_candidate": 0.0, "top5_candidate": 0.0, "top10_candidate": 0.0},
        ),
        Scenario(
            "slow_front_survival",
            0.13,
            "スローで先行有利",
            {"win_candidate": 0.22, "top3_candidate": 0.24, "top5_candidate": 0.15},
            feasibility_relaxation=0.08,
        ),
        Scenario(
            "high_pace_front_collapse",
            0.13,
            "ハイペースで前崩れ",
            {"win_candidate": -0.18, "top3_candidate": -0.16, "top5_candidate": -0.08},
            strictness=0.10,
        ),
        Scenario(
            "inside_bias",
            0.10,
            "内有利",
            {"win_candidate": 0.08, "top3_candidate": 0.10, "top5_candidate": 0.06},
        ),
        Scenario(
            "outside_bias",
            0.08,
            "外差し有利",
            {"win_candidate": 0.05, "top3_candidate": 0.08, "top5_candidate": 0.06},
        ),
        Scenario(
            "turbulence",
            0.08,
            "展開が荒れる",
            {"win_candidate": -0.05, "top3_candidate": -0.04, "top5_candidate": -0.03, "underpriced_longshot": 0.10},
            strictness=0.08,
        ),
        Scenario(
            "accident",
            0.03,
            "不利や事故の想定",
            {"win_candidate": -0.10, "top3_candidate": -0.10, "top5_candidate": -0.06, "data_insufficient": 0.12},
            strictness=0.15,
        ),
        Scenario(
            "unknown_due_to_missing_data",
            0.02,
            "データ不足で判断不能",
            {"data_insufficient": 0.30, "race_should_skip": 0.25},
            strictness=0.25,
        ),
    ]


from __future__ import annotations

import numpy as np
import pandas as pd


def first_pass_label(df: pd.DataFrame) -> pd.Series:
    return pd.Series(
        np.select(
            [
                (df["pure_rank_in_race"].le(2)) & (df["risk_score"].lt(0.34)),
                (df["pure_rank_in_race"].le(5)) & (df["risk_score"].lt(0.55)),
                (df["market_gap_score"].ge(0.55)) & (df["pure_rank_in_race"].le(7)),
                (df["pure_rank_in_race"].le(4)) & (df["risk_score"].ge(0.55)),
                (df["market_adjusted_rank_in_race"].gt(np.maximum(8, df["field_size"] * 0.65))),
            ],
            [
                "first_pass_axis_observation",
                "first_pass_partner_observation",
                "first_pass_market_gap_observation",
                "first_pass_high_index_risk",
                "first_pass_cut_leaning",
            ],
            default="first_pass_neutral",
        ),
        index=df.index,
    )


def legacy_hint(label: pd.Series) -> pd.Series:
    mapping = {
        "first_pass_axis_observation": "legacy_axis_candidate",
        "first_pass_partner_observation": "legacy_partner_candidate",
        "first_pass_market_gap_observation": "legacy_overlooked_candidate",
        "first_pass_high_index_risk": "legacy_high_index_risky",
        "first_pass_cut_leaning": "legacy_cut_leaning",
        "first_pass_neutral": "legacy_neutral",
    }
    return label.map(mapping).fillna("legacy_neutral")

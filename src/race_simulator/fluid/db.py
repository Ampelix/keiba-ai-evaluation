from __future__ import annotations

import pandas as pd
from sqlalchemy import Engine, text


def load_race_frame(engine: Engine, race_id: str) -> pd.DataFrame:
    sql = text(
        """
        select
            c.target_race_id as race_id,
            c.horse_id,
            c.horse_name,
            c.frame_no,
            c.horse_no,
            c.odds,
            c.popularity,
            c.actual_finish_position,
            c.past_race_count,
            c.past_time_race_count,
            c.strength_deviation,
            c.race_absolute_time_field_deviation,
            c.recent_field_adjusted_score,
            c.avg_past_field_level_score,
            c.avg_past_top5_level_score,
            c.avg_gap_to_winner_sec,
            c.combined_score,
            c.general_rank_in_race,
            c.time_field_rank_in_race,
            c.combined_rank_in_race,
            pf.horse_style_type,
            pf.front_runner_rate,
            pf.deep_closer_rate,
            pf.high_pace_top3_rate,
            pf.slow_pace_top3_rate,
            pf.front_bias_top3_rate,
            pf.closer_bias_top3_rate,
            pf.best_last_3f,
            pf.has_high_pace_stamina_fit,
            pf.has_slow_pace_sprint_fit
        from v_target_horse_combined_strength c
        left join v_analysis_horse_pace_style_pre_result pf
          on pf.target_race_id = c.target_race_id
         and pf.horse_id = c.horse_id
        where c.target_race_id = :race_id
        order by nullif(c.horse_no, '')::integer nulls last, c.horse_id
        """
    )
    return pd.read_sql(sql, engine, params={"race_id": str(race_id)})

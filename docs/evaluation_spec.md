# WIN5 Common Evaluation Spec

## Purpose

All WIN5 policies and models must be evaluated through the same evaluator. A model only returns selected horses; the evaluator joins winners, payouts, and optional metadata such as `horse_power_rank`.

This prevents policy-specific ROI logic and keeps payout/result columns out of model-side feature generation.

## Required Inputs

`selections`

- `day_id` or `date` or `race_date`
- `race_id`
- either `horse_id` as one selected horse per row, or `selected_horses` as a delimited list per race
- optional: `policy`, `expert`, `scenario`, `candidate_source`, `perturbation_id`

`winners`

- `race_id`
- `winner_horse_id`, or `horse_id` with `is_winner`
- optional date column

`payouts`

- day/date column
- `win5_payout`, `win5_payout_yen`, or `payout_yen`

`horse_metadata`

- optional but required for horse-power dominance metrics
- `race_id`
- `horse_id`
- `horse_power_rank`

## Evaluation Rules

- One WIN5 point costs `100` yen by default.
- Day points are the product of selected horse counts across the day's races.
- A day is a hit only when all five race winners are included.
- Payout is used only inside the evaluator.
- If `budget_yen` is set and a day's cost exceeds it, that day is marked `over_budget=True` and `purchased=False`; cost and payout are both zero for that day.
- ROI is `total_payout / total_cost`. Profit is `total_payout - total_cost`.

## Day Output

`outputs/evaluation_sample.csv` uses the common day-level schema:

- `policy`
- `day_id`
- `date`
- `year`
- `race_ids`
- `selected_horses_by_race`
- `n_races`
- `points`
- `cost`
- `over_budget`
- `purchased`
- `hit`
- `win5_payout`
- `payout`
- `profit`
- `roi`

## Overall Metrics

- `n_days`
- `hit_days`
- `hit_rate`
- `total_points`
- `avg_points`
- `total_cost`
- `total_payout`
- `profit`
- `ROI`

## Yearly Metrics

- `year`
- `hit_days`
- `avg_points`
- `total_cost`
- `total_payout`
- `profit`
- `ROI`

## Robust Metrics

- `worst_year_profit`
- `worst_year_ROI`
- `max_drawdown`
- `ROI_excluding_largest_payout_1`
- `ROI_excluding_largest_payout_2`
- `ROI_excluding_largest_payout_3`
- `ROI_with_payout_cap_500k`
- `ROI_with_payout_cap_1M`
- `ROI_with_payout_cap_2M`
- `ROI_with_payout_cap_5M`

Largest-payout exclusion removes the whole day, including both its payout and cost. Payout-cap ROI keeps the day's cost unchanged and caps only hit-day payout.

## Horse Power Rank Dominance Metrics

- `selected_avg_horse_power_rank`
- `selected_median_horse_power_rank`
- `selected_rank1_2_share`
- `selected_rank1_3_share`
- `selected_rank1_5_share`
- `selected_rank6_10_share`
- `non_contiguous_pick_rate`
- `mid_rank_pick_rate`
- `mid_rank_winner_capture`
- `top_rank_preservation`
- `rank_dominance_ratio`

Definitions:

- `non_contiguous_pick_rate`: share of race slates whose selected ranks are not exactly `1..N`.
- `mid_rank_pick_rate`: selected-horse share with `horse_power_rank` from 6 to 10.
- `mid_rank_winner_capture`: capture rate for winners whose `horse_power_rank` is 6 to 10. This requires full `horse_metadata`, not just selected horses.
- `top_rank_preservation`: share of race slates that kept rank 1.
- `rank_dominance_ratio`: selected rank 1-5 share divided by selected rank 6-10 share.

## Dynamic Structure Metrics

- `expert_entropy`
- `scenario_entropy`
- `scenario_crossing_rate`
- `counterfactual_sensitivity`
- `slate_jaccard_change_under_context_perturbation`

Definitions:

- Entropy is Shannon entropy over selected rows.
- `scenario_crossing_rate` is the share of race slates with more than one scenario represented.
- Counterfactual sensitivity and slate Jaccard change are computed when perturbation variants are supplied by `perturbation_id` or `context_perturbation_id`; otherwise they are `NaN`.

## Implementation

Main evaluator:

- `src/win5/evaluation.py`

Sample runner:

- `scripts/evaluate_policies.py`

The sample runner rebuilds existing `base_heads` selections from the existing logic and writes:

- `outputs/evaluation_sample.csv`
- `outputs/evaluation_sample_by_year.csv`
- `outputs/evaluation_sample_metrics.csv`

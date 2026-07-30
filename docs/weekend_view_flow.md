# Weekend View Artifact Flow

This dashboard must not use a generated HTML file as the formal input for later diagnosis artifacts.

Implementation-level current-day/weekend/WIN5 specifications are also kept in:

- `docs/current_day_weekend_win5_spec.md`

## Normal fast/full flow

The formal source of truth is the database plus immutable pre-render artifacts, not a previous HTML and not `recent_race_diagnosis`.

Normal generation should flow as:

```text
DB target_race_entries / target_race_metadata
+ DB v_entries / v_target_horse_combined_strength
+ JV-Link RTODDS/O1 raw records or normalized market rows
  ↓
weekend_shutuba artifact
  ↓
weekend_multidim_rank classic artifact
  ↓
weekend_multidim_rank_v2 / action_layer artifacts
  ↓
classic pre-HTML artifacts
  ↓
HTML
```

Current implementation note:

- `render_weekend_race_dashboard_v2.py` is intentionally artifact-only in fast mode.
- `build_classic_weekend_payload_artifacts.py` still expects classic artifacts:
  - `reports/weekend/weekend_multidim_rank_YYYY-MM-DD_YYYY-MM-DD.csv`
  - `reports/weekend/weekend_shutuba_YYYY-MM-DD_YYYY-MM-DD.csv`
- `build_weekend_multidim_rank_v2.py` expects golden classic artifacts by default:
  - `outputs/golden/weekend/weekend_multidim_rank_YYYY-MM-DD_YYYY-MM-DD.csv`
  - `outputs/golden/weekend/weekend_shutuba_YYYY-MM-DD_YYYY-MM-DD.csv`
- Therefore normal runners must materialize those CSV artifacts from DB/JV-Link inputs before building V2.
- `recent_race_diagnosis`-derived reconstruction is emergency/debug only and must require an explicit allow flag. It is never full quality.

1. DB input materialization
   - Export `weekend_shutuba` from `target_race_entries` / `target_race_metadata`, enriched from `jv_race_entries` when available.
   - Build classic `weekend_multidim_rank` from `v_target_horse_combined_strength` using the target race ids.
   - Copy these artifacts to both `reports/weekend` and `outputs/golden/weekend` so classic and V2 builders read the same DB-derived source.
2. `build_estimated_market_from_win_odds.py`
   - Reads JV-Link RTODDS/O1 raw JSONL and the DB-derived `weekend_shutuba`.
   - Writes `outputs/weekend/estimated_market_from_win_odds_YYYY-MM-DD_YYYY-MM-DD.csv`.
3. `build_weekend_multidim_rank_v2.py`
   - Writes the V2 score/rank CSV for the target weekend.
4. `build_action_layer_v1.py`
   - Writes action layer horse/race classifications.
5. `predict_weekend_fluid_trio_bets.py`
   - Writes weekend fluid trio bet details.
6. `build_classic_weekend_payload_artifacts.py`
   - Uses the classic inputs, not the V2 rank CSV, for classic diagnosis:
     - `reports/weekend/weekend_multidim_rank_YYYY-MM-DD_YYYY-MM-DD.csv`
     - `reports/weekend/weekend_shutuba_YYYY-MM-DD_YYYY-MM-DD.csv`
   - Runs the old classic pre-render order in the artifact build step:
     - `load_weekend_data()`
     - `merge_shutuba_data()`
     - `apply_weekend_diagnosis_pipeline()`
     - `build_weekend_plan_cache()`
     - `build_weekend_plans()`
     - `build_weekend_model_data()`
     - `_build_current_consensus_tables()`
   - Writes pre-HTML classic diagnosis artifacts:
     - `outputs/weekend/classic_diagnosis_race_summary_YYYY-MM-DD_YYYY-MM-DD.csv`
     - `outputs/weekend/classic_diagnosis_horse_detail_YYYY-MM-DD_YYYY-MM-DD.csv`
     - `outputs/weekend/classic_plan_cache_YYYY-MM-DD_YYYY-MM-DD.json`
   - Writes classic payload artifacts from those pre-HTML artifacts:
     - `outputs/weekend/classic_plans_payload_YYYY-MM-DD_YYYY-MM-DD.json`
     - `outputs/weekend/classic_model_data_YYYY-MM-DD_YYYY-MM-DD.json`
     - `outputs/weekend/classic_consensus_race_YYYY-MM-DD_YYYY-MM-DD.csv`
     - `outputs/weekend/classic_consensus_horse_support_YYYY-MM-DD_YYYY-MM-DD.csv`
     - `outputs/weekend/classic_consensus_ticket_overlap_YYYY-MM-DD_YYYY-MM-DD.csv`
     - `outputs/weekend/classic_payload_metadata_YYYY-MM-DD_YYYY-MM-DD.json`
7. `build_old_diagnosis_artifacts.py`
   - Reads `classic_plans_payload` and `classic_model_data`.
   - Writes:
     - `old_diagnosis_race_decision`
     - `weekend_old_diagnosis_bet_plan`
     - `old_diagnosis_trial_class_summary`
   - Formal output must have `decision_source=classic_payload_artifact`.
8. `build_race_classification_v1.py`
   - Merges old diagnosis, action race type, and display status into the classification source of truth.
9. `render_weekend_race_dashboard_v2.py`
   - Reads CSV/JSON artifacts only.
   - Does not run DB-backed diagnosis, full-history `v_entries` reads, or HTML payload extraction.
10. `check_weekend_view_sanity.py`
   - Fails if formal artifacts depend on `classic_html_payload`, if bootstrap was used in normal operation, or if classic/current diagnosis values diverge.

## Current-Day Operational Runner

For same-day generation, use the wrapper below instead of manually chaining
renderers:

```bash
.venv/bin/python scripts/generate_current_day_views.py --date YYYY-MM-DD
```

Validation only:

```bash
.venv/bin/python scripts/generate_current_day_views.py --date YYYY-MM-DD --validate-only
```

This runner exists because the same failure happened more than once:

- race classification CSVs were generated correctly;
- old diagnosis tickets and old-model/V2 bet-level CSVs were generated correctly;
- but the final dashboard was overwritten by the legacy renderer, so the HTML showed
  `display_type_unavailable`, blank race types, or missing model-specific tickets.

Operational rule:

- The final weekend HTML must be rendered with `render_weekend_race_dashboard_v2.py`.
- Do not overwrite `reports/weekend/weekend_race_dashboard_*.html` with
  `render_weekend_race_dashboard.py` after V2 artifacts are generated.
- If a reports-side HTML is needed, copy the V2 HTML to the reports path.
- `generate_current_day_views.py` performs that copy after rendering V2.

The current-day runner also performs the post-generation checks that caught the
2026-06-13 issue:

- `weekend_shutuba` has non-empty `horse_no` and `frame_no` for every row.
- `weekend_multidim_rank_v2` has non-empty `horse_no` and `frame_no`.
- `weekend_fluid_trio_bet_details` has non-empty `ticket`.
- `weekend_old_diagnosis_bet_plan` has non-empty `ticket`.
- `race_classification_v1` exists.
- Both `reports/weekend/weekend_race_dashboard_*.html` and
  `outputs/weekend/weekend_race_dashboard_v2_*.html` contain rendered race
  classification, not `display_type_unavailable` for all races.
- Both HTML outputs contain rendered model-specific ticket counts.
- Classic trial modelData is checked beyond the headline count. The primary
  trial models (`trial_082`, `trial_063`, etc.) must have non-empty per-race
  `bets`. A dashboard is not valid if only `old_model_v2` or `fluid_trio`
  tickets exist while the classic trial tabs show
  `old diagnosis CSVには該当レースの買い目がありません`.
- WIN5 current-view outputs have frame/horse numbers and reasoning columns.

If `--validate-only` fails with `race_classification_not_rendered` or
`model_tickets_not_rendered`, the CSV artifacts may be fine; regenerate the HTML
with the V2 renderer rather than rebuilding the models first.

If `--validate-only` fails with `primary_model_tickets_not_rendered`, rebuild
old diagnosis artifacts before rendering:

```bash
.venv/bin/python scripts/build_old_diagnosis_artifacts.py \
  --start-date YYYY-MM-DD --end-date YYYY-MM-DD \
  --rank-csv outputs/weekend/weekend_multidim_rank_v2_YYYY-MM-DD_YYYY-MM-DD.csv
```

This is usually caused by `classic_model_data_*.json` having the expected trial
rows but empty race-level `bets`. `build_old_diagnosis_artifacts.py` now repairs
that case by filling empty classic trial bets from the deterministic generated
weekend model data built from the same rank CSV and recipe table.

WIN5 same-day view:

- `generate_current_day_views.py` infers the five WIN5 races from the refreshed
  shutuba file.
- If the JRA schedule is nonstandard, pass five explicit ids:

```bash
.venv/bin/python scripts/generate_current_day_views.py --date YYYY-MM-DD \
  --win5-race-id RACE1 \
  --win5-race-id RACE2 \
  --win5-race-id RACE3 \
  --win5-race-id RACE4 \
  --win5-race-id RACE5
```

The WIN5 bridge/view scripts also accept repeated `--race-id`, so they are no
longer tied to the hardcoded 2026-06-14 WIN5 race set.

## Bootstrap rule

`--bootstrap-from-html` is debug/bootstrap only. It is not used by `run_weekend_view_fast.py` or `run_weekend_view_full.py`.

If the classic payload JSON files already exist, normal runs use them and record:

- `classic_payload_source=existing_json_artifact`
- `bootstrap_from_html=false`

If they are missing, normal generation builds the pre-HTML diagnosis artifacts from the classic dashboard entrypoint before writing payload JSON.

The old rank-only fallback (`generated_from_classic_functions`) is debug only and requires `--allow-generated-from-rank`. It must not be used by normal fast/full runners because it does not reproduce the old classic diagnosis payload.

HTML extraction requires both:

- `--bootstrap-from-html`
- `--allow-bootstrap-from-html`

That explicit double opt-in prevents accidental operational fallback to HTML.

## Reconstruction Rule

`recent_race_diagnosis` artifacts are not formal weekend-view inputs.

They may be used only for emergency reconstruction with an explicit `--allow-reconstructed` style flag, and the generated view must be labeled:

- `quality_level=reconstructed`
- HTML title/subtitle includes `[reconstructed]`
- HTML top warning lists missing market/probability/support columns
- market/value/longshot/buy decision outputs are marked as reference only

Normal runners should first attempt DB/JV-Link materialization. If DB-derived artifacts cannot be produced, they should fail rather than silently use `recent_race_diagnosis`.

## Market Source Priority

Future / pre-race weekend views:

- JV-Link `RTODDS/O1`
- phase-stamped `market_snapshot`
- `estimated_market_from_win_odds` derived only from real win odds
- `no_market`

Past / result-confirmed views:

- `market_from_historical_results` from DB historical odds/popularity (`v_entries`, then `v_race_results`)
- JV-Link `RTODDS/O1` if available
- phase-stamped `market_snapshot`
- `no_market`

Historical market values are final/result-confirmed odds and popularity. They are valid for past-date diagnostic views, but they are not equivalent to pre-race odds for future weekend prediction. If historical odds/popularity cover at least 95% of target horses, the view may be labeled `quality_level=full_historical` and must show `market_source=historical_results` in the HTML/manifest.

## Consensus separation

Classic consensus is derived only from classic `modelData` trials. It must not include `old_model_v2` or `fluid` bets.

V2/action/fluid/old-model+V2 display sections may be shown in the dashboard, but they remain separate from classic consensus artifacts.

## Longshot Normalization

`longshot_intrusion_rate` uses `clipped_sum` by default.

Reason:

- The legacy `current_sum` mode summed longshot horses' `top3_rate` values directly.
- That raw value is useful as `longshot_top3_sum`, but it is not a rate and can exceed 1.
- The chaos input named `longshot_intrusion_rate` must stay in the 0..1 range.
- Yearly-fixed backtests for 2020-01-01 through 2026-05-17 showed identical ROI, hit rate, buy race count, bet count, monthly minimum ROI, and drawdown for `current_sum` and `clipped_sum`.
- The only material difference was range safety: `current_sum` produced 21 rows with `longshot_intrusion_rate > 1`, while `clipped_sum` produced 0.

Operational rule:

- Normal fast/full runners use `--longshot-normalization clipped_sum` by default.
- `current_sum` remains available only as an explicit legacy compatibility mode.
- Manifests and classic payload metadata must record `longshot_normalization`.
- Sanity checks fail if `longshot_intrusion_rate > 1`; `longshot_top3_sum > 1` is allowed because it is the raw sum.

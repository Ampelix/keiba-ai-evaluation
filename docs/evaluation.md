# Evaluation

## Walk-forward

統合器はランダム分割を使わず、過去から未来へ進む fold で評価する。

例:

- 2018-2021 train / 2022 test
- 2018-2022 train / 2023 test
- 2018-2023 train / 2024 test

## 主要指標

- `winner_log_loss_mean`
  - レース単位の平均負の対数尤度
- `winner_log_loss_sum`
  - 負の対数尤度の合計
- `n_races`
- `racewise_brier`
  - レースごとの多クラス Brier score 平均
- `top1_accuracy`
- `top3_recall`
- `expected_calibration_error`
- `race_probability_sum_error`

## ベースライン

- uniform
- market
- ability-only
- integrated no-market
- integrated market

## Prediction Report

- `Decision Summary`
  - レース全体の判断補助。confidence / uncertainty / upset / market disagreement を要約する
- `Horse Decision Card`
  - 各馬の active, no-market, market, scenario best/worst, factor summaries, warnings をまとめる
- `Market Disagreement`
  - 基本は market vs no-market fundamental を見る
- `Scenario Decision Table`
  - 展開が変わると本命が変わるかを確認する

## リーク検査

- `available_at > as_of`
- 未来オッズ
- 未来類似レース
- 予測対象レース結果の特徴量混入
- OOF 以外での統合学習
- future fold で fit された前処理器

## 市場あり / 市場なしの比較

- market 入力を変えても no-market 経路が不変であることをテストする
- market 経路はオッズ変形へ反応することをテストする
- `slice_metrics.csv/json` と `ablation_results.csv/json` を成果物として保存する
- `no_market_diagnosis.json/md/html` で no-market の弱点を分解する
- `market_only_gap_cases.json/md/html` で market-only gap を missing signal family へ分解する
- `no_market_feature_coverage.json/md/html` で non-market family ごとの coverage を監査する
- `experiment_registry.json` と `experiment_results.csv/html` で no-market 改善実験の before/after を保存する
- `no_market_v2_experiment_results.json/md/html` で deep non-market 改善案を baseline と比較する
- `no_market_v3_experiment_results.json/md/html` で V3 deep signal 実験を baseline と比較する

## Error Analysis

- `error_cases.csv/json/md/html`
- 失敗モード例:
  - `top_choice_lost_but_top3_hit`
  - `winner_low_probability`
  - `scenario_miss`
  - `high_ood`
  - `low_similarity_sample`
  - `calibration_overboost`

## Expert Contribution

- `expert_contribution.csv/json/md/html`
- 次を併記する
  - standalone performance
  - correlation with final
  - error correlation
  - average feature weight
  - ablation delta
  - useful / harmful slices
  - missing rate
  - OOD sensitivity
  - recommendation

## Calibration Diagnosis

- `calibration_bins.csv/json`
- `calibration_report.md/html`
- 各 bin で `average_predicted`, `empirical_win_rate`, `calibration_gap` を確認する

## Ranking Evaluation

- `ranking_metrics.csv/json`
- `ranking_report.md/html`
- 主指標:
  - `winner_rank_mean`
  - `winner_rank_median`
  - `MRR`
  - `NDCG@3`
  - `NDCG@5`
  - `top1_accuracy`
  - `top3_recall`
  - `top5_recall`

## Scenario Evaluation

- `scenario_evaluation.csv/json`
- `scenario_report.md/html`
- 真の展開ラベルがない場合:
  - direct scenario accuracy は評価不能
  - 代替として conditional winner probability, conflict rate, top-choice change rate を使う

## Improvement Advisor

- `improvement_recommendations.json/md/html`
- 既存評価成果物から次の改善候補を priority 付きで出す

## No-market Diagnosis

- `no_market_diagnosis.csv/json/md/html`
- 主な確認点:
  - `no_market_vs_market_gap`
  - `no_market_winner_rank_distribution`
  - `market_only_information`
  - `no_market_slice_weakness`
  - `no_market_missing_feature_patterns`

`market_only_information` は、市場にだけ反映されている可能性が高い情報であり、no-market 側の feature 不足や OOD の手掛かりとして扱う。実データを入れるまでは説明力の有無だけを見て、性能を断定しない。

## Market Gap Analysis

- `market-gap-analysis`
- `market_only_gap_cases.csv/json/md/html`
- `market_only_gap_breakdown.csv/json/md/html`
- `required_realdata_additions.md/json`
- winner を market が押さえて no-market が落としたケースを抽出し、次の候補へ分解する
  - `missing_sectionals`
  - `missing_passing_positions`
  - `missing_class_strength`
  - `missing_form_signal`
  - `missing_distance_response`
  - `missing_surface_response`
  - `missing_track_bias_signal`

## Feature Coverage

- `feature-coverage`
- `no_market_feature_coverage.csv/json/md/html`
- family 別に coverage / missing rate / leakage risk / no-market allowed を保存する
- `market` family は `no_market_allowed=false` で明示する

## No-market V3 Experiments

- `run-no-market-v3-experiments`
- `compare-no-market-v3`
- `no-market-v3-report`

V3 では、no-market の情報量不足を埋めるために次を比較する。

- ability V3
  - class-adjusted finish
  - margin / time adjusted performance
  - distance / surface / going adjusted performance
  - recency-weighted peak
  - consistency / volatility
- pace V3
  - front runner count
  - pace pressure
  - leader probability
  - gate-style interaction
  - pace duel / lone leader / closing setup
- suitability V3
  - distance / surface / going / course response
  - gate bias by course-distance
  - field size / carried weight response
- form V3
  - recent residual
  - form trend
  - rest interval
  - overuse / comeback risk
- OOD / low sample penalty V3
  - confidence flattening
  - missing signal penalty
  - expert availability gate

各実験は `baseline`, `modified`, `delta_log_loss`, `delta_brier`, `winner_rank_delta`, `recommendation` を保存する。

## Experiment Registry

- `experiment_registry.json`
- `experiment_results.csv/md/html`
- `experiment_comparison.json/md/html`

主要実験:

- ability
- pace
- suitability
- race_archetype
- historical_trend
- ood
- calibration

各実験は OOF backtest 出力を基準に baseline / modified / delta を比較する。合成データで改善しても、そのまま実データ性能を主張してはいけない。

## No-market V2 Experiments

- `run-no-market-v2-experiments`
- `compare-no-market-v2`
- `adopt-no-market-v2`
- 初期セット:
  - ability
  - pace
  - suitability
  - form
  - track
  - archetype
  - historical
  - ood
  - all

`adopt-no-market-v2` は既定で `--dry-run`。比較結果を見ずに既定モデルへ反映しない。

## Real Data Evaluation

実データがある場合の入口:

- `realdata-inventory`
- `adapt-real-data`
- `validate-real-data`
- `audit-real-data`
- `realdata-readiness`
- `realdata-backtest`
- `realdata-predict`

`data-dir` は CSV / Parquet 契約を守る必要があり、`available_at` の導出ルールと列名 mapping は config で監査可能にする。明示的な `--demo-synthetic` がない限り、realdata 系 CLI は合成データへ fallback しない。

`realdata-inventory` は DB / CSV / Parquet 資産を棚卸しし、`adapt-real-data` は利用可能な形式を contract parquet へ変換する。`adapter=auto` は曖昧入力を無理に採用しない。

## Evaluation Dashboard

- `evaluation_dashboard.json/html`
- 次を一画面に集約する
  - overall metrics
  - baseline comparison
  - slice metrics
  - ablation results
  - error analysis
  - expert contribution
  - calibration diagnosis
  - ranking quality
  - scenario evaluation
  - market-only gap breakdown
  - no-market v3 experiments
  - required real data additions
  - improvement recommendations

## 校正

- raw probability と calibrated probability を別保存する
- 既定の final probability は calibrated variant
- final rank distribution の1着列は final probability と整合する
- market / no-market の双方で before/after `log_loss` と `ece` を保存する
- `warning_if_calibration_worsens_metrics` と horse-level calibration delta warning を監査に残す

## 既知の未完了項目

- 実データでのスライス性能は未検証
- 高度アブレーションと長期監視は今後拡張予定
- 合成データの評価は動作確認用であり、実運用性能を示さない

## candidate retest

- `retest-candidate`
  - `all_nonmarket_candidate` を fold 別 / 期間別 / slice 別に再評価する
- 保存物
  - `candidate_retest_results.csv/json`
  - `candidate_retest_report.md/html`
- 判定
  - `adopt_ready`
  - `retest_required`
  - `reject`
  - `needs_more_data`

## candidate-adoption-check の読み方

- 平均 `delta_log_loss`
- `delta_brier`
- fold 別 improved / worsened 数
- leakage / market domain check
- low sample warning
- perturbation sanity

本流採用は自動では行わない。
fold 結果が mixed の場合は `retest_required` を維持し、改善 fold があっても単発改善だけで `adopt_ready` にしない。

## trace / counterfactual / perturbation

- `prediction_trace`
  - stage 別の内部値
- `horse_trace`
  - 馬ごとの主要押し上げ / 押し下げ要因
- `contribution_trace`
  - family / feature 寄与
- `counterfactual_ablation_by_horse`
  - family 除去時の rank / probability 変化
- `perturbation_test_results`
  - odds 変更で no-market 不変、market 反応を必須 sanity とする

trace は説明補助であり、因果効果の証明ではない。

## build isolation

- `python -m build` が環境依存のネットワーク解決で失敗した場合は失敗として記録する
- そのうえで `python -m build --no-isolation` を追加実行し、fallback 結果も品質ゲートに残す

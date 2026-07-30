# Model Card

## 目的

複数の専門分析を構造化データとして保存し、研究・監査可能な最終勝率を返す。

## 入力

- `RaceSnapshot`
- `as_of`
- 学習済み `ModelBundle`

## 出力

- `PredictionBundle`
- JSON / HTML レポート

## 主要モデル

- `data_audit`
  - 未来情報、重複、欠損、不正結果混入を検査
- `ability`
  - 過去走、着順、時計、着差、任意 sectionals、passing positions、class/field-size 調整から基礎能力像を返す
- `form_and_trip`
  - recent residual、休養、近走安定性、trip proxy、training/paddock optional signal などの状態ベースライン
- `suitability`
  - distance/surface/going/course/gate/field size/斤量を使う縮小付き適合ベースライン
- `pace`
  - `high_pace / normal_pace / slow_pace` と `lone_leader / pace_duel / front_collapse / slow_sprint`
- `race_archetype`
  - fundamental / market-aware race signature を分離した近傍探索
- `historical_trend`
  - named race residual を全体傾向へ縮小し、市場依存荒れ履歴と構造的不確実性を分離する
- `track_bias`
  - 当日近接条件の馬場観測から clock/front/inside bias を推定
- `market`
  - オッズからのインプライド確率と市場集中
- `uncertainty`
  - intrinsic uncertainty、OOD、favorite loss risk など
- `no_market_v3`
  - ability / pace / suitability / form / OOD penalty の deep non-market signal 実験群
- `integrator`
  - race-wise softmax stacking
- `calibrator`
  - temperature scaling

## 学習データ

- 実データは利用者提供の CSV / Parquet
- デモとテストは合成データ
- 合成データは動作確認用であり、実性能を示さない

## 学習方式

- 専門家を学習
- walk-forward で OOF 専門家予測を作成
- OOF だけで統合器を学習
- market / no-market を別保存

## 評価

- `winner_log_loss_mean`
- `winner_log_loss_sum`
- `racewise_brier`
- `top1_accuracy`
- `top3_recall`
- `expected calibration error`
- calibration worsening warning
- horse-level raw/calibrated delta
- `race_probability_sum_error`
- active / no-market / market entropy
- final rank consistency

## 適用範囲

- 研究、監査、意思決定支援
- 予測根拠の確認
- システム品質の検証

## 既知の限界

- 実データ性能未検証
- `form`, `suitability`, `historical_trend`, `track_bias` は軽量ベースライン
- training logs / paddock / sectionals が欠損していると no-market 改善余地を十分に使えない
- passing_positions / sectionals / training_logs / paddock / track_observations が薄いと `market_only_information` を十分に分解できない
- `market_only_information` を完全に説明できる保証はない
- state space model、階層ベイズ、映像、血統、騎手戦術は未実装
- 類似事例や named race residual は因果説明ではない

## 誤用リスク

- 的中保証や利益保証として使わない
- 合成データ成績を実運用性能とみなさない
- market 情報を horse ability の根拠と取り違えない
- no-market 経路へ final odds / popularity rank / odds snapshots / payout を混入させない
- no-market V3 でも market 由来列や market expert availability/uncertainty を混入させない
- market vs active comparison は active variant が market 系のとき循環的になる

## all_nonmarket_candidate

- `all_nonmarket_candidate` は candidate であり、現時点では本採用ではない
- `ood_penalty` と `calibration_alternative` は直近悪化のため候補採用から除外する
- fold / period / slice の再検証後にのみ採用可否を判断する
- fold 結果が mixed の場合は `retest_required` を維持し、bundle 自動切替は行わない

## 追加された説明成果物

- `model_structure_report`
  - expert 一覧、feature domain、integrator、calibrator、leakage check 箇所
- `prediction_trace`
  - feature flattening から final probability までの段階値
- `horse_trace`
  - 馬単位の positive / negative contributors
- `counterfactual_ablation_by_horse`
  - family 除去時の局所変化
- `perturbation_test_results`
  - 構造 sanity 確認

これらは説明補助であり、因果証明ではない。

## 品質ゲート上の注意

- full 品質ゲートでは `pytest -q` と build を別々に確認する
- isolated build がネットワーク解決で失敗した場合は、その失敗と `--no-isolation` fallback の両方を残す

# Architecture

## 全体像

```mermaid
flowchart TD
  A[CSV or Parquet] --> B[DataRepository]
  B --> C[RaceSnapshot as_of]
  C --> D[DataAuditExpert]
  C --> E[Fundamental Experts]
  C --> F[Pace Expert]
  C --> G[Race Archetype Expert]
  C --> H[Historical Trend Expert]
  C --> I[Track Bias Expert]
  C --> J[Market Expert]
  E --> K[Scenario Simulator]
  F --> K
  E --> L[ExpertOutput]
  G --> L
  H --> L
  I --> L
  J --> L
  K --> M[Flatten + FeatureManifest]
  M --> N[Integrator no-market]
  M --> O[Integrator market]
  N --> P[TemperatureScaler no-market]
  O --> Q[TemperatureScaler market]
  P --> R[PredictionBundle]
  Q --> R
  R --> S[Critic Agent]
  R --> T[Explainer Agent]
  R --> U[JSON / HTML / CLI / API]
```

## 専門家 DAG

1. `RaceSnapshot` 作成
2. `data_audit`
3. `ability`
4. `form_and_trip`
5. `suitability`
6. `pace`
7. `race_archetype`
8. `historical_trend`
9. `track_bias`
10. `market`
11. `uncertainty`
12. `simulation`
13. `integrator`
14. `calibration`
15. `prediction consistency validation`
16. `critic`
17. `explainer`
18. `artifact save`

## 市場あり / 市場なし分離

`FeatureManifestEntry.domain` で統合特徴を明示管理する。

- `FUNDAMENTAL`
- `MARKET`
- `RESULT_HISTORY`
- `METADATA`

no-market 経路は次だけを許可する。

- `FUNDAMENTAL`
- `RESULT_HISTORY`
- `METADATA`

market 経路だけが `MARKET` を読む。

予測成果物では、確率系を次のように分離する。

- `scenario_probability_summary`: pace expert と simulator 由来
- `final_win_probabilities`: active integrator / calibrator が採用した最終勝率
- `final_rank_distribution`: active final probability と整合する順位分布
- `simulation_rank_distribution`: 参考用の simulator 周辺分布
- `market_comparison.market_vs_fundamental`: 市場 vs no-market
- `market_comparison.market_vs_active`: 市場 vs active
- `calibration_audit`: market / no-market の before/after metrics、悪化 warning、温度
- `final_win_probabilities[*].warnings`: horse-level raw/calibrated delta warning

## ModelBundle

```mermaid
flowchart LR
  A[train-experts] --> D[train-bundle]
  B[build-oof-predictions] --> D
  C[train-integrator] --> D
  D --> E[manifest.json]
  D --> F[experts/*.joblib]
  D --> G[integrator_market.joblib]
  D --> H[integrator_no_market.joblib]
  D --> I[calibrator_market.joblib]
  D --> J[calibrator_no_market.joblib]
  D --> K[feature_manifest.json]
  D --> L[config_snapshot.yaml]
  D --> M[_SUCCESS]
```

通常の CLI / API 予測は必ず bundle をロードする。不完全 bundle、checksum 不一致、future-trained bundle は拒否する。

## 統合モデル

- 専門家の OOF 出力だけを学習に使う
- レース内 softmax で勝率合計を 1 にする
- market / no-market を別モデルで保存する
- temperature scaling を別保存する

## 反証と説明

- `critic` は警告、崩れ条件、サンプル不足を返す
- `explainer` は既存の `PredictionBundle` を文章化する
- どちらも勝率を書き換えない

## candidate bundle と default bundle

- `artifacts/keiba_ai/candidates/all_nonmarket_candidate/`
  - `manifest.json`
  - `feature_manifest.json`
  - `model_config.yaml`
  - `metrics.json`
  - `adoption_status.json`
- これは候補保存用であり、`models/bundles/` の runtime bundle を置き換えない
- `candidate-adoption-check` は dry-run 既定で、default bundle を自動更新しない
- mixed fold の candidate は default bundle へ昇格させず、`retest_required` のまま保持する

## retest / trace / perturbation

- `retest-candidate`
  - OOF/backtest 出力を year split, rolling, expanding, leave-course-out, leave-class-out, latest holdout で再評価する
- `trace-prediction`
  - `PredictionBundle.metadata` に保存された lineage, feature set, integrator coefficient, flatten 後入力から trace を生成する
- `trace-counterfactual`
  - family 単位の local ablation で確率差を近似する
- `perturbation-test`
  - odds / gate / style / distance / trip 系変更に対する構造反応を見る
- `model-structure-report`
  - learned / heuristic / deterministic の区別と leakage check 点を可視化する

## learned / heuristic / deterministic

- learned
  - expert 学習済み部分
  - market / no-market race softmax integrator
  - temperature calibrator
- heuristic
  - candidate gating
  - counterfactual local ablation
  - perturbation sanity test
- deterministic
  - flattening
  - validator
  - artifact rendering

## 品質ゲートと build fallback

- full quality gate は `pytest -q`, build, demo, evaluate-run, trace CLI, `git diff --check` を含む
- isolated build がネットワーク要因で失敗した場合も失敗事実は残し、`--no-isolation` の fallback を別結果として保存する

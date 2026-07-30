# コマンドガイド

個別スクリプトを名前だけで選ぶ必要はありません。まず目的を選び、対応する入口だけを実行してください。

番号選択で起動する場合:

```bash
.venv/bin/python scripts/keiba_eval_menu.py
```

## まず使う入口

| 目的 | 実行するもの | 得られるもの |
| --- | --- | --- |
| インストール確認 | `keiba-ai demo` | 合成データ、学習済みbundle、予測JSON/HTML |
| 合成データの評価 | `keiba-ai evaluate-run` | OOF評価、校正、slice、ablation、評価HTML |
| 実DBの正式評価 | `run_reproducible_realdata_evaluation.py` | DB正規化から監査・walk-forward評価・manifestまで |
| 中断した実DB評価の再開 | 同ランナーに `--resume` | 完了済み段階を再利用して続行 |
| 保存済み予測の検査 | `validate-prediction` / `compare-market` / `audit-report` | 確率整合性、市場との差、監査結果 |

## 代表コマンド

### 1. DBなしで全部の流れを確かめる

```bash
.venv/bin/keiba-ai demo --config-path configs/demo.yaml
.venv/bin/keiba-ai evaluate-run --config-path configs/demo.yaml
```

`demo` はデータ作成、OOF学習、統合器、bundle保存、予測、HTML/JSONレポートまでを実行します。
`evaluate-run` は評価ダッシュボードを生成します。

### 2. JV-Link正規化DBから正式評価する

```bash
.venv/bin/python scripts/run_reproducible_realdata_evaluation.py \
  --config-path configs/realdata_full_all_races_2022_2025.yaml \
  --output-root artifacts/reproducible_realdata_evaluation_2022_2025
```

内部で次をこの順に実行します。

```text
PostgreSQL adapter
  → data validation
  → readiness check
  → walk-forward backtest
  → market / no-market / calibration / slice / ablation / strict audits
  → reproducibility manifest
```

止まった場合:

```bash
.venv/bin/python scripts/run_reproducible_realdata_evaluation.py \
  --config-path configs/realdata_full_all_races_2022_2025.yaml \
  --output-root artifacts/reproducible_realdata_evaluation_2022_2025 \
  --resume
```

Review AIを後から追加する場合は、`--skip-review-ai` を付けずに同じコマンドを再実行します。

## 保存済み予測に対する確認

`predict` または `demo` が作った prediction JSON を渡します。

```bash
.venv/bin/keiba-ai validate-prediction --prediction-json artifacts/keiba_ai/reports/PREDICTION.json
.venv/bin/keiba-ai compare-market --prediction-json artifacts/keiba_ai/reports/PREDICTION.json
.venv/bin/keiba-ai audit-report --prediction-json artifacts/keiba_ai/reports/PREDICTION.json
.venv/bin/keiba-ai explain-report --prediction-json artifacts/keiba_ai/reports/PREDICTION.json
```

| コマンド | 確認すること |
| --- | --- |
| `validate-prediction` | 確率和、順位分布、bundleと時点整合性 |
| `compare-market` | 市場あり・なし・active経路の差分 |
| `audit-report` | 保存済み監査結果と反証所見 |
| `explain-report` | 既存結果を変更しない説明文 |

## 個別スクリプトについて

公開版の `scripts/` にある個別ファイルを、通常の評価のために直接実行する必要はありません。
個別実行は、次のような開発・調査目的だけに使います。

- 特定の特徴量や専門家の仮説検証
- 既存評価の深掘り
- Review AI の個別段階だけの再実行

旧 `v4` 系の実験スクリプトは前段のartifactに依存するため、この公開評価環境の標準フローには含めません。
「何を実行すべきか」で迷った場合は、まず `demo` またはDB評価ランナーを選んでください。

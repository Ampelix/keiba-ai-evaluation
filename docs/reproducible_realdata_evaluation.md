# DB起点の再現可能な実データ評価

`scripts/run_reproducible_realdata_evaluation.py` は、JV-Link 正規化済みの
PostgreSQL を唯一の入力として、対応済みの `keiba_ai` 評価成果物を再生成する。
`artifacts/` 配下のCSV・Parquet・HTMLは入力ではなく、すべて捨てて作り直せる派生成果物である。

## 前提

- `.env` の `DATABASE_URL` が、JV-Link 正規化済み PostgreSQL を指す。
- 少なくとも `jv_race_metadata`、`jv_race_entries`、`v_race_results` が利用可能である。
- `official_win5` を使う設定では `jv_win5_payouts` も必要である。
- 依存関係を導入済みである。

```bash
.venv/bin/pip install -e '.[dev,postgres]'
```

## 実行

2022〜2025の設定例:

```bash
.venv/bin/python scripts/run_reproducible_realdata_evaluation.py \
  --config-path configs/realdata_full_all_races_2022_2025.yaml \
  --output-root artifacts/reproducible_realdata_evaluation_2022_2025
```

途中で失敗・中断した場合:

```bash
.venv/bin/python scripts/run_reproducible_realdata_evaluation.py \
  --config-path configs/realdata_full_all_races_2022_2025.yaml \
  --output-root artifacts/reproducible_realdata_evaluation_2022_2025 \
  --resume
```

Review AIを後回しにして、まず基礎評価だけを作る場合:

```bash
.venv/bin/python scripts/run_reproducible_realdata_evaluation.py --skip-review-ai
```

## 実行内容

1. PostgreSQLから契約準拠のParquetを再生成する。
2. 契約検証と実データreadiness検査を実行する。
3. walk-forward backtest、market/no-market比較、校正、slice、ablation、scenario評価を生成する。
4. Review AIのデータセット、ラベル、OOF構造予測、リーク監査、比較レポートを生成する。
5. `reproducibility_manifest.json` に設定ハッシュ、Git commit、実行済み段階、主要成果物のSHA-256を記録する。

## 範囲外

旧 `v4`〜`v4.19.5` 実験群は、前世代の `artifacts/` を直接読む箇所が残っている。
このランナーには含めない。DBから同様に再現するには、基底特徴量生成から各世代を順に実行する
独立したbootstrap DAGへ整理する必要がある。

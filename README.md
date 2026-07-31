# keiba-ai-evaluation

競馬分析基盤 `keiba-db` から切り出した、公開可能な評価・監査環境です。
実データや学習済みモデルを配布するのではなく、利用者が適法に保持する
JV-Link 正規化 PostgreSQL から、学習入力・walk-forward 評価・監査レポートを
再生成できることを目的にしています。

## できること

- `available_at <= as_of` を強制し、未来情報の混入を防ぐ
- 市場特徴を `FeatureManifest` で明示管理し、market / no-market 経路を分離する
- 複数の専門家モデルを OOF 予測で統合し、race-wise softmax と校正を評価する
- calibration、slice、scenario、ablation、strict leakage audit をまとめて出力する
- JSON / CSV / Markdown / HTML のローカル評価ダッシュボードを生成する
- 実データなしでも、合成データによる end-to-end デモを実行する

確率を決めるのは統合モデルだけです。説明、反証、外部ドキュメント類推は
既存の結果を報告・検査する補助層であり、勝率を変更しません。

## 含まれるもの / 含まれないもの

| 含まれるもの | 含まれないもの |
| --- | --- |
| 評価コード、データ契約、PostgreSQL adapter、テスト、設定、設計文書 | JV-Link実データ、DB接続情報、`.env` |
| DB起点の再現評価ランナー | 学習済みbundle、オッズスナップショット、巨大な中間CSV/Parquet |
| 合成デモとHTMLレポート生成 | 投票自動化、利益保証、運用上の買い目指示 |

## 最短デモ（DB不要）

### 1. コードを取得する

```bash
git clone https://github.com/Ampelix/keiba-ai-evaluation.git
cd keiba-ai-evaluation
```

### 2. Python環境を作る

Python 3.11以降を用意して実行します。PostgreSQL adapter も使う場合は
`postgres` extra を含めて導入します。

```bash
python -m venv .venv
.venv/bin/pip install -U pip
.venv/bin/pip install -e '.[dev,postgres]'
```

### 3. 合成データで動作を確認する

```bash

.venv/bin/keiba-ai demo --config-path configs/demo.yaml
.venv/bin/keiba-ai evaluate-run --config-path configs/demo.yaml
```

生成されたJSON / HTMLレポートは、設定の `artifact_dir` 配下に保存されます。
このデモはソフトウェアの動作確認用であり、実運用の精度証明ではありません。

### 4. 開発用チェック（任意）

```bash
.venv/bin/ruff check src/keiba_ai tests
.venv/bin/mypy -p keiba_ai
.venv/bin/pytest -q
.venv/bin/python -m build --no-isolation
```

## JV-Link正規化DBからの再現評価

前提は、利用者自身が適法に取得・保持するJV-Linkデータを、ローカルPostgreSQLへ
正規化済みであることです。少なくとも次のテーブル/ビューが必要です。

```text
jv_race_metadata
jv_race_entries
v_race_results
jv_win5_payouts              # official_win5 設定を使う場合
```

この公開repoは**評価環境**です。JV-Linkの契約・認証、Windows連携、原データ取得、
および運用DBの初期投入は利用者の環境・ライセンスに依存するため含めません。DBを
用意できない場合でも、上記の合成デモで全体のコード経路を確認できます。

接続情報はGit管理しない `.env` に置きます。

```bash
DATABASE_URL='postgresql+psycopg2://USER:PASSWORD@localhost:5432/DBNAME'
```

評価を実行します。

```bash
.venv/bin/python scripts/run_reproducible_realdata_evaluation.py \
  --config-path configs/realdata_full_all_races_2022_2025.yaml \
  --output-root artifacts/reproducible_realdata_evaluation_2022_2025
```

途中で止まった場合は `--resume` を付けます。完了済みの成果物を検出するため、
重い backtest をやり直しません。

```bash
.venv/bin/python scripts/run_reproducible_realdata_evaluation.py \
  --config-path configs/realdata_full_all_races_2022_2025.yaml \
  --output-root artifacts/reproducible_realdata_evaluation_2022_2025 \
  --resume
```

Review AIを含む追加評価を後から実行する場合は、`--skip-review-ai` を付けずに
同じコマンドを実行します。

## 出力と再現性

```text
artifacts/reproducible_realdata_evaluation_2022_2025/
├── normalized/                    # DBから再生成した契約準拠データ
├── backtest/
│   ├── evaluation_dashboard.html
│   ├── backtest_summary.md
│   ├── oof_predictions.parquet
│   ├── calibration_bins.*
│   ├── slice_metrics.*
│   ├── ablation_results.*
│   └── strict_audit_*.*
├── logs/
└── reproducibility_manifest.json  # 設定hash、Git commit、成果物hash
```

`reproducibility_manifest.json` は、実行に使った設定ハッシュ、Git commit、
段階ごとの主要成果物SHA-256を残します。巨大な派生成果物をGitへ置かなくても、
同じ入力DBとコードから監査可能な形で再生成できます。

実行目的ごとの入口は [コマンドガイド](docs/command_guide.md) にまとめています。

番号選択式の簡易メニューも使えます。

```bash
.venv/bin/python scripts/keiba_eval_menu.py
```

## 週末ビュー（正規化DBからの完全生成）

対象日のレース・出走馬・馬番枠番・過去成績などを、利用者自身がJV-Link等から
正規化DBへ投入済みであれば、以下の一つのコマンドで週末ビュー一式を生成できます。
外部サイトの取得・スクレイピングはこの公開コマンドでは行いません。

```bash
.venv/bin/python scripts/run_public_weekend_view.py --date 2026-06-14
```

生成前に確認を省略する場合は `--yes` を付けます。DB接続先は `PSQL_URL` または
`DATABASE_URL`（`.env` も可）で指定し、必要なら `--psql-url` で明示します。

```bash
.venv/bin/python scripts/run_public_weekend_view.py --date 2026-06-14 --yes
```

順位・アクション層・買い目候補・旧診断・レース分類・HTMLダッシュボードに加え、
条件を満たす5レースがある日はWIN5ビューも生成します。WIN5を作らない場合は
`--skip-win5` を指定してください。主な出力は次の通りです。

- `reports/weekend/weekend_race_dashboard_<date>_<date>.html`
- `outputs/weekend/current_day_generation_manifest_<YYYYMMDD>.json`
- `outputs/reasoning/win5_view_<YYYYMMDD>.html`（WIN5ありの場合）

既存成果物だけを検証するには、同じコマンドに `--validate-only` を追加します。
DBスキーマや投入データの準備は公開範囲に含めず、実データ・認証情報・取得元の
利用条件は利用者が管理してください。

### 入力不足・生成エラーの確認方法

生成開始時に、DB接続と対象日の入力充足率を検査します。確認結果は
`outputs/reports/weekend_view_input_health_<date>_<date>.md` に保存され、対象レース数、
出走馬数、馬番・枠番・騎手・距離・オッズ・人気などの取得率を確認できます。

生成後は `outputs/weekend/current_day_generation_manifest_<YYYYMMDD>.json` に最終検証結果を
保存します。次の状態はエラーとして終了します。

- 必須のCSVまたはHTML成果物が生成されていない
- 出走表の馬番または枠番が不完全
- レース分類やモデル別買い目が最終HTMLへ反映されていない
- WIN5を有効にした場合に、必要な5レースまたはWIN5成果物を作れない

オッズ・人気が未取得の場合は、生成前レポートで `no_market` 品質として警告します。
この場合もDB由来のビューを生成できることがありますが、市場情報を使う評価・表示の
完全性は保証されません。既存成果物の確認だけを再実行するには次を使います。

```bash
.venv/bin/python scripts/run_public_weekend_view.py --date 2026-06-14 --skip-win5 --validate-only
```

## 参考: この環境でのDB起点評価例

2022〜2025年を4-fold walk-forwardで評価したローカル実行例では、24,016レース・
294,969出走馬予測に対して次を記録しました。

| 指標 | 値 |
| --- | ---: |
| Top-1 accuracy | 0.296760 |
| Top-3 recall | 0.580321 |
| Winner log loss | 2.176792 |
| Race-wise Brier | 0.842938 |
| ECE | 0.007947 |

これは特定のローカルDBスナップショットでの監査値です。データ更新、対象レース、
市場情報の時点、設定が異なれば再現値も変わります。収益や将来の的中を保証するものではありません。

## 制約とロードマップ

- この公開環境は、DB起点で再現できる正式な `keiba_ai` 評価経路を対象にします。
- 旧 `v4`〜`v4.19.5` 実験群は過去の `artifacts/` を直接読む箇所が残るため、含めません。
- 旧実験群は、基底特徴量生成から始まる独立bootstrap DAGへ移行予定です。
- 詳しい契約と設計は [data contract](docs/data_contract.md)、[architecture](docs/architecture.md)、[evaluation](docs/evaluation.md)、[再現評価手順](docs/reproducible_realdata_evaluation.md) を参照してください。

## ライセンス

現時点ではライセンスを付与していません。ソースは閲覧可能ですが、再利用・再配布・商用利用には著作権者の許可が必要です。外部コントリビューションや派生物の配布を始める前に、MIT等の明示的なライセンスを追加してください。

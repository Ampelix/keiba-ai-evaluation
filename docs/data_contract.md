# Data Contract

## 時点

全主要テーブルで、可能な範囲で次を保持する。

- `event_time`
- `available_at`
- `ingested_at`
- `source_id`

内部標準は UTC。予測関数は `as_of` を受け、`available_at <= as_of` の行だけを使う。

## 最低限のテーブル

### races

- `race_id: str`
- `race_name: str`
- `race_date: datetime`
- `post_time: datetime`
- `course: str`
- `surface: str`
- `distance_m: int`
- `going: str | null`
- `weather: str | null`
- `race_class: str | null`
- `age_condition: str | null`
- `sex_condition: str | null`
- `weight_rule: str | null`
- `field_size: int`

### entries

- `race_id: str`
- `horse_id: str`
- `gate: int | null`
- `horse_number: int | null`
- `carried_weight: float | null`
- `jockey_id: str | null`
- `trainer_id: str | null`
- `age: int | null`
- `sex: str | null`
- `declared_running_style: str | null`
- `available_at: datetime`

### horses

- `horse_id: str`
- `birth_date: datetime | null`
- `sex: str | null`
- `sire_id: str | null`
- `dam_id: str | null`
- `damsire_id: str | null`
- `available_at: datetime`

### past_runs

- `race_id: str`
- `horse_id: str`
- `finish_position: int | null`
- `finish_time: float | null`
- `margin: float | null`
- `final_odds: float | null`
- `popularity_rank: int | null`
- `carried_weight: float | null`
- `jockey_id: str | null`
- `gate: int | null`
- `passing_positions: str | null`
- `available_at: datetime`

### sectionals

任意。なくても動く。

- `race_id: str`
- `horse_id: str`
- `split_index: int`
- `split_distance_m: int | null`
- `elapsed_time: float | null`
- `split_time: float | null`
- `position: int | null`
- `available_at: datetime`

### odds_snapshots

- `race_id: str`
- `horse_id: str`
- `odds_type: str`
- `odds: float | null`
- `observed_at: datetime`
- `available_at: datetime`

### track_observations

- `race_id: str`
- `course: str`
- `surface: str`
- `distance_m: int`
- `race_time: float | null`
- `pace_features: str | null`
- `inside_outside_features: str | null`
- `front_closer_features: str | null`
- `available_at: datetime`

### race_results

- `race_id: str`
- `horse_id: str`
- `finish_position: int | null`
- `finish_time: float | null`
- `disqualified: bool | null`
- `available_at: datetime`

## 欠損時の扱い

- 数値を捏造しない
- `null` と `warnings` を返す
- `sectionals` 欠損時は ability の区間能力を縮退する
- `track_observations` 欠損時は track bias を `track_bias_unavailable` とする
- `odds_snapshots` 欠損時は market 専門家だけが縮退し、no-market 経路は影響を受けない

## サンプル

- CSV 例: `keiba-ai generate-demo-data` 後の `data/.../contract_examples`
- Parquet 例: 合成データ出力

## 実データ inventory / adapter

- `realdata-inventory`
  - DB / CSV / Parquet 資産を棚卸しし、推定 table kind と coverage を出す
- `adapt-real-data`
  - 検出できた形式を contract parquet へ変換する
  - 付与するもの:
    - `available_at`
    - `source_id`
    - `ingested_at`
  - 正規化するもの:
    - timezone → UTC
    - `race_id` / `horse_id` → string
  - 曖昧入力は勝手に採用せず mapping report を出して fail する

DB adapter を使う場合も読み取り専用前提で、予測対象 race の `race_results` や未来オッズを特徴へ混ぜない。

## 注意

- `past_runs.final_odds` と `popularity_rank` は履歴列として保存できるが、market 以外の専門家へ混入させない
- 将来情報を含む行は repository 層で除外される
- prediction JSON では market / no-market / active probability lineage を別保存する

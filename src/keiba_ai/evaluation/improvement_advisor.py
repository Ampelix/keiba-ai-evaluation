from __future__ import annotations

from pathlib import Path

import pandas as pd

from keiba_ai.evaluation.common import write_structured_outputs


def _to_float(value: object, default: float | None = None) -> float | None:
    numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(numeric):
        return default
    return float(numeric)


def generate_improvement_recommendations(
    summary: dict[str, float],
    slice_rows: list[dict[str, object]],
    ablation_rows: list[dict[str, object]],
    error_rows: list[dict[str, object]],
    contribution_rows: list[dict[str, object]],
    calibration_rows: list[dict[str, object]],
    ranking_rows: list[dict[str, object]],
    scenario_rows: list[dict[str, object]],
    output_dir: str | Path,
) -> list[dict[str, object]]:
    recommendations: list[dict[str, object]] = []
    if any(bool(row.get("warning_if_low_sample")) for row in slice_rows):
        recommendations.append(
            {
                "priority": "medium",
                "target": "data",
                "finding": "一部 slice が低サンプルで不安定。",
                "evidence": "slice_metrics warning_if_low_sample",
                "suggested_change": "対象条件の学習データを増やし、低サンプル slice の閾値を監視する。",
                "expected_benefit": "slice 別の評価解釈が安定する。",
                "risk": "データ追加前は false positive が残る。",
                "required_data": "同条件の過去レース追加",
                "test_to_add": "slice low-sample regression test",
            }
        )
    for row in ablation_rows:
        delta = row.get("delta_vs_full_log_loss")
        if isinstance(delta, (int, float)) and float(delta) < -0.01:
            recommendations.append(
                {
                    "priority": "high",
                    "target": row["ablation_name"],
                    "finding": f"{row['ablation_name']} を除外すると log loss が改善している。",
                    "evidence": f"ablation delta_vs_full_log_loss={delta}",
                    "suggested_change": "当該特徴群の重み制約、入力縮退、もしくは再学習を検討する。",
                    "expected_benefit": "不要または有害な signal の影響を軽減できる。",
                    "risk": "本当に他 slice でも有害かは再検証が必要。",
                    "required_data": "slice 別 ablation の追加確認",
                    "test_to_add": f"{row['ablation_name']} ablation regression test",
                }
            )
    for row in contribution_rows:
        recommendation = str(row.get("recommendation", ""))
        if recommendation in {"remove_candidate", "weaken"}:
            recommendations.append(
                {
                    "priority": "medium" if recommendation == "weaken" else "high",
                    "target": row["expert_name"],
                    "finding": f"{row['expert_name']} の寄与が弱いか逆効果の可能性がある。",
                    "evidence": f"ablation_delta_log_loss={row.get('ablation_delta_log_loss')}, average_feature_weight={row.get('average_feature_weight')}",
                    "suggested_change": "重み制約、availability gate、特徴見直しを行う。",
                    "expected_benefit": "統合器の過学習やノイズ依存を下げる。",
                    "risk": "slice 限定で有用な signal を落とす可能性がある。",
                    "required_data": "expert slice 別評価",
                    "test_to_add": f"{row['expert_name']} contribution regression test",
                }
            )
    for row in calibration_rows:
        average_predicted = _to_float(row.get("average_predicted"), 0.0)
        if bool(row.get("overconfident")) and average_predicted is not None and average_predicted > 0.2:
            recommendations.append(
                {
                    "priority": "high",
                    "target": "calibration",
                    "finding": "高確率帯で過信している bin がある。",
                    "evidence": f"variant={row.get('variant')} gap={row.get('calibration_gap')}",
                    "suggested_change": "temperature 以外の校正や variant 別校正データ見直しを検討する。",
                    "expected_benefit": "高確率帯の過信を抑えられる。",
                    "risk": "低確率帯の校正が悪化する可能性がある。",
                    "required_data": "より長い holdout 期間",
                    "test_to_add": "calibration high-probability bin regression test",
                }
            )
            break
    if any("scenario_miss" in str(row.get("suspected_failure_modes", "")) for row in error_rows):
        recommendations.append(
            {
                "priority": "medium",
                "target": "pace",
                "finding": "scenario miss が複数レースで観測される。",
                "evidence": "error_cases suspected_failure_modes",
                "suggested_change": "pace / scenario feature の再設計と scenario gate の検証を行う。",
                "expected_benefit": "展開依存レースの誤差を減らせる。",
                "risk": "scenario が sparse な条件では不安定。",
                "required_data": "より詳細な脚質・通過順データ",
                "test_to_add": "scenario sensitivity regression test",
            }
        )
    winner_rank_mean = _to_float(ranking_rows[0].get("winner_rank_mean"), 9.0) if ranking_rows else None
    if winner_rank_mean is not None and winner_rank_mean > 3.0:
        recommendations.append(
            {
                "priority": "medium",
                "target": "ranking",
                "finding": "勝ち馬の平均順位がまだ高い。",
                "evidence": f"winner_rank_mean={ranking_rows[0].get('winner_rank_mean')}",
                "suggested_change": "上位候補の識別に効く expert family を再重み付けする。",
                "expected_benefit": "top1 / top3 の質が上がる。",
                "risk": "log loss 改善と相反する可能性がある。",
                "required_data": "course / field-size slice の比較",
                "test_to_add": "ranking regression test",
            }
        )
    if not recommendations:
        recommendations.append(
            {
                "priority": "low",
                "target": "evaluation",
                "finding": "現時点で強い悪化信号は限定的。",
                "evidence": f"winner_log_loss_mean={summary.get('winner_log_loss_mean')}",
                "suggested_change": "実データ投入後に同じ評価ループを再実行する。",
                "expected_benefit": "改善優先順位を実データで再判定できる。",
                "risk": "合成データでは改善方向が偏る。",
                "required_data": "実データ backtest",
                "test_to_add": "real-data smoke evaluation test",
            }
        )
    recommendations = sorted(
        recommendations,
        key=lambda row: {"critical": 0, "high": 1, "medium": 2, "low": 3}.get(str(row["priority"]), 9),
    )
    write_structured_outputs(recommendations, output_dir, "improvement_recommendations", "Improvement Recommendations", summary_lines=["heuristic next-step recommendations from current evaluation artifacts"])
    return recommendations

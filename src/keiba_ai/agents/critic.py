from __future__ import annotations

from keiba_ai.schemas.evidence import CriticFinding
from keiba_ai.schemas.feature import FeatureDomain
from keiba_ai.schemas.prediction import PredictionBundle


class CriticAgent:
    def analyze(self, bundle: PredictionBundle) -> list[CriticFinding]:
        findings: list[CriticFinding] = []
        similar_count = len(bundle.similar_races)
        if similar_count < 3:
            findings.append(
                CriticFinding(
                    severity="medium",
                    finding_type="similar_race_sample_small",
                    message="類似レース件数が少なく、類推の再現性が弱い。",
                    evidence_ids=[],
                    suggested_action="類似検索の閾値と特徴量を確認する。",
                )
            )
        if any("same_name_sample_too_small" in output.warnings for output in bundle.expert_outputs if output.expert_name == "historical_trend"):
            findings.append(
                CriticFinding(
                    severity="medium",
                    finding_type="named_race_sample_small",
                    message="同一レース名の傾向が少数例に依存している。",
                    evidence_ids=[],
                    suggested_action="同条件一般傾向と分けて解釈する。",
                )
            )
        if not bundle.final_win_probabilities:
            findings.append(
                CriticFinding(
                    severity="high",
                    finding_type="empty_probability_output",
                    message="最終勝率が生成されておらず、予測結果を解釈できない。",
                    evidence_ids=[],
                    suggested_action="対象レースの entries / snapshot 構築と expert 出力を確認する。",
                )
            )
            return findings
        top = bundle.final_win_probabilities[0]
        second = bundle.final_win_probabilities[1] if len(bundle.final_win_probabilities) > 1 else None
        if second and abs(top.probability - second.probability) < 0.03:
            findings.append(
                CriticFinding(
                    severity="medium",
                    finding_type="top_choice_unstable",
                    message="本命差が小さく、順位逆転に敏感。",
                    affected_horses=[top.horse_id, second.horse_id],
                    evidence_ids=[],
                    suggested_action="シナリオ別順位差を確認する。",
                )
            )
        market_deltas = [
            abs(item.fundamental_delta_calibrated or 0.0)
            for item in bundle.market_comparison.market_vs_fundamental
            if item.fundamental_delta_calibrated is not None
        ]
        if market_deltas and max(market_deltas) > 0.18:
            findings.append(
                CriticFinding(
                    severity="medium",
                    finding_type="market_model_divergence",
                    message="市場と独自モデルの乖離が大きい。",
                    evidence_ids=[],
                    suggested_action="市場あり/なしの両方を比較する。",
                )
            )
        large_calibration_delta = [
            item.horse_id
            for item in bundle.final_win_probabilities
            if any("calibration_delta_large" in warning for warning in item.warnings)
        ]
        if large_calibration_delta:
            findings.append(
                CriticFinding(
                    severity="medium",
                    finding_type="high_calibration_delta",
                    message="校正前後の差が大きい馬があり、温度校正への依存が強い。",
                    affected_horses=large_calibration_delta,
                    evidence_ids=[],
                    suggested_action="raw と calibrated の両方を確認する。",
                )
            )
        if bundle.uncertainty_summary.top_choice_instability is not None and bundle.uncertainty_summary.top_choice_instability > 0.0:
            findings.append(
                CriticFinding(
                    severity="medium",
                    finding_type="scenario_sensitive",
                    message="展開シナリオで本命が入れ替わる可能性がある。",
                    evidence_ids=[],
                    suggested_action="scenario_conditional_win_probabilities を確認する。",
                )
            )
        manifest_by_name = {item.feature_name: item for item in bundle.feature_manifest}
        no_market_features = bundle.metadata.get("integrator_feature_sets", {}).get("no_market", [])
        if any(
            feature_name in manifest_by_name and manifest_by_name[feature_name].domain == FeatureDomain.MARKET
            for feature_name in no_market_features
        ):
            findings.append(
                CriticFinding(
                    severity="high",
                    finding_type="no_market_domain_issue",
                    message="no-market feature set に market domain が混入している。",
                    evidence_ids=[],
                    suggested_action="FeatureManifest と no-market feature set を再確認する。",
                )
            )
        if any(
            audit.warning_if_calibration_worsens_metrics
            for audit in bundle.calibration_audit.values()
        ):
            findings.append(
                CriticFinding(
                    severity="medium",
                    finding_type="calibration_worsened",
                    message="校正後に一部指標が悪化している。",
                    evidence_ids=[],
                    suggested_action="raw probability も併記して評価する。",
                )
            )
        if bundle.uncertainty_summary.ood_score is not None and bundle.uncertainty_summary.ood_score > 0.6:
            findings.append(
                CriticFinding(
                    severity="high",
                    finding_type="ood_risk",
                    message="未知条件が大きく、通常の過去類推が弱い。",
                    evidence_ids=[],
                    suggested_action="対象条件のサンプルを追加するか縮退運用する。",
                )
            )
        if any("track_bias_unavailable" in output.warnings for output in bundle.expert_outputs):
            findings.append(
                CriticFinding(
                    severity="low",
                    finding_type="day_track_unavailable",
                    message="当日馬場の条件近接データが不足している。",
                    evidence_ids=[],
                    suggested_action="馬場観測なし前提で解釈する。",
                )
            )
        return findings

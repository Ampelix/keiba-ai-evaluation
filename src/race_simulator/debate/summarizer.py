from __future__ import annotations

from typing import Iterable

from .evidence import Evidence


def _top_desc(evidence: Evidence | None) -> str:
    if evidence is None:
        return "根拠なし"
    return evidence.description


def summarize_horse_claim(
    horse_name: str,
    claim_type: str,
    conclusion_label: str,
    strongest_supporting_evidence: Evidence | None,
    strongest_opposing_evidence: Evidence | None,
    required_scenario_for_claim: str | None,
) -> str:
    parts = [f"{horse_name}の{claim_type}は{conclusion_label}。"]
    if strongest_supporting_evidence is not None:
        parts.append(f"支持根拠: {_top_desc(strongest_supporting_evidence)}。")
    if strongest_opposing_evidence is not None:
        parts.append(f"反対根拠: {_top_desc(strongest_opposing_evidence)}。")
    if required_scenario_for_claim:
        parts.append(f"成立条件は{required_scenario_for_claim}に寄る。")
    return "".join(parts)


def summarize_horse_debate(
    horse_name: str,
    top3_strength: float,
    win_strength: float,
    longshot_strength: float,
    overbet_strength: float,
    conclusion_label: str,
    strongest_supporting_evidence: Evidence | None,
    strongest_opposing_evidence: Evidence | None,
    required_scenario_for_claim: str | None,
) -> str:
    if conclusion_label == "data_insufficient":
        return f"{horse_name}はデータ不足で能力評価を強く置きにくい。"

    if top3_strength >= 0.6:
        lead = "上位評価の根拠がある"
    elif win_strength >= 0.6:
        lead = "勝ち切りの根拠がある"
    elif longshot_strength >= 0.5:
        lead = "人気薄の浮上余地がある"
    elif overbet_strength >= 0.5:
        lead = "人気先行で危険"
    else:
        lead = "根拠が弱く、シナリオ依存"

    parts = [f"{horse_name}は{lead}。"]
    if strongest_supporting_evidence is not None:
        parts.append(f"支持根拠は{strongest_supporting_evidence.description}。")
    if strongest_opposing_evidence is not None:
        parts.append(f"反対根拠は{strongest_opposing_evidence.description}。")
    if required_scenario_for_claim:
        parts.append(f"成立には{required_scenario_for_claim}が必要。")
    return "".join(parts)


def summarize_race_debate(
    race_name: str,
    race_predictable_strength: float,
    race_chaotic_strength: float,
    race_should_skip_strength: float,
    unresolved_conflict_count: int,
    race_has_value_strength: float,
) -> str:
    if race_should_skip_strength >= 0.6:
        return f"{race_name}は見送り寄り。データ不足や不確実性が大きい。"
    if race_predictable_strength >= 0.6 and race_chaotic_strength < 0.4:
        if race_has_value_strength >= 0.45:
            return f"{race_name}は順当寄りだが、妙味がある。"
        return f"{race_name}は順当寄りで、上位評価を素直に取りやすい。"
    if race_chaotic_strength >= 0.6:
        return f"{race_name}は混戦寄りで、展開次第の比重が高い。"
    return f"{race_name}は判断が割れやすく、未解決の対立が{unresolved_conflict_count}件ある。"


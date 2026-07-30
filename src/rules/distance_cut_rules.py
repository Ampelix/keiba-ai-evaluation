from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def _num(value: object, default: float = np.nan) -> float:
    try:
        if value is None or pd.isna(value):
            return float(default)
        return float(value)
    except Exception:
        return float(default)


def _clip(value: float, lo: float, hi: float) -> float:
    if pd.isna(value):
        return np.nan
    return float(np.clip(value, lo, hi))


def required_stamina_for_popularity(popularity_rank: object) -> float:
    pop = _num(popularity_rank, np.nan)
    if not np.isfinite(pop):
        return 28.0
    if pop <= 3:
        return 36.0
    if pop <= 6:
        return 32.0
    return 28.0


@dataclass(frozen=True)
class DistanceCutDecision:
    distance_cut_flag: str
    distance_cut_reason: str
    distance_warning: str
    final_buy_decision_after_distance_filter: str


def classify_distance_cut(row: pd.Series) -> DistanceCutDecision:
    current_distance = _num(row.get("current_distance"), _num(row.get("distance"), np.nan))
    past_max_good_distance = _num(row.get("past_max_good_distance"), np.nan)
    past_max_distance = _num(row.get("past_max_distance"), np.nan)
    stamina_score = _num(row.get("stamina_score"), np.nan)
    risk_score = _num(row.get("distance_risk_score"), np.nan)
    retention = _num(row.get("distance_retention_rate"), np.nan)
    projected = _num(row.get("projected_distance_rating"), np.nan)
    pop = _num(row.get("popularity_rank"), np.nan)
    market_overvaluation = _num(row.get("market_overvaluation_score"), np.nan)
    ext_avg_finish = _num(row.get("distance_extension_avg_finish"), np.nan)
    ext_avg_score_change = _num(row.get("distance_extension_avg_score_change"), np.nan)
    last_run_finish = _num(row.get("last_run_finish"), np.nan)
    warnings: list[str] = []
    reasons: list[str] = []
    flag = "keep"
    original_buy = str(row.get("buy_decision", row.get("recommendation", "買い")))
    final_buy = original_buy

    warning_text = str(row.get("distance_warning", "")).strip()
    if warning_text:
        warnings.append(warning_text)

    if np.isfinite(current_distance) and np.isfinite(past_max_good_distance):
        gap = current_distance - past_max_good_distance
    elif np.isfinite(current_distance) and np.isfinite(past_max_distance):
        gap = current_distance - past_max_distance
    else:
        gap = np.nan

    required = required_stamina_for_popularity(pop)
    if np.isfinite(current_distance):
        if current_distance >= 3000:
            required += 4.0
        elif current_distance >= 2400:
            required += 2.0
        elif current_distance <= 1600:
            required -= 2.0
    if np.isfinite(stamina_score) and stamina_score < required:
        reasons.append(f"stamina {stamina_score:.1f} < required {required:.1f}")
    if np.isfinite(retention):
        reasons.append(f"retention {retention:.2f}")
    if np.isfinite(projected):
        reasons.append(f"projected {projected:.1f}")
    if np.isfinite(gap):
        reasons.append(f"gap {gap:.0f}m")
    if np.isfinite(market_overvaluation):
        reasons.append(f"overval {market_overvaluation:.2f}")

    strong_longshot_short_distance = (
        np.isfinite(current_distance)
        and np.isfinite(past_max_good_distance)
        and current_distance >= 2200
        and past_max_good_distance <= 1600
        and np.isfinite(stamina_score)
        and stamina_score < 70.0
    )

    popular = np.isfinite(pop) and pop <= 6
    top_popular = np.isfinite(pop) and pop <= 3
    weak_retention = np.isfinite(retention) and retention < 0.55
    weak_projected = np.isfinite(projected) and projected < 55.0
    long_gap = np.isfinite(gap) and gap >= 400
    severe_gap = np.isfinite(gap) and gap >= 600
    fade_signal = (
        np.isfinite(ext_avg_finish) and ext_avg_finish >= 5.5
    ) or (
        np.isfinite(ext_avg_score_change) and ext_avg_score_change <= -5.0
    ) or (
        np.isfinite(last_run_finish) and last_run_finish >= 6.0 and long_gap
    )

    if top_popular and strong_longshot_short_distance and weak_retention and (weak_projected or severe_gap):
        flag = "axis_cut"
        reasons.insert(0, "人気上位だが距離再現性の裏付けが薄い")
    elif fade_signal and (weak_retention or weak_projected):
        flag = "axis_cut"
        reasons.insert(0, "距離延長で失速しやすい")
    elif top_popular and (weak_retention or weak_projected) and long_gap:
        flag = "axis_cut"
        reasons.insert(0, "本命だが距離延長裏付けが薄い")
    elif popular and (weak_retention or weak_projected) and long_gap:
        flag = "win_cut"
        reasons.insert(0, "距離不安で頭は危険")
    elif (not top_popular) and popular and np.isfinite(market_overvaluation) and market_overvaluation >= 0.45 and weak_projected:
        flag = "value_cut"
        reasons.insert(0, "人気先行で妙味が薄い")
    elif np.isfinite(risk_score) and risk_score >= 66.0 and top_popular:
        flag = "axis_cut"
        reasons.insert(0, "距離リスクが高く軸に不向き")
    elif np.isfinite(risk_score) and risk_score >= 78.0:
        flag = "full_cut"
        reasons.insert(0, "距離リスクが高すぎる")
    elif np.isfinite(risk_score) and risk_score >= 60.0 and popular:
        flag = "value_cut"
        reasons.insert(0, "人気なら嫌うが相手なら残す")
    else:
        flag = "keep"
        if not reasons:
            reasons.append("距離適性は許容範囲")

    if flag in {"full_cut", "axis_cut", "win_cut"}:
        final_buy = "見送り"
    elif flag == "value_cut" and original_buy == "買い":
        final_buy = "条件付き買い"
    else:
        final_buy = original_buy

    reason_text = " / ".join([r for r in reasons if r])
    warning_text = " / ".join([w for w in warnings if w]) if warnings else ""
    return DistanceCutDecision(
        distance_cut_flag=flag,
        distance_cut_reason=reason_text,
        distance_warning=warning_text,
        final_buy_decision_after_distance_filter=final_buy,
    )


def apply_distance_cut_rules(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    if out.empty:
        for col in [
            "distance_cut_flag",
            "distance_cut_reason",
            "distance_warning",
            "final_buy_decision_after_distance_filter",
        ]:
            out[col] = pd.Series(dtype=object)
        return out

    decisions = [classify_distance_cut(row) for _, row in out.iterrows()]
    out["distance_cut_flag"] = [d.distance_cut_flag for d in decisions]
    out["distance_cut_reason"] = [d.distance_cut_reason for d in decisions]
    out["distance_warning"] = [d.distance_warning for d in decisions]
    out["final_buy_decision_after_distance_filter"] = [d.final_buy_decision_after_distance_filter for d in decisions]
    return out

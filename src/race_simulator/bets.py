from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations, permutations
import re
from typing import Iterable

import numpy as np
import pandas as pd


VENUE_MAP = {
    "01": "札幌",
    "02": "函館",
    "03": "福島",
    "04": "新潟",
    "05": "東京",
    "06": "中山",
    "07": "中京",
    "08": "京都",
    "09": "阪神",
    "10": "小倉",
}


@dataclass
class BetTicketSet:
    bet_type: str
    title: str
    tickets: list[str]
    ticket_count: int
    confidence_score: float
    rationale: str


@dataclass
class RaceBetPlan:
    race_id: str
    race_date: str
    race_label: str
    race_type: str
    recommendation: str
    buy_decision: str
    buy_reason: str
    focus_horses: list[str] = field(default_factory=list)
    hole_horses: list[str] = field(default_factory=list)
    ticket_sets: list[BetTicketSet] = field(default_factory=list)
    scenario_sets: list[BetTicketSet] = field(default_factory=list)
    hedge_sets: list[BetTicketSet] = field(default_factory=list)
    score_suppress_sets: list[BetTicketSet] = field(default_factory=list)


def race_label(race_id: str, race_date: str | None = None, race_name: str | None = None) -> str:
    race_id = str(race_id or "")
    venue_code = race_id[4:6] if len(race_id) >= 6 else ""
    race_no = race_id[-2:] if len(race_id) >= 2 else ""
    venue = VENUE_MAP.get(venue_code, f"場{venue_code}" if venue_code else "場?")
    date_part = f"{race_date} " if race_date else ""
    name_part = f" {race_name}" if race_name else ""
    return f"{date_part}{venue}{race_no}R{name_part}".strip()


def _to_number(value: object, default: float = np.nan) -> float:
    try:
        if value is None or pd.isna(value):
            return float(default)
        return float(value)
    except Exception:
        return float(default)


def _safe_text(value: object, default: str = "") -> str:
    if value is None or pd.isna(value):
        return default
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return default
    return text


def _horse_no(row: pd.Series) -> str:
    value = row.get("horse_no")
    if pd.notna(value) and str(value).strip():
        return str(value).strip()
    return ""


def _horse_label(row: pd.Series) -> str:
    horse_no = _horse_no(row)
    horse_name = str(row.get("horse_name") or "").strip()
    if horse_no and horse_name:
        return f"{horse_no}:{horse_name}"
    return horse_no or horse_name


def _cluster_key(row: pd.Series) -> str:
    for col in ("cluster_id", "cluster_label"):
        value = row.get(col)
        if pd.notna(value):
            text = str(value).strip()
            if text:
                return f"{col}:{text}"
    return ""


def _cluster_bonus(row: pd.Series, race_type: str = "", recommendation: str = "") -> float:
    label = _safe_text(row.get("cluster_label"))
    cluster_probability = _to_number(row.get("cluster_probability"), np.nan)
    cluster_top3_rate = _to_number(row.get("cluster_top3_rate"), np.nan)
    cluster_win_rate = _to_number(row.get("cluster_win_rate"), np.nan)
    bonus = 0.0
    if np.isfinite(cluster_top3_rate):
        bonus += 0.10 * float(np.clip(cluster_top3_rate, 0.0, 1.0))
    if np.isfinite(cluster_win_rate):
        bonus += 0.05 * float(np.clip(cluster_win_rate, 0.0, 1.0))
    if np.isfinite(cluster_probability):
        bonus += 0.08 * float(np.clip(cluster_probability - 0.5, -0.5, 0.5))
    if "本命" in label:
        bonus += 0.06
    elif "相手" in label:
        bonus += 0.04
    elif "穴" in label and (race_type in {"穴期待型", "混戦型"} or recommendation in {"少額・穴狙い"}):
        bonus += 0.06
    elif "危険" in label:
        bonus -= 0.10
    return float(np.clip(bonus, -0.15, 0.20))


def _cluster_diversity_bonus(rows: Iterable[pd.Series]) -> float:
    keys = [_cluster_key(row) for row in rows]
    keys = [key for key in keys if key]
    if len(keys) < 2:
        return 0.0
    distinct = len(set(keys))
    if distinct <= 1:
        return 0.0
    return float(np.clip((distinct - 1) / max(len(keys) - 1, 1), 0.0, 1.0))


def _select_diverse_candidates(detail: pd.DataFrame, count: int) -> pd.DataFrame:
    if detail.empty or count <= 0:
        return detail.head(0).copy()
    ordered = detail.sort_values(["bet_score", "model_rank"], ascending=[False, True]).copy()
    if "cluster_id" not in ordered.columns and "cluster_label" not in ordered.columns:
        return ordered.head(count).copy()

    chosen_indices: list[int] = []
    seen_keys: set[str] = set()
    for idx, row in ordered.iterrows():
        key = _cluster_key(row)
        if key and key in seen_keys:
            continue
        chosen_indices.append(idx)
        if key:
            seen_keys.add(key)
        if len(chosen_indices) >= count:
            break

    if len(chosen_indices) < count:
        for idx in ordered.index:
            if idx in chosen_indices:
                continue
            chosen_indices.append(idx)
            if len(chosen_indices) >= count:
                break

    return ordered.loc[chosen_indices].copy().reset_index(drop=True)


def _normalize_horse_ref(value: object) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    match = re.match(r"^\s*(\d+)", text)
    if match:
        return match.group(1)
    return text


def ticket_horse_numbers(ticket: object) -> str:
    text = str(ticket or "").strip()
    if not text:
        return ""
    numbers = re.findall(r"\d+", text)
    return "-".join(numbers)


def _candidate_score(row: pd.Series, race_type: str = "", recommendation: str = "") -> float:
    model_rank = _to_number(row.get("model_rank"), 99.0)
    confidence = _to_number(row.get("confidence_score"), 0.0)
    win_rate = _to_number(row.get("win_rate"), 0.0)
    top3_rate = _to_number(row.get("top3_rate"), 0.0)
    top5_rate = _to_number(row.get("top5_rate"), 0.0)
    expected_rank = _to_number(row.get("expected_rank"), 20.0)
    strength_score = _to_number(row.get("strength_score"), np.nan)
    absolute_time_field_score = _to_number(row.get("absolute_time_field_score"), np.nan)
    combined_score = _to_number(row.get("combined_score"), np.nan)
    popularity = _to_number(row.get("popularity_rank"), np.nan)
    if not np.isfinite(popularity):
        popularity = _to_number(row.get("popularity"), np.nan)
    odds = _to_number(row.get("odds_numeric"), np.nan)
    if not np.isfinite(odds):
        odds = _to_number(row.get("odds"), np.nan)
    rank_bonus = 1.0 / max(expected_rank, 1.0)
    rank_component = max(0.0, 1.0 - (model_rank - 1.0) / 10.0)
    strength_component = 0.0
    if np.isfinite(combined_score):
        strength_component = np.clip((combined_score - 40.0) / 30.0, 0.0, 1.0)
    elif np.isfinite(strength_score) and np.isfinite(absolute_time_field_score):
        strength_component = np.clip(((strength_score / 100.0) * 0.65 + (absolute_time_field_score / 100.0) * 0.35), 0.0, 1.0)
    elif np.isfinite(strength_score):
        strength_component = np.clip(strength_score / 100.0, 0.0, 1.0)
    cluster_component = _cluster_bonus(row, race_type=race_type, recommendation=recommendation)
    score = (
        0.24 * confidence
        + 0.20 * win_rate
        + 0.19 * top3_rate
        + 0.08 * top5_rate
        + 0.08 * rank_bonus
        + 0.05 * rank_component
        + 0.16 * strength_component
        + 0.08 * cluster_component
    )
    race_type = str(race_type or "")
    recommendation = str(recommendation or "")
    if race_type in {"穴期待型", "混戦型"} or recommendation in {"少額・穴狙い"}:
        longshot_component = 0.0
        if np.isfinite(popularity):
            longshot_component = max(0.0, min(1.0, (popularity - 3.0) / 8.0))
        elif np.isfinite(odds):
            longshot_component = max(0.0, min(1.0, (odds - 8.0) / 20.0))
        mid_rank_component = max(0.0, 1.0 - abs(model_rank - 5.0) / 5.0)
        score += np.clip(0.18 * longshot_component + 0.12 * mid_rank_component, 0.0, 0.28)
    elif race_type in {"軸信頼型", "順当型"}:
        if np.isfinite(popularity):
            score -= 0.05 * max(0.0, min(1.0, (popularity - 1.0) / 8.0))
    return float(np.clip(score, 0.0, 1.0))


def _pair_score(a: pd.Series, b: pd.Series) -> float:
    top3 = min(_to_number(a.get("top3_rate"), 0.0), _to_number(b.get("top3_rate"), 0.0))
    win = min(_to_number(a.get("win_rate"), 0.0) + _to_number(b.get("win_rate"), 0.0), 1.0)
    confidence = min(_to_number(a.get("confidence_score"), 0.0), _to_number(b.get("confidence_score"), 0.0))
    closeness = 1.0 - min(abs(_to_number(a.get("model_rank"), 99.0) - _to_number(b.get("model_rank"), 99.0)) / 6.0, 1.0)
    combined = min(_to_number(a.get("combined_score"), np.nan), _to_number(b.get("combined_score"), np.nan))
    strength_bonus = np.clip((combined - 45.0) / 25.0, 0.0, 1.0) if np.isfinite(combined) else 0.0
    cluster_bonus = _cluster_diversity_bonus([a, b])
    return float(np.clip(0.34 * top3 + 0.22 * win + 0.16 * confidence + 0.10 * closeness + 0.14 * strength_bonus + 0.04 * cluster_bonus, 0.0, 1.0))


def _triple_score(rows: list[pd.Series]) -> float:
    top3 = min(_to_number(r.get("top3_rate"), 0.0) for r in rows)
    win = sum(_to_number(r.get("win_rate"), 0.0) for r in rows) / max(len(rows), 1)
    confidence = sum(_to_number(r.get("confidence_score"), 0.0) for r in rows) / max(len(rows), 1)
    combined = sum(_to_number(r.get("combined_score"), 50.0) for r in rows) / max(len(rows), 1)
    rank_span = max(_to_number(r.get("model_rank"), 99.0) for r in rows) - min(_to_number(r.get("model_rank"), 99.0) for r in rows)
    compact = 1.0 - min(rank_span / 8.0, 1.0)
    strength_bonus = np.clip((combined - 45.0) / 25.0, 0.0, 1.0)
    cluster_bonus = _cluster_diversity_bonus(rows)
    return float(np.clip(0.36 * top3 + 0.18 * win + 0.17 * confidence + 0.11 * compact + 0.12 * strength_bonus + 0.06 * cluster_bonus, 0.0, 1.0))


def _take_candidates(detail: pd.DataFrame, count: int) -> pd.DataFrame:
    cols = [c for c in ["combined_score", "strength_score", "absolute_time_field_score", "model_rank", "confidence_score", "win_rate", "top3_rate", "top5_rate", "expected_rank"] if c in detail.columns]
    sort_cols = []
    if "combined_score" in cols:
        sort_cols += ["combined_score"]
    elif "strength_score" in cols:
        sort_cols += ["strength_score"]
    elif "absolute_time_field_score" in cols:
        sort_cols += ["absolute_time_field_score"]
    if "confidence_score" in cols:
        sort_cols += ["confidence_score"]
    if "win_rate" in cols:
        sort_cols += ["win_rate"]
    if "model_rank" in cols:
        sort_cols += ["model_rank"]
    if not sort_cols:
        sort_cols = [detail.columns[0]]
    ascending = [False] * len(sort_cols)
    if "model_rank" in sort_cols:
        ascending[sort_cols.index("model_rank")] = True
    out = detail.sort_values(sort_cols, ascending=ascending).head(count).copy()
    return out


def _race_profile(race_type: str, recommendation: str, race_conf: float, chaos: float, skip: float) -> dict[str, int | bool]:
    race_type = str(race_type or "")
    recommendation = str(recommendation or "")
    profile: dict[str, int | bool] = {
        "candidate_limit": 8,
        "focus_n": 3,
        "tansho_n": 2,
        "pair_limit": 3,
        "wide_limit": 3,
        "trio_limit": 3,
        "trio_tickets": 4,
        "sanrentan_followers": 3,
        "force_upset": False,
    }
    if race_type == "軸信頼型":
        profile.update(candidate_limit=5, focus_n=3, tansho_n=2, pair_limit=2, wide_limit=2, trio_limit=3, trio_tickets=1, sanrentan_followers=2)
    elif race_type == "順当型":
        profile.update(candidate_limit=6, focus_n=3, tansho_n=2, pair_limit=3, wide_limit=3, trio_limit=4, trio_tickets=3, sanrentan_followers=3)
    elif race_type in {"穴期待型", "混戦型"} or recommendation in {"少額・穴狙い"}:
        profile.update(candidate_limit=10, focus_n=4, tansho_n=3, pair_limit=5, wide_limit=5, trio_limit=6, trio_tickets=8, sanrentan_followers=4, force_upset=True)
    elif race_type == "判断不能型" or recommendation in {"見送り", "原則見送り"} or skip >= 0.72:
        profile.update(candidate_limit=5, focus_n=2, tansho_n=1, pair_limit=1, wide_limit=1, trio_limit=2, trio_tickets=0, sanrentan_followers=1)
    elif race_conf >= 0.70 and chaos < 0.35:
        profile.update(candidate_limit=6, focus_n=3, tansho_n=2, pair_limit=2, wide_limit=2, trio_limit=3, trio_tickets=2, sanrentan_followers=2)
    return profile


def _ticket_strings(horses: Iterable[str], separator: str = "-") -> list[str]:
    horses = [str(h).strip() for h in horses if str(h).strip()]
    if len(horses) < 2:
        return []
    return [separator.join(combo) for combo in combinations(horses, 2)] if len(horses) == 2 else [separator.join(combo) for combo in combinations(horses, 2)]


def _format_exact_order(root: str, followers: list[str]) -> list[str]:
    tickets: list[str] = []
    for second, third in permutations(followers, 2):
        if second == third:
            continue
        tickets.append(f"{root}→{second}→{third}")
    return tickets


def _build_ticket_set(
    bet_type: str,
    title: str,
    tickets: list[str],
    confidence_score: float,
    rationale: str,
) -> BetTicketSet:
    return BetTicketSet(
        bet_type=bet_type,
        title=title,
        tickets=tickets,
        ticket_count=len(tickets),
        confidence_score=float(np.clip(confidence_score, 0.0, 1.0)),
        rationale=rationale,
    )


def _ticket_recommendation_weight(race_type: str, bet_type: str) -> float:
    race_type = str(race_type or "")
    bet_type = str(bet_type or "")
    table = {
        "軸信頼型": {"単勝": 1.00, "馬連": 0.95, "ワイド": 0.75, "3連複": 0.60, "3連単": 0.45},
        "順当型": {"単勝": 0.95, "馬連": 1.00, "ワイド": 0.85, "3連複": 0.75, "3連単": 0.60},
        "穴期待型": {"単勝": 0.55, "馬連": 0.70, "ワイド": 0.85, "3連複": 1.20, "3連単": 0.90},
        "混戦型": {"単勝": 0.55, "馬連": 0.80, "ワイド": 1.05, "3連複": 1.00, "3連単": 0.75},
        "判断不能型": {"単勝": 0.20, "馬連": 0.20, "ワイド": 0.25, "3連複": 0.25, "3連単": 0.20},
    }
    return table.get(race_type, {"単勝": 0.80, "馬連": 0.80, "ワイド": 0.80, "3連複": 0.80, "3連単": 0.70}).get(bet_type, 0.75)


def _recommendation_score(race_type: str, bet_type: str, base_score: float) -> float:
    return float(np.clip(base_score * _ticket_recommendation_weight(race_type, bet_type), 0.0, 1.0))


def _scenario_title_from_label(label: str) -> str:
    mapping = {
        "inside_bias": "内枠ならワンチャン",
        "outside_bias": "外枠なら一発",
        "slow_front_survival": "前残りなら押さえ",
        "high_pace_front_collapse": "前崩れなら穴",
        "turbulence": "混戦なら押さえ",
        "accident": "波乱なら押さえ",
        "unknown_due_to_missing_data": "データ不足なら様子見",
    }
    return mapping.get(str(label or ""), str(label or "シナリオ押さえ"))


def _cluster_rationale(row: pd.Series) -> str:
    label = _safe_text(row.get("cluster_label"))
    if not label:
        return ""
    pieces = [label]
    cluster_probability = _to_number(row.get("cluster_probability"), np.nan)
    cluster_top3 = _to_number(row.get("cluster_top3_rate"), np.nan)
    if np.isfinite(cluster_probability):
        pieces.append(f"クラスタ確率{cluster_probability:.2f}")
    if np.isfinite(cluster_top3):
        pieces.append(f"クラスタ3着内率{cluster_top3:.1%}")
    return " / ".join(pieces)


def _build_scenario_sets(
    detail: pd.DataFrame,
    summary_row: pd.Series,
    focus_horses: list[str],
    hole_horses: list[str],
    race_type: str,
) -> list[BetTicketSet]:
    if detail.empty:
        return []

    field_size = int(len(detail))
    inner_cutoff = 2 if field_size <= 10 else 3
    outer_cutoff = max(field_size - inner_cutoff + 1, inner_cutoff + 1)
    race_predictable = _to_number(summary_row.get("race_predictable_claim_strength"), 0.0)
    race_chaotic = _to_number(summary_row.get("race_chaotic_claim_strength"), 0.0)
    front_survival = _to_number(summary_row.get("front_survival_claim_strength"), 0.0)
    front_collapse = _to_number(summary_row.get("front_collapse_claim_strength"), 0.0)

    focus_set = set(_normalize_horse_ref(x) for x in focus_horses if x)
    hole_set = set(_normalize_horse_ref(x) for x in hole_horses if x)

    candidates = detail.copy()
    if "bet_score" not in candidates.columns:
        candidates["bet_score"] = candidates.apply(lambda row: _candidate_score(row, race_type=race_type, recommendation=str(summary_row.get("recommendation", ""))), axis=1)
    if "frame_no" in candidates.columns:
        candidates["frame_no_num"] = pd.to_numeric(candidates["frame_no"], errors="coerce")
    else:
        candidates["frame_no_num"] = np.nan
    if "conclusion_label" in candidates.columns:
        candidates["_conclusion_label"] = candidates["conclusion_label"].fillna("").astype(str).str.strip()
    else:
        candidates["_conclusion_label"] = ""
    if "required_scenario_for_claim" in candidates.columns:
        candidates["_required_scenario_for_claim"] = candidates["required_scenario_for_claim"].fillna("").astype(str).str.strip()
    else:
        candidates["_required_scenario_for_claim"] = ""
    has_debate_signals = bool(
        candidates["_conclusion_label"].ne("").any() or candidates["_required_scenario_for_claim"].ne("").any()
    )

    scenario_pool: dict[str, list[tuple[float, str, str, str]]] = {}
    for _, row in candidates.sort_values(["bet_score", "model_rank"], ascending=[False, True]).iterrows():
        horse_no = _horse_no(row)
        if not horse_no or _normalize_horse_ref(horse_no) in focus_set or _normalize_horse_ref(horse_no) in hole_set:
            continue
        frame_no = _to_number(row.get("frame_no_num"), np.nan)
        conclusion_label = str(row.get("_conclusion_label", "")).strip()
        required_scenario = str(row.get("_required_scenario_for_claim", "")).strip()
        label: str | None = None
        if has_debate_signals and conclusion_label not in {"weakly_supported", "scenario_dependent"} and not required_scenario:
            continue
        if np.isfinite(frame_no) and frame_no <= inner_cutoff:
            label = "inside_bias"
        elif np.isfinite(frame_no) and frame_no >= outer_cutoff:
            label = "outside_bias"
        elif race_chaotic >= max(race_predictable, 0.4):
            label = "turbulence"
        elif front_survival > front_collapse + 0.08:
            label = "slow_front_survival"
        elif front_collapse > front_survival + 0.08:
            label = "high_pace_front_collapse"
        if not label:
            continue
        title = _scenario_title_from_label(label)
        top3_rate = _to_number(row.get("top3_rate"), 0.0)
        top5_rate = _to_number(row.get("top5_rate"), 0.0)
        win_rate = _to_number(row.get("win_rate"), 0.0)
        expected_rank = _to_number(row.get("expected_rank"), 20.0)
        model_rank = _to_number(row.get("model_rank"), 99.0)
        scenario_fit = 0.0
        if label == "inside_bias":
            scenario_fit = np.clip(1.0 - max(frame_no - 1.0, 0.0) / 4.0, 0.0, 1.0) if np.isfinite(frame_no) else 0.0
        elif label == "outside_bias":
            scenario_fit = np.clip(1.0 - max(outer_cutoff - frame_no, 0.0) / 4.0, 0.0, 1.0) if np.isfinite(frame_no) else 0.0
        elif label == "slow_front_survival":
            scenario_fit = np.clip(front_survival - front_collapse + 0.5, 0.0, 1.0)
        elif label == "high_pace_front_collapse":
            scenario_fit = np.clip(front_collapse - front_survival + 0.5, 0.0, 1.0)
        elif label == "turbulence":
            scenario_fit = np.clip(race_chaotic - race_predictable + 0.5, 0.0, 1.0)
        status_bonus = 0.10 if conclusion_label == "scenario_dependent" else 0.06
        place_score = float(
            np.clip(
                0.42 * top3_rate
                + 0.24 * top5_rate
                + 0.12 * _to_number(row.get("confidence_score"), 0.0)
                + 0.10 * np.clip(1.0 - max(expected_rank - 1.0, 0.0) / 10.0, 0.0, 1.0)
                + 0.08 * np.clip(1.0 - model_rank / 10.0, 0.0, 1.0)
                + 0.12 * scenario_fit
                + status_bonus
                - 0.06 * win_rate,
                0.0,
                1.0,
            )
        )
        scenario_pool.setdefault(label, []).append(
            (
                place_score,
                horse_no,
                str(row.get("horse_name", "")),
                f"{conclusion_label or 'scenario'} / {required_scenario or 'no_required_scenario'}",
            )
        )

    chosen: list[BetTicketSet] = []
    for label, rows in scenario_pool.items():
        title = _scenario_title_from_label(label)
        rows.sort(key=lambda x: x[0], reverse=True)
        tickets = [horse_no for _, horse_no, _, _ in rows[:3]]
        if not tickets:
            continue
        reason = f"{title}の3着候補"
        names = [horse_name for _, _, horse_name, _ in rows[:3] if horse_name]
        if names:
            reason += f" ({', '.join(names)})"
        chosen.append(
            _build_ticket_set(
                "シナリオ押さえ",
                title,
                tickets,
                _recommendation_score(race_type, "ワイド", rows[0][0]),
                reason,
            )
        )
    return chosen


def _build_hedge_sets(
    detail: pd.DataFrame,
    summary_row: pd.Series,
    focus_horses: list[str],
    hole_horses: list[str],
    race_type: str,
    excluded_horses: set[str] | None = None,
) -> list[BetTicketSet]:
    if detail.empty:
        return []

    race_predictable = _to_number(summary_row.get("race_predictable_claim_strength"), 0.0)
    race_chaotic = _to_number(summary_row.get("race_chaotic_claim_strength"), 0.0)
    front_survival = _to_number(summary_row.get("front_survival_claim_strength"), 0.0)
    front_collapse = _to_number(summary_row.get("front_collapse_claim_strength"), 0.0)

    focus_set = set(_normalize_horse_ref(x) for x in focus_horses if x)
    hole_set = set(_normalize_horse_ref(x) for x in hole_horses if x)
    excluded_set = set(_normalize_horse_ref(x) for x in (excluded_horses or set()) if x)

    candidates = detail.copy()
    if "bet_score" not in candidates.columns:
        candidates["bet_score"] = candidates.apply(
            lambda row: _candidate_score(row, race_type=race_type, recommendation=str(summary_row.get("recommendation", ""))),
            axis=1,
        )
    if "frame_no" in candidates.columns:
        candidates["frame_no_num"] = pd.to_numeric(candidates["frame_no"], errors="coerce")
    else:
        candidates["frame_no_num"] = np.nan

    hedge_pool: list[tuple[float, str, str, str, str]] = []
    for _, row in candidates.sort_values(["bet_score", "model_rank"], ascending=[False, True]).iterrows():
        horse_no = _horse_no(row)
        horse_ref = _normalize_horse_ref(horse_no)
        if not horse_no or horse_ref in focus_set or horse_ref in hole_set or horse_ref in excluded_set:
            continue
        horse_name = str(row.get("horse_name", "")).strip()
        frame_no = _to_number(row.get("frame_no_num"), np.nan)
        strength_score = _to_number(row.get("strength_score"), np.nan)
        absolute_time_field_score = _to_number(row.get("absolute_time_field_score"), np.nan)
        combined_score = _to_number(row.get("combined_score"), np.nan)
        confidence = _to_number(row.get("confidence_score"), 0.0)
        top3_rate = _to_number(row.get("top3_rate"), 0.0)
        top5_rate = _to_number(row.get("top5_rate"), 0.0)
        win_rate = _to_number(row.get("win_rate"), 0.0)
        model_rank = _to_number(row.get("model_rank"), 99.0)
        rank_bonus = 1.0 / max(model_rank, 1.0)
        strength_component = 0.0
        if np.isfinite(combined_score):
            strength_component = np.clip((combined_score - 40.0) / 30.0, 0.0, 1.0)
        elif np.isfinite(strength_score) and np.isfinite(absolute_time_field_score):
            strength_component = np.clip(((strength_score / 100.0) * 0.65 + (absolute_time_field_score / 100.0) * 0.35), 0.0, 1.0)
        elif np.isfinite(strength_score):
            strength_component = np.clip(strength_score / 100.0, 0.0, 1.0)

        scenario_hint = ""
        scenario_bonus = 0.0
        if np.isfinite(frame_no) and frame_no <= 2 and race_predictable >= race_chaotic:
            scenario_hint = "内枠なら押さえ"
            scenario_bonus = 0.12
        elif np.isfinite(frame_no) and frame_no >= 7 and race_chaotic >= race_predictable:
            scenario_hint = "外枠なら押さえ"
            scenario_bonus = 0.12
        elif front_survival > front_collapse + 0.05:
            scenario_hint = "前残りなら押さえ"
            scenario_bonus = 0.10
        elif front_collapse > front_survival + 0.05:
            scenario_hint = "前崩れなら穴"
            scenario_bonus = 0.10
        elif race_chaotic >= 0.55:
            scenario_hint = "混戦なら押さえ"
            scenario_bonus = 0.08

        overlap_penalty = 0.0
        if horse_no in focus_set:
            overlap_penalty += 0.10
        if horse_no in hole_set:
            overlap_penalty += 0.05

        hedge_score = float(
            np.clip(
                0.24 * confidence
                + 0.22 * top3_rate
                + 0.14 * top5_rate
                + 0.12 * win_rate
                + 0.12 * strength_component
                + 0.08 * rank_bonus
                + 0.08 * np.clip(1.0 - max(model_rank - 1.0, 0.0) / 10.0, 0.0, 1.0)
                + scenario_bonus
                - overlap_penalty,
                0.0,
                1.0,
            )
        )

        hedge_pool.append(
            (
                hedge_score,
                horse_no,
                horse_name,
                scenario_hint,
                str(row.get("bet_score", "")),
            )
        )

    hedge_pool.sort(key=lambda x: x[0], reverse=True)
    chosen: list[BetTicketSet] = []
    for idx, (score, horse_no, horse_name, scenario_hint, _) in enumerate(hedge_pool[:8], start=1):
        title = f"優先{idx}"
        reason = "広めに押さえる保険候補"
        if scenario_hint:
            reason = f"{scenario_hint}として拾える保険候補"
        if horse_name:
            reason += f" ({horse_name})"
        chosen.append(
            _build_ticket_set(
                "広めの抑え",
                title,
                [horse_no],
                _recommendation_score(race_type, "ワイド", score),
                reason,
            )
        )
    return chosen


def _extract_ticket_horses(ticket_sets: list[BetTicketSet]) -> set[str]:
    horses: set[str] = set()
    for ticket_set in ticket_sets:
        for ticket in ticket_set.tickets:
            for token in re.findall(r"\d+", str(ticket)):
                horses.add(str(token))
    return horses


def _build_score_suppress_sets(
    detail: pd.DataFrame,
    focus_horses: list[str],
    hole_horses: list[str],
    excluded_horses: set[str] | None = None,
    race_type: str = "",
) -> list[BetTicketSet]:
    if detail.empty:
        return []

    focus_set = set(_normalize_horse_ref(x) for x in focus_horses if x)
    hole_set = set(_normalize_horse_ref(x) for x in hole_horses if x)
    excluded_set = set(_normalize_horse_ref(x) for x in (excluded_horses or set()) if x)

    candidates = detail.copy()
    if "combined_score" in candidates.columns:
        candidates["combined_score_num"] = pd.to_numeric(candidates["combined_score"], errors="coerce")
    else:
        candidates["combined_score_num"] = np.nan
    if "model_rank" in candidates.columns:
        candidates["model_rank_num"] = pd.to_numeric(candidates["model_rank"], errors="coerce")
    else:
        candidates["model_rank_num"] = np.nan

    suppress_pool: list[tuple[float, str, str, str]] = []
    for _, row in candidates.sort_values(["combined_score_num", "model_rank_num"], ascending=[False, True]).iterrows():
        horse_no = _horse_no(row)
        horse_ref = _normalize_horse_ref(horse_no)
        if not horse_no or horse_ref in focus_set or horse_ref in hole_set or horse_ref in excluded_set:
            continue
        combined_score = _to_number(row.get("combined_score_num"), np.nan)
        if not np.isfinite(combined_score):
            continue
        model_rank = _to_number(row.get("model_rank_num"), 99.0)
        confidence = _to_number(row.get("confidence_score"), 0.0)
        top3_rate = _to_number(row.get("top3_rate"), 0.0)
        top5_rate = _to_number(row.get("top5_rate"), 0.0)
        expected_rank = _to_number(row.get("expected_rank"), 20.0)
        suppress_score = float(
            np.clip(
                0.34 * np.clip((combined_score - 40.0) / 30.0, 0.0, 1.0)
                + 0.22 * top3_rate
                + 0.18 * top5_rate
                + 0.12 * confidence
                + 0.08 * np.clip(1.0 - max(expected_rank - 1.0, 0.0) / 10.0, 0.0, 1.0)
                + 0.06 * np.clip(1.0 - model_rank / 10.0, 0.0, 1.0),
                0.0,
                1.0,
            )
        )
        suppress_pool.append(
            (
                suppress_score,
                horse_no,
                str(row.get("horse_name", "")),
                f"combined_score={combined_score:.1f} / model_rank={int(model_rank) if np.isfinite(model_rank) else '?'}",
            )
        )

    suppress_pool.sort(key=lambda x: x[0], reverse=True)
    chosen: list[BetTicketSet] = []
    for idx, (score, horse_no, horse_name, reason_hint) in enumerate(suppress_pool[:4], start=1):
        reason = f"合成スコア上位だが本線から外れた押さえ候補 ({reason_hint})"
        if horse_name:
            reason += f" ({horse_name})"
        chosen.append(
            _build_ticket_set(
                "スコア抑え",
                f"優先{idx}",
                [horse_no],
                _recommendation_score(race_type, "ワイド", score),
                reason,
            )
        )
    return chosen


def build_bet_plan(summary_row: pd.Series, detail: pd.DataFrame) -> RaceBetPlan:
    full_detail = detail.copy()
    detail = detail.copy()
    for col in [
        "model_rank",
        "confidence_score",
        "win_rate",
        "top3_rate",
        "top5_rate",
        "expected_rank",
        "rank_std",
        "base_model_rank",
        "strength_score",
        "absolute_time_field_score",
        "combined_score",
    ]:
        if col in detail.columns:
            detail[col] = pd.to_numeric(detail[col], errors="coerce")
    if "horse_id" not in detail.columns:
        detail["horse_id"] = detail["horse_name"].astype(str)
    if "horse_no" not in detail.columns:
        detail["horse_no"] = ""

    race_id = _safe_text(summary_row.get("race_id", ""))
    race_date = _safe_text(summary_row.get("race_date", ""))
    race_name = _safe_text(summary_row.get("race_name", ""))
    race_label_text = race_label(race_id, race_date, race_name)
    race_type = str(summary_row.get("race_type", ""))
    recommendation = str(summary_row.get("recommendation", ""))
    race_conf = _to_number(summary_row.get("race_confidence_score"), _to_number(summary_row.get("confidence_score"), 0.0))
    chaos = _to_number(summary_row.get("chaos"), 0.5)
    skip = _to_number(summary_row.get("skip"), 0.5)
    profile = _race_profile(race_type, recommendation, race_conf, chaos, skip)

    detail = _take_candidates(detail, int(profile["candidate_limit"]))
    detail["bet_score"] = detail.apply(
        lambda row: _candidate_score(row, race_type=race_type, recommendation=recommendation),
        axis=1,
    )
    detail = detail.sort_values(["bet_score", "model_rank"], ascending=[False, True]).reset_index(drop=True)

    if (
        skip >= 0.72
        or race_type in {"判断不能型"}
        or recommendation in {"見送り", "原則見送り"}
        or (race_conf < 0.50 and chaos >= 0.60)
    ):
        buy_decision = "見送り"
    elif recommendation in {"買い候補", "条件付き買い", "少額・穴狙い"} or race_conf >= 0.55:
        buy_decision = "買い"
    else:
        buy_decision = "見送り"

    core_n = int(profile["focus_n"])
    wide_n = int(profile["wide_limit"])
    trio_n = int(profile["trio_limit"])
    trio_tickets = int(profile["trio_tickets"])
    sanrentan_followers = int(profile["sanrentan_followers"])
    hole_n = 0
    if bool(profile["force_upset"]):
        hole_n = 4
    elif race_type == "順当型":
        hole_n = 1
    else:
        hole_n = 2

    candidate_cap = max(core_n, wide_n, trio_n)
    if "cluster_id" in detail.columns or "cluster_label" in detail.columns:
        candidate_cap = min(len(detail), max(candidate_cap + 2, candidate_cap))
    candidates = detail.head(candidate_cap).copy().reset_index(drop=True)
    if bool(profile["force_upset"]) and len(detail) > core_n:
        upset_rows = detail.iloc[core_n : min(len(detail), int(profile["candidate_limit"]))].head(1)
        if not upset_rows.empty:
            focus_source = pd.concat([_select_diverse_candidates(candidates, max(core_n - 1, 1)), upset_rows], ignore_index=True)
        else:
            focus_source = _select_diverse_candidates(candidates, core_n)
    else:
        focus_source = _select_diverse_candidates(candidates, core_n)
    focus_horses = [_horse_label(row) for _, row in focus_source.iterrows()]

    hole_rows = _select_diverse_candidates(detail.iloc[core_n : min(len(detail), core_n + hole_n)].copy().reset_index(drop=True), hole_n)
    if not hole_rows.empty:
        hole_rows = hole_rows.drop_duplicates(subset=["horse_id"], keep="first")
    hole_horses = [_horse_label(row) for _, row in hole_rows.iterrows()]

    extended_pool = pd.concat([candidates, hole_rows], ignore_index=True)
    if "horse_id" in extended_pool.columns:
        extended_pool = extended_pool.drop_duplicates(subset=["horse_id"], keep="first").reset_index(drop=True)
    else:
        extended_pool = extended_pool.drop_duplicates().reset_index(drop=True)

    if "cluster_label" in extended_pool.columns:
        extended_pool["cluster_rationale"] = extended_pool.apply(_cluster_rationale, axis=1)

    ticket_sets: list[BetTicketSet] = []

    # 単勝
    tansho_candidates = candidates.head(int(profile["tansho_n"]))
    if bool(profile["force_upset"]) and len(detail) > core_n:
        upset_row = detail.iloc[core_n : min(len(detail), int(profile["candidate_limit"]))].head(1)
        if not upset_row.empty:
            tansho_candidates = pd.concat([tansho_candidates, upset_row], ignore_index=True).drop_duplicates(subset=["horse_id"], keep="first")
    tansho_tickets = [_horse_no(row) for _, row in tansho_candidates.iterrows()]
    if not tansho_candidates.empty:
        score_parts = []
        if "win_rate" in tansho_candidates.columns:
            score_parts.append(pd.to_numeric(tansho_candidates["win_rate"], errors="coerce").fillna(0.0))
        if "confidence_score" in tansho_candidates.columns:
            score_parts.append(pd.to_numeric(tansho_candidates["confidence_score"], errors="coerce").fillna(0.0))
        if score_parts:
            tansho_score = float(pd.concat(score_parts, axis=1).mean(axis=1).max())
        else:
            tansho_score = 0.0
    else:
        tansho_score = 0.0
    cluster_note = ""
    if "cluster_label" in tansho_candidates.columns:
        cluster_notes = [note for note in (tansho_candidates.apply(_cluster_rationale, axis=1).tolist()) if str(note).strip()]
        if cluster_notes:
            cluster_note = f" / {', '.join(cluster_notes)}"
    ticket_sets.append(
        _build_ticket_set(
            "単勝",
            "単勝",
            tansho_tickets,
            _recommendation_score(race_type, "単勝", tansho_score),
            f"勝率上位の{len(tansho_tickets)}頭で当たりを拾う構成{cluster_note}",
        )
    )

    # 馬連
    pair_rows = list(_select_diverse_candidates(extended_pool, max(int(profile["pair_limit"]), core_n)).itertuples(index=False))
    pair_candidates = []
    for i, a in enumerate(pair_rows):
        for b in pair_rows[i + 1 :]:
            score = _pair_score(pd.Series(a._asdict()), pd.Series(b._asdict()))
            pair_candidates.append((score, _horse_no(pd.Series(a._asdict())), _horse_no(pd.Series(b._asdict()))))
    pair_candidates.sort(key=lambda x: x[0], reverse=True)
    if race_type in {"穴期待型", "混戦型"}:
        top_pairs = pair_candidates[:4]
    elif race_conf >= 0.70:
        top_pairs = pair_candidates[:2]
    elif race_conf >= 0.58:
        top_pairs = pair_candidates[:3]
    else:
        top_pairs = pair_candidates[:4]
    ticket_sets.append(
        _build_ticket_set(
            "馬連",
            "馬連",
            [f"{a}-{b}" for _, a, b in top_pairs],
            _recommendation_score(race_type, "馬連", float(top_pairs[0][0]) if top_pairs else 0.0),
            "上位の2頭組み合わせを優先して、当たりやすい順に絞る",
        )
    )

    # ワイド
    wide_rows = list(_select_diverse_candidates(extended_pool, max(wide_n, len(hole_rows) + core_n)).itertuples(index=False))
    wide_candidates = []
    for i, a in enumerate(wide_rows):
        for b in wide_rows[i + 1 :]:
            score = _pair_score(pd.Series(a._asdict()), pd.Series(b._asdict()))
            wide_candidates.append((score, _horse_no(pd.Series(a._asdict())), _horse_no(pd.Series(b._asdict()))))
    wide_candidates.sort(key=lambda x: x[0], reverse=True)
    if race_type in {"穴期待型", "混戦型"}:
        wide_limit = 5
    else:
        wide_limit = 2 if race_conf >= 0.75 else 3 if race_conf >= 0.60 else 4
    ticket_sets.append(
        _build_ticket_set(
            "ワイド",
            "ワイド",
            [f"{a}-{b}" for _, a, b in wide_candidates[:wide_limit]],
            _recommendation_score(race_type, "ワイド", float(wide_candidates[0][0]) if wide_candidates else 0.0),
            "3着内の取りこぼしを拾いやすい組み合わせを優先",
        )
    )

    # 3連複
    trio_rows = list(_select_diverse_candidates(extended_pool, max(trio_n, core_n + len(hole_rows))).itertuples(index=False))
    trio_candidates = []
    for combo in combinations(trio_rows, 3):
        score = _triple_score([pd.Series(r._asdict()) for r in combo])
        horses = [_horse_no(pd.Series(r._asdict())) for r in combo]
        trio_candidates.append((score, horses))
    trio_candidates.sort(key=lambda x: x[0], reverse=True)
    if race_type in {"穴期待型", "混戦型"}:
        trio_top = trio_candidates[:min(12, len(trio_candidates))]
    elif race_conf >= 0.72:
        trio_top = trio_candidates[:1]
    elif race_conf >= 0.60:
        trio_top = trio_candidates[:3]
    else:
        trio_top = trio_candidates[:min(8, len(trio_candidates))]
    ticket_sets.append(
        _build_ticket_set(
            "3連複",
            "3連複",
            ["-".join(horses) for _, horses in trio_top],
            _recommendation_score(race_type, "3連複", float(trio_top[0][0]) if trio_top else 0.0),
            "3着内の中心馬を絞って、当たりやすい順に組む",
        )
    )

    # 3連単
    exact_candidates = []
    exact_rows = list(_select_diverse_candidates(extended_pool, max(4, sanrentan_followers + 1, core_n + len(hole_rows))).itertuples(index=False))
    if exact_rows:
        root = _horse_no(pd.Series(exact_rows[0]._asdict()))
        followers = [_horse_no(pd.Series(r._asdict())) for r in exact_rows[1 : 1 + sanrentan_followers]]
        if bool(profile["force_upset"]) and len(detail) > core_n:
            upset_slice = detail.iloc[core_n : min(len(detail), int(profile["candidate_limit"]))].head(1)
            if not upset_slice.empty:
                upset_horse = _horse_no(upset_slice.iloc[0])
                if upset_horse and upset_horse not in followers and upset_horse != root:
                    followers.append(upset_horse)
        if hole_horses:
            for horse in hole_horses:
                if horse and horse not in followers and horse != root:
                    followers.append(horse)
        for second, third in permutations(followers, 2):
            score = float(
                np.clip(
                    0.52 * _to_number(exact_rows[0]._asdict().get("win_rate"), 0.0)
                    + 0.24 * _to_number(next((r._asdict() for r in exact_rows[1:] if _horse_no(pd.Series(r._asdict())) == second), {}).get("top3_rate"), 0.0)
                    + 0.24 * _to_number(next((r._asdict() for r in exact_rows[1:] if _horse_no(pd.Series(r._asdict())) == third), {}).get("top3_rate"), 0.0),
                    0.0,
                    1.0,
                )
            )
            exact_candidates.append((score, f"{root}→{second}→{third}"))
    exact_candidates.sort(key=lambda x: x[0], reverse=True)
    if race_type in {"穴期待型", "混戦型"}:
        exact_top = exact_candidates[:min(16, len(exact_candidates))]
    elif race_conf >= 0.75:
        exact_top = exact_candidates[:1]
    elif race_conf >= 0.60:
        exact_top = exact_candidates[:4]
    else:
        exact_top = exact_candidates[:min(8, len(exact_candidates))]
    ticket_sets.append(
        _build_ticket_set(
            "3連単",
            "3連単",
            [ticket for _, ticket in exact_top],
            _recommendation_score(race_type, "3連単", float(exact_top[0][0]) if exact_top else 0.0),
            "1着固定か、上位候補を固定して順番違いを拾う",
        )
    )

    scenario_sets = _build_scenario_sets(detail, summary_row, focus_horses, hole_horses, race_type)
    reserved_horses = set(focus_horses) | _extract_ticket_horses(ticket_sets)
    hedge_sets = _build_hedge_sets(detail, summary_row, focus_horses, hole_horses, race_type, reserved_horses)
    reserved_horses = reserved_horses | _extract_ticket_horses(scenario_sets) | _extract_ticket_horses(hedge_sets)
    score_suppress_sets = _build_score_suppress_sets(full_detail, focus_horses, hole_horses, reserved_horses, race_type)

    return RaceBetPlan(
        race_id=race_id,
        race_date=race_date,
        race_label=race_label_text,
        race_type=race_type,
        recommendation=recommendation,
        buy_decision=buy_decision,
        buy_reason=(
            f"race_confidence={race_conf:.3f}, chaos={chaos:.3f}, skip={skip:.3f} "
            f"を基準に {buy_decision} を判定"
        ),
        focus_horses=focus_horses,
        hole_horses=hole_horses,
        ticket_sets=ticket_sets,
        scenario_sets=scenario_sets,
        hedge_sets=hedge_sets,
        score_suppress_sets=score_suppress_sets,
    )

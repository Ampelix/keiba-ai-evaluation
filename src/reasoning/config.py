from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

DEFAULT_REASONING_WEIGHTS: dict[str, float] = {
    "base_score_weight": 1.0,
    "scenario_fit_weight": 0.18,
    "overlay_weight": 0.10,
    "fragility_penalty_weight": 0.16,
    "upset_bonus_weight": 0.08,
    "condition_match_bonus": 0.04,
    "late_run_bonus": 0.04,
    "high_clock_bonus": 0.04,
    "core_promotion_threshold": 0.42,
    "backup_promotion_threshold": 0.32,
    "core_fragility_max": 0.42,
    "backup_fragility_max": 0.55,
    "upset_core_evidence_min": 2.0,
    "chaotic_total_cap": 6.0,
    "upset_target_total_cap": 5.0,
}


def load_reasoning_weights(path: str | Path | None = None) -> dict[str, float]:
    config_path = Path(path) if path else ROOT / "configs" / "reasoning_weights.yaml"
    weights = dict(DEFAULT_REASONING_WEIGHTS)
    if not config_path.exists():
        return weights
    for line in config_path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text or text.startswith("#") or ":" not in text:
            continue
        key, value = text.split(":", 1)
        key = key.strip()
        value = value.strip().split("#", 1)[0].strip()
        if key not in weights:
            continue
        try:
            weights[key] = float(value)
        except ValueError:
            continue
    return weights

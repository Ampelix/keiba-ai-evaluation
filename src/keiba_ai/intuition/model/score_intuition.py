from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from keiba_ai.intuition.memory.embeddings import EmbeddingModel
from keiba_ai.intuition.memory.retrieve_similar import retrieve_similar_cases
from keiba_ai.intuition.memory.store import IntuitionMemoryStore
from keiba_ai.intuition.model.encoders import build_interaction_text
from keiba_ai.intuition.schemas import (
    IntuitionScoreRow,
    IntuitionScores,
    SimilarCase,
    SourceObservationView,
)


def _safe_float(value: object, default: float = 0.0) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return default
    return default


def compute_intuition_scores(horses: pd.DataFrame) -> pd.DataFrame:
    frame = horses.copy()
    frame["popularity"] = pd.to_numeric(frame.get("popularity"), errors="coerce")
    frame["odds"] = pd.to_numeric(frame.get("odds"), errors="coerce")
    frame["public_rank"] = pd.to_numeric(frame.get("public_rank", frame.get("popularity")), errors="coerce")
    frame["no_market_rank"] = pd.to_numeric(frame.get("no_market_rank"), errors="coerce")
    frame["market_rank"] = pd.to_numeric(frame.get("market_rank"), errors="coerce")
    frame["recent_trip_score"] = _safe_col(frame, "recent_trip_score")
    frame["condition_tailwind"] = _safe_col(frame, "condition_tailwind")
    frame["public_vs_no_market_gap"] = frame["public_rank"].fillna(99) - frame["no_market_rank"].fillna(99)
    frame["public_vs_market_gap"] = frame["public_rank"].fillna(99) - frame["market_rank"].fillna(99)

    frame["hidden_upside_score"] = (
        (frame["public_vs_no_market_gap"].clip(lower=-10, upper=10) / 10.0)
        + 0.4 * frame["recent_trip_score"]
        + 0.3 * frame["condition_tailwind"]
    ).clip(lower=0.0)
    frame["danger_favorite_score"] = (
        ((5 - frame["popularity"].fillna(99)).clip(lower=0.0) / 5.0)
        * (_safe_col(frame, "public_broken_prob") + _safe_col(frame, "chaos_prob"))
        * 0.5
        + (frame["no_market_rank"].fillna(99) - frame["public_rank"].fillna(99)).clip(lower=0.0) / 10.0
    ).clip(lower=0.0)
    frame["buyable_loss_score"] = (frame["recent_trip_score"] + frame["condition_tailwind"]).clip(lower=0.0)
    frame["untrustworthy_good_result_score"] = frame["danger_favorite_score"] * 0.8
    frame["ceiling_score"] = (
        (1.0 / frame["public_rank"].fillna(99).clip(lower=1.0))
        + frame["hidden_upside_score"] * 0.7
        + frame["condition_tailwind"] * 0.3
    ).clip(lower=0.0)
    frame["floor_risk_score"] = (
        _safe_col(frame, "chaos_prob") * 0.5
        + _safe_col(frame, "public_broken_prob") * 0.5
        + frame["danger_favorite_score"] * 0.3
    ).clip(lower=0.0)
    frame["one_shot_score"] = (
        frame["hidden_upside_score"] * 0.5
        + frame["ceiling_score"] * 0.3
        + (_safe_col(frame, "upset_7plus_prob") * (frame["popularity"].fillna(99) >= 7).astype(float))
    ).clip(lower=0.0)
    return frame


def _safe_col(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(0.0, index=frame.index, dtype=float)
    values = pd.to_numeric(frame[column], errors="coerce")
    if not isinstance(values, pd.Series):
        return pd.Series(float(values), index=frame.index, dtype=float)
    return values.fillna(0.0)


def score_race_dataframe(
    *,
    race_context: pd.DataFrame,
    horse_context: pd.DataFrame,
    memory_path: str | Path | None = None,
    top_k: int = 10,
) -> list[IntuitionScoreRow]:
    if horse_context.empty:
        return []
    race_row = race_context.iloc[0].to_dict() if not race_context.empty else {"race_id": str(horse_context.iloc[0]["race_id"])}
    scored = compute_intuition_scores(horse_context)
    similar_lookup: dict[str, list[SimilarCase]] = {}
    observation_lookup: dict[str, list[SourceObservationView]] = {}

    if memory_path is not None and Path(memory_path).exists():
        store = IntuitionMemoryStore(memory_path)
        model = EmbeddingModel()
        interaction_rows = store.fetch_embeddings("interaction_context", model.model_name)
        for row in scored.to_dict(orient="records"):
            interaction_text = build_interaction_text(race_row, row)
            vector = model.embed_texts([interaction_text])[0].tolist()
            matches = retrieve_similar_cases(interaction_rows, query_vector=vector, top_k=top_k)
            similar_lookup[str(row["horse_id"])] = [
                SimilarCase(
                    race_id=str(match["target_id"]).split("::")[0],
                    horse_id=str(match["target_id"]).split("::")[1] if "::" in str(match["target_id"]) else None,
                    similarity=_safe_float(match.get("similarity")),
                    short_reason="interaction embedding similarity",
                )
                for match in matches
            ]
            observations = store.fetch_observations_for_horse(str(row["horse_id"]), pre_race_only=True)[:5]
            observation_lookup[str(row["horse_id"])] = [
                SourceObservationView(
                    source_url=_lookup_source_url(store, obs["document_id"]),
                    observation_type=str(obs["observation_type"]),
                    text=str(obs["observation_text"]),
                    confidence=_safe_float(obs["confidence"]),
                )
                for obs in observations
            ]
        store.close()

    rows: list[IntuitionScoreRow] = []
    for row in scored.to_dict(orient="records"):
        horse_id = str(row["horse_id"])
        rows.append(
            IntuitionScoreRow(
                race_id=str(row["race_id"]),
                horse_id=horse_id,
                scores=IntuitionScores(
                    hidden_upside_score=_safe_float(row["hidden_upside_score"]),
                    danger_favorite_score=_safe_float(row["danger_favorite_score"]),
                    buyable_loss_score=_safe_float(row["buyable_loss_score"]),
                    untrustworthy_good_result_score=_safe_float(row["untrustworthy_good_result_score"]),
                    ceiling_score=_safe_float(row["ceiling_score"]),
                    floor_risk_score=_safe_float(row["floor_risk_score"]),
                    one_shot_score=_safe_float(row["one_shot_score"]),
                ),
                similar_cases=similar_lookup.get(horse_id, []),
                source_observations=observation_lookup.get(horse_id, []),
            )
        )
    return rows


def write_intuition_scores(rows: list[IntuitionScoreRow], output_path: str | Path) -> None:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    serializable = [json.loads(item.model_dump_json()) for item in rows]
    if str(output_path).endswith(".json"):
        Path(output_path).write_text(json.dumps(serializable, indent=2, ensure_ascii=False), encoding="utf-8")
        return
    flat_rows: list[dict[str, object]] = []
    for row in rows:
        flat_rows.append(
            {
                "race_id": row.race_id,
                "horse_id": row.horse_id,
                **row.scores.model_dump(),
                "similar_case_count": len(row.similar_cases),
                "source_observation_count": len(row.source_observations),
            }
        )
    pd.DataFrame(flat_rows).to_csv(output_path, index=False)


def _lookup_source_url(store: IntuitionMemoryStore, document_id: str) -> str:
    rows = [
        row
        for row in store.fetch_documents()
        if str(row["document_id"]) == str(document_id)
    ]
    return str(rows[0]["source_url"]) if rows else ""

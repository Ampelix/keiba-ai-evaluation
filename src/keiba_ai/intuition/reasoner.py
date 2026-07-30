from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from keiba_ai.intuition.memory.embeddings import EmbeddingModel


def retrieve_similar_cases_for_target(
    cases: pd.DataFrame,
    *,
    race_id: str,
    horse_id: str,
    top_k: int = 20,
) -> pd.DataFrame:
    frame = cases.copy()
    frame["race_id"] = frame["race_id"].astype(str)
    frame["horse_id"] = frame["horse_id"].astype(str)
    target = frame[frame["race_id"].eq(str(race_id)) & frame["horse_id"].eq(str(horse_id))]
    if target.empty:
        raise KeyError(f"target case not found: {race_id}/{horse_id}")
    target_row = target.iloc[0]
    target_date = pd.to_datetime(target_row["race_date"], utc=True, errors="coerce")
    history = frame[pd.to_datetime(frame["race_date"], utc=True, errors="coerce").lt(target_date)].copy()
    if history.empty:
        return history
    model = EmbeddingModel()
    corpus = [str(target_row["situation_text"])] + history["situation_text"].fillna("").astype(str).tolist()
    vectors = model.embed_texts(corpus)
    query = vectors[0]
    candidates = vectors[1:]
    history["embedding_similarity"] = (candidates @ query).astype(float)
    history["structured_similarity"] = history.apply(lambda row: _structured_similarity(target_row, row), axis=1)
    history["similarity"] = 0.6 * history["structured_similarity"] + 0.4 * history["embedding_similarity"]
    history["target_race_id"] = str(race_id)
    history["target_horse_id"] = str(horse_id)
    history = history.sort_values("similarity", ascending=False).head(top_k).copy()
    return history[
        [
            "target_race_id",
            "target_horse_id",
            "race_id",
            "horse_id",
            "race_date",
            "similarity",
            "embedding_similarity",
            "structured_similarity",
            "public_rank",
            "odds",
            "result_finish_position",
            "result_popularity",
            "situation_text",
        ]
    ]


def save_similar_cases(frame: pd.DataFrame, output_path: str | Path) -> None:
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(target, index=False)


def build_case_reasoning_for_race(
    cases: pd.DataFrame,
    *,
    race_id: str,
    top_k: int = 20,
) -> pd.DataFrame:
    race_cases = cases[cases["race_id"].astype(str).eq(str(race_id))].copy()
    rows: list[dict[str, object]] = []
    for row in race_cases.to_dict(orient="records"):
        similar = retrieve_similar_cases_for_target(cases, race_id=str(row["race_id"]), horse_id=str(row["horse_id"]), top_k=top_k)
        reasoning = _score_reasoning(row, similar)
        rows.append(
            {
                "race_id": str(row["race_id"]),
                "horse_id": str(row["horse_id"]),
                "public_rank": row.get("public_rank"),
                "odds": row.get("odds"),
                "baseline_rank": _baseline_rank(row),
                "baseline_source_type": _baseline_source_type(row),
                "baseline_model_name": row.get("baseline_model_name"),
                "baseline_probability": row.get("baseline_probability"),
                "result_finish_position": row.get("result_finish_position"),
                "result_popularity": row.get("result_popularity", row.get("public_rank")),
                **reasoning,
                "similar_case_count": len(similar),
                "similar_case_ids": "|".join(f"{item.race_id}:{item.horse_id}" for item in similar.itertuples()),
            }
        )
    frame = pd.DataFrame(rows).sort_values(["hidden_upside_score", "fit_this_race_score"], ascending=False)
    if not frame.empty:
        frame["baseline_rank"] = pd.to_numeric(frame.get("baseline_rank"), errors="coerce")
        frame["public_rank"] = pd.to_numeric(frame.get("public_rank"), errors="coerce")
        frame["hidden_upside_vs_public_rank_gap"] = frame["public_rank"] - frame["baseline_rank"]
        frame["danger_vs_public_rank_gap"] = frame["baseline_rank"] - frame["public_rank"]
        frame["disagreement_summary"] = frame.apply(_build_disagreement_summary, axis=1)
    return frame


def write_case_reasoning_outputs(
    scores: pd.DataFrame,
    cases: pd.DataFrame,
    *,
    race_id: str,
    artifact_root: str | Path,
    top_k: int = 5,
) -> tuple[Path, Path]:
    root = Path(artifact_root)
    root.mkdir(parents=True, exist_ok=True)
    scores_path = root / f"case_reasoning_scores_{race_id}.csv"
    report_path = root / f"case_reasoning_report_{race_id}.md"
    similar_jsonl_path = root / f"similar_case_examples_{race_id}.jsonl"
    scores.to_csv(scores_path, index=False)

    lines = [f"# Case Reasoning Report {race_id}", ""]
    similar_lines: list[str] = []
    for row in scores.sort_values(["hidden_upside_score", "danger_favorite_score"], ascending=[False, False]).to_dict(orient="records"):
        similar = retrieve_similar_cases_for_target(cases, race_id=str(row["race_id"]), horse_id=str(row["horse_id"]), top_k=top_k)
        lines.extend(
            [
                f"## Horse {row['horse_id']}",
                f"- public_rank: {row.get('public_rank')}",
                f"- baseline_rank: {row.get('baseline_rank')}",
                f"- baseline_source_type: {row.get('baseline_source_type')}",
                f"- hidden_upside_score: {row.get('hidden_upside_score'):.4f}",
                f"- danger_favorite_score: {row.get('danger_favorite_score'):.4f}",
                f"- fit_this_race_score: {row.get('fit_this_race_score'):.4f}",
                f"- buyable_loss_score: {row.get('buyable_loss_score'):.4f}",
                f"- one_shot_score: {row.get('one_shot_score'):.4f}",
                f"- disagreement_flag: {row.get('disagreement_flag')}",
                f"- disagreement_summary: {row.get('disagreement_summary')}",
                "- similar cases:",
            ]
        )
        for item in similar.to_dict(orient="records"):
            lines.append(
                f"  - {item['race_id']} {item['horse_id']} sim={item['similarity']:.3f} finish={item.get('result_finish_position')} pop={item.get('result_popularity')}"
            )
            similar_lines.append(
                json.dumps(
                    {
                        "target_race_id": race_id,
                        "target_horse_id": row["horse_id"],
                        "similar_race_id": item["race_id"],
                        "similar_horse_id": item["horse_id"],
                        "similarity": item["similarity"],
                        "result_finish_position": item.get("result_finish_position"),
                        "result_popularity": item.get("result_popularity"),
                        "short_reason": "hybrid situation similarity",
                    },
                    ensure_ascii=False,
                )
            )
        lines.append("")
    report_path.write_text("\n".join(lines), encoding="utf-8")
    similar_jsonl_path.write_text("\n".join(similar_lines), encoding="utf-8")
    return scores_path, report_path


def _score_reasoning(row: dict[str, object], similar: pd.DataFrame) -> dict[str, object]:
    if similar.empty:
        return {
            "hidden_upside_score": 0.0,
            "danger_favorite_score": 0.0,
            "fit_this_race_score": 0.0,
            "buyable_loss_score": 0.0,
            "untrustworthy_good_result_score": 0.0,
            "one_shot_score": 0.0,
            "disagreement_flag": False,
        }
    finish = pd.to_numeric(similar["result_finish_position"], errors="coerce")
    popularity = pd.to_numeric(similar["result_popularity"], errors="coerce")
    public_rank = pd.to_numeric(pd.Series([row.get("public_rank")]), errors="coerce").iloc[0]
    hidden_upside = float(((popularity.ge(6) & finish.le(3)).mean()) if not popularity.isna().all() else 0.0)
    danger_favorite = float(((popularity.le(4) & finish.gt(3)).mean()) if not popularity.isna().all() else 0.0)
    fit_this_race = float(finish.le(3).mean()) if not finish.isna().all() else 0.0
    external = _parse_json_field(row.get("external_observations"))
    notes_raw = external.get("types", []) if isinstance(external, dict) else []
    notes = notes_raw if isinstance(notes_raw, list) else []
    buyable_loss_flag = any(isinstance(item, dict) and str(item.get("type")) == "buyable_loss" for item in notes)
    race_review_flag = any(isinstance(item, dict) and str(item.get("type")) == "race_review" for item in notes)
    buyable_loss = float(buyable_loss_flag) * 0.6 + float(fit_this_race) * 0.4
    untrustworthy = float(race_review_flag) * 0.4 + float(danger_favorite) * 0.6
    one_shot = 0.5 * hidden_upside + 0.3 * fit_this_race + 0.2 * float(pd.notna(public_rank) and public_rank >= 5)
    baseline_rank = _baseline_rank(row)
    baseline_numeric = _to_float(baseline_rank)
    disagreement = bool(
        public_rank is not None
        and baseline_numeric is not None
        and int(public_rank) != int(baseline_numeric)
    )
    return {
        "hidden_upside_score": hidden_upside,
        "danger_favorite_score": danger_favorite,
        "fit_this_race_score": fit_this_race,
        "buyable_loss_score": buyable_loss,
        "untrustworthy_good_result_score": untrustworthy,
        "one_shot_score": one_shot,
        "disagreement_flag": disagreement,
    }


def _structured_similarity(target: pd.Series, candidate: pd.Series) -> float:
    target_current = _parse_json_field(target.get("current_race_features"))
    candidate_current = _parse_json_field(candidate.get("current_race_features"))
    target_recent = _parse_json_field(target.get("recent_runs_features"))
    candidate_recent = _parse_json_field(candidate.get("recent_runs_features"))
    score = 0.0
    score += 0.2 if target_current.get("surface") == candidate_current.get("surface") else 0.0
    score += 0.2 if target_current.get("course") == candidate_current.get("course") else 0.0
    target_distance = _to_float(target_current.get("distance_m"))
    candidate_distance = _to_float(candidate_current.get("distance_m"))
    if target_distance is not None and candidate_distance is not None:
        score += max(0.0, 0.2 - abs(target_distance - candidate_distance) / 4000.0)
    target_rank = _to_float(target.get("public_rank"))
    candidate_rank = _to_float(candidate.get("public_rank"))
    if target_rank is not None and candidate_rank is not None:
        score += max(0.0, 0.2 - abs(target_rank - candidate_rank) / 20.0)
    target_finish = _to_float(target_recent.get("last_finish"))
    candidate_finish = _to_float(candidate_recent.get("last_finish"))
    if target_finish is not None and candidate_finish is not None:
        score += max(0.0, 0.2 - abs(target_finish - candidate_finish) / 20.0)
    return float(min(score, 1.0))


def _parse_json_field(value: object) -> dict[str, object]:
    if isinstance(value, dict):
        return value
    if not isinstance(value, str) or not value:
        return {}
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _to_float(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        if pd.isna(value):
            return None
        return float(value)
    if isinstance(value, str):
        if not value:
            return None
        try:
            return float(value)
        except ValueError:
            return None
    return None


def _baseline_rank(row: dict[str, object]) -> object:
    for name in ["no_market_rank", "market_rank", "win_score"]:
        if name in row and row.get(name) is not None and not pd.isna(row.get(name)):
            return row.get(name)
    return row.get("public_rank")


def _baseline_source_type(row: dict[str, object]) -> str:
    if row.get("no_market_rank") is not None and not pd.isna(row.get("no_market_rank")):
        return "no_market"
    if row.get("market_rank") is not None and not pd.isna(row.get("market_rank")):
        return "market"
    if row.get("win_score") is not None and not pd.isna(row.get("win_score")):
        return "policy_or_score"
    return "public_fallback"


def _build_disagreement_summary(row: pd.Series) -> str:
    public_rank = _to_float(row.get("public_rank"))
    baseline_rank = _to_float(row.get("baseline_rank"))
    source_type = str(row.get("baseline_source_type") or "unknown")
    hidden = _to_float(row.get("hidden_upside_score")) or 0.0
    danger = _to_float(row.get("danger_favorite_score")) or 0.0
    if public_rank is None or baseline_rank is None:
        return f"{source_type}: insufficient rank context"
    if int(public_rank) == int(baseline_rank):
        return f"{source_type}: aligned with public"
    if baseline_rank < public_rank:
        if hidden >= danger:
            return f"{source_type}: model likes horse more than public, intuition upside-lean"
        return f"{source_type}: model likes horse more than public, intuition mixed"
    if danger > hidden:
        return f"{source_type}: model colder than public, intuition danger-lean"
    return f"{source_type}: model colder than public, intuition mixed"

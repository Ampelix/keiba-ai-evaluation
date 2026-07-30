from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from keiba_intuition._common import normalize_baseline_frame

BASELINE_HINTS = {
    "no_market": ["no_market", "ranking_hgb", "ranking_logistic", "nomarket"],
    "market": ["market", "hotfixed", "anchor"],
    "public": ["public", "popularity"],
    "policy": ["policy", "candidate", "prediction", "scores"],
}

PREDICTION_FILE_HINTS = [
    "prediction",
    "predictions",
    "scores",
    "score",
    "rank",
    "ranking",
    "candidate",
    "prob",
    "probability",
    "baseline",
]

NON_PREDICTION_FILE_HINTS = [
    "audit",
    "report",
    "inventory",
    "coverage",
    "calibration",
    "diagnostic",
    "summary",
    "cleaning",
    "review",
    "manifest",
]


@dataclass
class BaselineCandidate:
    path: Path
    format: str
    has_race_id: bool
    has_horse_id: bool
    row_count: int | None
    canonical_columns: list[str]
    source_type: str
    usability_score: float
    missing_requirements: list[str]


def discover_baseline_candidates(
    root: str | Path,
    *,
    max_depth: int = 4,
    max_files: int | None = None,
) -> pd.DataFrame:
    base = Path(root)
    if not base.exists():
        return pd.DataFrame()
    rows: list[dict[str, object]] = []
    for index, path in enumerate(_iter_candidate_files(base, max_depth=max_depth)):
        if max_files is not None and index >= max_files:
            break
        summary = summarize_baseline_file(path)
        if summary is None:
            continue
        rows.append(
            {
                "path": str(summary.path),
                "format": summary.format,
                "has_race_id": summary.has_race_id,
                "has_horse_id": summary.has_horse_id,
                "row_count": summary.row_count,
                "canonical_columns": "|".join(summary.canonical_columns),
                "source_type": summary.source_type,
                "usability_score": summary.usability_score,
                "missing_requirements": "|".join(summary.missing_requirements),
            }
        )
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame = frame.sort_values(["usability_score", "row_count"], ascending=[False, False])
    return frame


def select_best_baseline_candidate(candidates: pd.DataFrame) -> str | None:
    if candidates.empty:
        return None
    usable = candidates[candidates["has_race_id"] & candidates["has_horse_id"]].copy()
    if usable.empty:
        return None
    usable = usable.sort_values(["usability_score", "row_count"], ascending=[False, False])
    return str(usable.iloc[0]["path"])


def select_best_baselines_by_type(candidates: pd.DataFrame) -> pd.DataFrame:
    if candidates.empty:
        return pd.DataFrame(columns=["source_type", "path", "usability_score", "row_count"])
    frame = candidates.copy()
    frame = frame[frame["has_race_id"] & frame["has_horse_id"]].copy()
    frame = frame[frame["source_type"].isin({"no_market", "market", "public", "policy"})].copy()
    if frame.empty:
        return pd.DataFrame(columns=["source_type", "path", "usability_score", "row_count"])
    rows: list[dict[str, object]] = []
    for source_type, group in frame.groupby("source_type", sort=False):
        best = group.sort_values(["usability_score", "row_count"], ascending=[False, False]).iloc[0]
        rows.append(
            {
                "source_type": source_type,
                "path": str(best["path"]),
                "usability_score": float(best["usability_score"]),
                "row_count": best["row_count"],
            }
        )
    return pd.DataFrame(rows).sort_values(["source_type"]).reset_index(drop=True)


def summarize_candidate_categories(candidates: pd.DataFrame) -> pd.DataFrame:
    if candidates.empty:
        return pd.DataFrame(columns=["source_type", "candidate_count", "usable_count", "best_usability_score", "best_path"])
    frame = candidates.copy()
    rows: list[dict[str, object]] = []
    for source_type, group in frame.groupby("source_type", sort=False):
        usable = group[group["has_race_id"] & group["has_horse_id"]]
        best = group.sort_values(["usability_score", "row_count"], ascending=[False, False]).iloc[0]
        rows.append(
            {
                "source_type": source_type,
                "candidate_count": int(len(group)),
                "usable_count": int(len(usable)),
                "best_usability_score": float(best["usability_score"]),
                "best_path": str(best["path"]),
            }
        )
    return pd.DataFrame(rows).sort_values(["usable_count", "candidate_count"], ascending=[False, False])


def write_baseline_selection_report(
    candidates: pd.DataFrame,
    *,
    output_path: str | Path,
    selected_path: str | None = None,
) -> Path:
    category_summary = summarize_candidate_categories(candidates)
    lines = ["# Baseline Selection Report", ""]
    lines.append(f"- candidate_count: {len(candidates)}")
    lines.append(f"- selected_path: {selected_path or 'none'}")
    lines.append("")
    lines.append("## Category Summary")
    if category_summary.empty:
        lines.append("- no candidates")
    else:
        for row in category_summary.to_dict(orient="records"):
            lines.append(
                f"- {row['source_type']}: candidates={row['candidate_count']}, usable={row['usable_count']}, best={row['best_path']}"
            )
    lines.append("")
    lines.append("## Top Candidates")
    top = candidates.sort_values(["usability_score", "row_count"], ascending=[False, False]).head(10) if not candidates.empty else pd.DataFrame()
    if top.empty:
        lines.append("- no candidates")
    else:
        for row in top.to_dict(orient="records"):
            lines.append(
                f"- {row['path']}: source_type={row['source_type']}, usability={row['usability_score']}, missing={row.get('missing_requirements', '')}"
            )
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")
    return output


def load_discovered_baseline(path: str | Path) -> pd.DataFrame:
    resolved = Path(path)
    if resolved.suffix == ".parquet":
        frame = pd.read_parquet(resolved)
    else:
        frame = pd.read_csv(resolved, dtype={"race_id": str, "horse_id": str})
    if "race_id" in frame.columns:
        frame["race_id"] = frame["race_id"].astype(str)
    if "horse_id" in frame.columns:
        frame["horse_id"] = frame["horse_id"].astype(str)
    return normalize_baseline_frame(frame)


def merge_discovered_baselines(paths: list[str | Path]) -> pd.DataFrame:
    merged: pd.DataFrame | None = None
    for path in paths:
        frame = load_discovered_baseline(path)
        if frame.empty:
            continue
        keep_cols = ["race_id", "horse_id"]
        for column in ["no_market_rank", "market_rank", "win_score", "baseline_probability", "baseline_model_name"]:
            if column in frame.columns:
                keep_cols.append(column)
        deduped = frame[keep_cols].drop_duplicates(subset=["race_id", "horse_id"], keep="first")
        if merged is None:
            merged = deduped.copy()
            continue
        incoming = deduped.copy()
        overlapping = [column for column in incoming.columns if column in merged.columns and column not in {"race_id", "horse_id"}]
        incoming = incoming.rename(columns={column: f"{column}__incoming" for column in overlapping})
        merged = merged.merge(incoming, on=["race_id", "horse_id"], how="outer")
        for column in overlapping:
            incoming_column = f"{column}__incoming"
            merged[column] = merged[column].combine_first(merged[incoming_column])
            merged = merged.drop(columns=[incoming_column])
        for column in incoming.columns:
            if column not in {"race_id", "horse_id"} and column not in overlapping and column not in merged.columns:
                merged[column] = incoming[column]
    return pd.DataFrame() if merged is None else merged


def summarize_baseline_file(path: Path) -> BaselineCandidate | None:
    try:
        frame = _read_sample(path)
    except Exception:
        return None
    if frame.empty and len(frame.columns) == 0:
        return None
    normalized = normalize_baseline_frame(frame)
    cols = set(normalized.columns)
    canonical = [column for column in ["race_id", "horse_id", "no_market_rank", "market_rank", "win_score", "baseline_probability", "baseline_model_name"] if column in cols]
    source_type = _infer_source_type(path)
    score = 0.0
    if "race_id" in cols:
        score += 2.0
    if "horse_id" in cols:
        score += 2.0
    if "no_market_rank" in cols:
        score += 2.0
    if "market_rank" in cols:
        score += 2.0
    if "baseline_probability" in cols:
        score += 1.5
    if "win_score" in cols:
        score += 1.0
    path_text = str(path).lower()
    if any(hint in path_text for hint in PREDICTION_FILE_HINTS):
        score += 1.0
    if any(hint in path_text for hint in NON_PREDICTION_FILE_HINTS):
        score -= 2.0
    if source_type == "no_market":
        score += 0.5
    if source_type == "market":
        score += 0.5
    if source_type == "unknown":
        score -= 1.0
    missing_requirements: list[str] = []
    for column in ["race_id", "horse_id"]:
        if column not in cols:
            missing_requirements.append(column)
    if not any(column in cols for column in ["no_market_rank", "market_rank", "win_score", "baseline_probability"]):
        missing_requirements.append("ranking_or_probability_signal")
    row_count = _row_count(path)
    return BaselineCandidate(
        path=path,
        format=path.suffix.lstrip("."),
        has_race_id="race_id" in cols,
        has_horse_id="horse_id" in cols,
        row_count=row_count,
        canonical_columns=canonical,
        source_type=source_type,
        usability_score=score,
        missing_requirements=missing_requirements,
    )


def _iter_candidate_files(root: Path, max_depth: int) -> list[Path]:
    candidates: list[Path] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix not in {".csv", ".parquet"}:
            continue
        try:
            relative_depth = len(path.relative_to(root).parts)
        except ValueError:
            continue
        if relative_depth > max_depth:
            continue
        if any(part.startswith(".") for part in path.parts):
            continue
        candidates.append(path)
    return candidates


def _read_sample(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        frame = pd.read_parquet(path)
        return frame.head(50)
    return pd.read_csv(path, nrows=50, dtype=str)


def _row_count(path: Path) -> int | None:
    try:
        if path.suffix == ".parquet":
            return len(pd.read_parquet(path, columns=[]))
        return sum(1 for _ in path.open("r", encoding="utf-8")) - 1
    except Exception:
        return None


def _infer_source_type(path: Path) -> str:
    lowered = str(path).lower()
    for name, hints in BASELINE_HINTS.items():
        if any(hint in lowered for hint in hints):
            return name
    return "unknown"

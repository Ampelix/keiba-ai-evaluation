from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/reasoning"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    candidates = [
        ROOT / "outputs/win5_candidate_rule_search/candidate_combo_rule_matrix_2023_2025.csv",
        ROOT / "outputs/win5_feature_search/win5_runner_feature_matrix_2023_2025.csv",
        ROOT / "outputs/win5_feature_search/segmented/segment_top_score_runner_matrix_2023_2025.csv",
    ]
    scripts = [
        ROOT / "scripts/analyze_win5_winner_distance_time_ranks.py",
        ROOT / "scripts/build_market_from_historical_results.py",
        ROOT / "scripts/build_estimated_market_from_win_odds.py",
        ROOT / "scripts/export_weekend_shutuba_from_db.py",
        ROOT / "scripts/build_win5_single_win_ai.py",
        ROOT / "scripts/search_win5_winner_candidate_combo_rules.py",
    ]
    for path in candidates:
        if not path.exists():
            rows.append(row(path, "data_file", "missing", "", "", "UNKNOWN", "file not found"))
            continue
        cols = pd.read_csv(path, nrows=0).columns.tolist()
        timing = "final_market_or_historical"
        reason = "historical 2023-2025 matrix contains current_popularity/current_win_odds together with finish_position/is_winner and is generated after races"
        if "current_popularity" not in cols and "current_win_odds" not in cols:
            timing = "not_market_source"
            reason = "no current_* market columns"
        rows.append(row(path, "data_file", "exists", ",".join([c for c in cols if c in ["current_popularity", "current_win_odds", "finish_position", "is_winner"]]), str(path.stat().st_mtime), timing, reason))
    for path in scripts:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        snippets = []
        for key in ["current_popularity", "current_win_odds", "historical_results", "v_entries", "v_race_results", "raw_race_results", "fetched_at"]:
            if key in text:
                snippets.append(key)
        timing = "final_market_or_historical" if any(k in snippets for k in ["historical_results", "v_entries", "v_race_results", "raw_race_results"]) else "uses_market_columns"
        if path.name == "build_estimated_market_from_win_odds.py":
            timing = "live_market_possible_for_weekend_only"
        rows.append(row(path, "script", "exists", ",".join(snippets), str(path.stat().st_mtime), timing, script_reason(path.name, snippets)))
    df = pd.DataFrame(rows)
    csv_path = OUT / "market_timing_audit.csv"
    md_path = OUT / "market_timing_audit.md"
    df.to_csv(csv_path, index=False)
    md_path.write_text(render(df), encoding="utf-8")
    print(f"wrote {csv_path}")
    print(f"wrote {md_path}")
    return 0


def row(path: Path, typ: str, status: str, evidence: str, mtime: str, timing: str, reason: str) -> dict[str, object]:
    return {
        "path": str(path),
        "type": typ,
        "status": status,
        "evidence": evidence,
        "modified_time_epoch": mtime,
        "market_timing_class": timing,
        "live_valid": timing in {"live_market_snapshot", "live_market_possible_for_weekend_only"},
        "reason": reason,
    }


def script_reason(name: str, snippets: list[str]) -> str:
    if name == "build_market_from_historical_results.py":
        return "queries v_entries/v_race_results/raw_race_results as historical odds/popularity; not pre-bet snapshot"
    if name == "build_estimated_market_from_win_odds.py":
        return "uses JV-Link O1 win odds with fetched_at for current weekend; can be live-valid only when captured before post time"
    if name == "analyze_win5_winner_distance_time_ranks.py":
        return "builds historical feature matrix with finish labels and current market columns after result availability"
    if name == "export_weekend_shutuba_from_db.py":
        return "exports current weekend DB odds/popularity; timing depends on DB snapshot timestamp"
    if "current_popularity" in snippets or "current_win_odds" in snippets:
        return "uses current market columns but no independent pre-bet timestamp was found"
    return "no market timing evidence"


def render(df: pd.DataFrame) -> str:
    data_files = df[df["type"].eq("data_file")]
    scripts = df[df["type"].eq("script")]
    final = df["market_timing_class"].astype(str).str.contains("final_market_or_historical").any()
    lines = [
        "# Market Timing Audit",
        "",
        "## Verdict",
        "",
        "- `current_popularity/current_win_odds` in the 2023-2025 historical matrices are **not proven live-valid**.",
        "- The strongest local evidence points to historical/final market values: the matrices contain `finish_position/is_winner`, and `build_market_from_historical_results.py` explicitly reads odds/popularity from historical result-style DB views.",
        "- Therefore strict market/all evaluation should be treated as `final_market` reference unless a pre-bet snapshot with capture time is provided.",
        "- Operational baseline should use pre-only evaluation.",
        "",
        f"- live_valid_current_columns: {not final}",
        "",
        "## Data Files",
        "",
        data_files.to_markdown(index=False),
        "",
        "## Scripts",
        "",
        scripts.to_markdown(index=False),
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())

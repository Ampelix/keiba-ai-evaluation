#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


VENUE_CODE_NAME = {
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


def parse_args() -> argparse.Namespace:
    today = datetime.now().strftime("%Y-%m-%d")
    ap = argparse.ArgumentParser(
        description="Generate current day weekend views and WIN5 view with gate-number refresh and validation."
    )
    ap.add_argument("--date", default=today, help="Target date, YYYY-MM-DD. Defaults to today.")
    ap.add_argument("--start-date", default=None, help="Override start date. Defaults to --date.")
    ap.add_argument("--end-date", default=None, help="Override end date. Defaults to --date.")
    ap.add_argument("--psql-url", default=None)
    ap.add_argument("--market-phase", default="db")
    ap.add_argument("--longshot-normalization", choices=["current_sum", "clipped_sum"], default="clipped_sum")
    ap.add_argument("--sleep-sec", type=float, default=0.15)
    ap.add_argument("--skip-initial-fast-run", action="store_true")
    ap.add_argument("--skip-netkeiba-refresh", action="store_true")
    ap.add_argument("--skip-win5", action="store_true")
    ap.add_argument("--fast-render", action="store_true", help="Use fast HTML render that skips DB-backed diagnosis/reference enrichment.")
    ap.add_argument("--validate-only", action="store_true", help="Do not generate; validate expected outputs for the target date.")
    ap.add_argument("--win5-race-id", action="append", default=[], help="Explicit WIN5 race_id. Repeat five times.")
    return ap.parse_args()


def _load_dotenv() -> None:
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        if "=" not in line or line.strip().startswith("#"):
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def run(cmd: list[str]) -> None:
    print("+ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def ymd(date_text: str) -> str:
    return date_text.replace("-", "")


def _clean_id(value: Any) -> str:
    text = str(value or "").strip()
    if text.endswith(".0"):
        text = text[:-2]
    if text.lower() in {"nan", "none", "<na>"}:
        return ""
    return text


def _race_no_from_id(race_id: str) -> int:
    try:
        return int(str(race_id)[-2:])
    except ValueError:
        return 0


def _venue_code_from_id(race_id: str) -> str:
    text = str(race_id)
    return text[4:6] if len(text) >= 6 else ""


def infer_win5_race_ids(shutuba_csv: Path) -> tuple[list[str], list[str]]:
    warnings: list[str] = []
    df = pd.read_csv(shutuba_csv, dtype=str, encoding="utf-8-sig").fillna("")
    race_col = "target_race_id" if "target_race_id" in df.columns else "race_id"
    races = df[[race_col, "race_name"]].drop_duplicates().copy()
    races["race_id"] = races[race_col].map(_clean_id)
    races["race_no"] = races["race_id"].map(_race_no_from_id)
    races["venue_code"] = races["race_id"].map(_venue_code_from_id)
    races["venue"] = races["venue_code"].map(VENUE_CODE_NAME).fillna("")

    eleventh = races[races["race_no"].eq(11)].copy()
    tenth = races[races["race_no"].eq(10)].copy()

    if len(eleventh) == 3 and len(tenth) >= 2:
        # Current weekend WIN5 views should include the local 10R leg when all
        # three venues have 10R/11R candidates. Keep all three 10R legs, then
        # add the two higher-code 11R legs to make five races. This prevents
        # the recurring failure where 函館10R was silently dropped.
        selected_10 = tenth.sort_values("venue_code").head(3).sort_values("venue_code")
        selected_11 = eleventh.sort_values("venue_code").tail(2).sort_values("venue_code")
        selected = pd.concat([selected_10, selected_11], ignore_index=True)
        skipped_11 = eleventh[~eleventh["race_id"].isin(set(selected_11["race_id"]))][["race_id", "venue", "race_name"]]
        if not skipped_11.empty:
            warnings.append("inferred_win5_skipped_11R=" + skipped_11.to_dict("records").__repr__())
    else:
        candidates = races[races["race_no"].ge(9)].sort_values(["race_no", "venue_code"]).copy()
        selected = candidates.head(5)
        warnings.append(
            f"nonstandard_win5_inference: 10R={len(tenth)}, 11R={len(eleventh)}; "
            "using first five race_no>=9 candidates. Pass --win5-race-id to override."
        )
    race_ids = selected["race_id"].astype(str).tolist()
    if len(race_ids) != 5:
        warnings.append(f"expected_5_win5_races_got_{len(race_ids)}")
    return race_ids, warnings


def _nonzero_coverage(df: pd.DataFrame, col: str) -> int:
    if col not in df.columns:
        return 0
    s = df[col]
    return int((s.notna() & s.astype(str).str.strip().ne("") & s.astype(str).str.strip().ne("0")).sum())


def _extract_js_array(text: str, name: str) -> list[dict[str, Any]]:
    marker = f"const {name} = "
    pos = text.find(marker)
    if pos < 0:
        return []
    start = text.find("[", pos + len(marker))
    if start < 0:
        return []
    depth = 0
    in_string = False
    escaped = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        else:
            if ch == '"':
                in_string = True
            elif ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    return json.loads(text[start : idx + 1])
    return []


def validate_outputs(stem: str, date_key: str, win5_expected: bool) -> dict[str, Any]:
    checks: dict[str, Any] = {"stem": stem, "date_key": date_key, "files": {}, "warnings": []}
    target_label = f"対象={stem} date_key={date_key}"
    paths = [
        ROOT / f"reports/weekend/weekend_shutuba_{stem}.csv",
        ROOT / f"outputs/weekend/weekend_multidim_rank_v2_{stem}.csv",
        ROOT / f"outputs/weekend/weekend_fluid_trio_bet_details_{stem}.csv",
        ROOT / f"outputs/weekend/weekend_old_diagnosis_bet_plan_{stem}.csv",
        ROOT / f"outputs/backtest/old_diagnosis_trial_class_summary_{stem}.csv",
        ROOT / f"outputs/weekend/race_classification_v1_{stem}.csv",
        ROOT / f"reports/weekend/weekend_race_dashboard_{stem}.html",
        ROOT / f"outputs/weekend/weekend_race_dashboard_v2_{stem}.html",
    ]
    if win5_expected:
        paths.extend(
            [
                ROOT / f"outputs/reasoning/current_win5_reasoning_features_{date_key}.csv",
                ROOT / f"outputs/reasoning/race_reasoning_{date_key}.csv",
                ROOT / f"outputs/reasoning/horse_thesis_{date_key}.csv",
                ROOT / f"outputs/reasoning/win5_view_{date_key}.html",
                ROOT / f"outputs/reasoning/win5_view_payload_{date_key}.json",
                ROOT / f"outputs/reasoning/win5_view_horse_selection_{date_key}.csv",
            ]
        )
    for path in paths:
        rel = str(path.relative_to(ROOT))
        info: dict[str, Any] = {"exists": path.exists()}
        if not path.exists():
            checks["warnings"].append(f"missing:{rel}")
            checks["files"][rel] = info
            continue
        if path.suffix == ".csv":
            df = pd.read_csv(path, dtype=str, encoding="utf-8-sig").fillna("")
            info["rows"] = int(len(df))
            for col in ["horse_no", "frame_no", "ticket", "reasoning_score", "scenario_fit_score"]:
                if col in df.columns:
                    info[f"{col}_nonzero"] = _nonzero_coverage(df, col)
            if rel.startswith("reports/weekend/weekend_shutuba") and (
                info.get("horse_no_nonzero") != info["rows"] or info.get("frame_no_nonzero") != info["rows"]
            ):
                checks["warnings"].append(f"gate_number_incomplete:{rel}")
            if rel.startswith("outputs/weekend/weekend_old_diagnosis_bet_plan"):
                if "source_model" not in df.columns:
                    checks["warnings"].append(f"old_diagnosis_bet_plan_missing_source_model:{rel}")
                else:
                    source_counts = df["source_model"].value_counts().to_dict()
                    info["source_model_counts"] = source_counts
                    trial_rows = df[df["source_model"].eq("old_diagnosis_trial")].copy()
                    info["old_diagnosis_trial_rows"] = int(len(trial_rows))
                    info["old_diagnosis_trial_races"] = int(trial_rows["race_id"].nunique()) if "race_id" in trial_rows.columns else 0
                    if trial_rows.empty:
                        checks["warnings"].append(
                            f"old_diagnosis_trial_bets_missing:{rel}: "
                            f"{target_label}: モデル別買い目がビューに出ません。"
                            "weekend_old_diagnosis_bet_plan に source_model=old_diagnosis_trial 行がありません。"
                            "原因: old_diagnosis_plan の通常買い目だけ存在し、trial_082/trial_063 などのモデル別タブへ紐付く bets が生成されていません。"
                            "対処: scripts/build_old_diagnosis_artifacts.py を再実行してから V2 HTML を再レンダーしてください。"
                        )
                    elif "ticket" in trial_rows.columns and not trial_rows["ticket"].astype(str).str.strip().ne("").any():
                        checks["warnings"].append(
                            f"old_diagnosis_trial_ticket_empty:{rel}: "
                            f"{target_label}: モデル別買い目がビューに出ません。"
                            "source_model=old_diagnosis_trial 行はありますが ticket が空です。"
                            "原因: trial別モデル行はあるのに、表示できる買い目文字列がありません。"
                            "対処: old diagnosis artifact と classic modelData の生成をやり直してください。"
                        )
            if rel.startswith("outputs/backtest/old_diagnosis_trial_class_summary"):
                if "buy_count" not in df.columns:
                    checks["warnings"].append(f"old_diagnosis_trial_summary_missing_buy_count:{rel}")
                else:
                    buy_count = pd.to_numeric(df["buy_count"], errors="coerce").fillna(0)
                    info["trial_buy_count_sum"] = int(buy_count.sum())
                    info["trial_buy_count_zero_rows"] = int(buy_count.eq(0).sum())
                    if len(df) > 0 and int(buy_count.sum()) <= 0:
                        checks["warnings"].append(
                            f"old_diagnosis_trial_buy_count_zero:{rel}: "
                            f"{target_label}: モデル別買い目がビューに出ません。"
                            "trial rows exist but all model-specific bet counts are zero. "
                            "原因: trial_082/trial_063/trial_041/trial_011/trial_089 は存在しますが buy_count が全て0です。"
                            "原因候補: classic_model_data_*.json の race.bets が空のまま優先されています。"
                            "対処: scripts/build_old_diagnosis_artifacts.py の generated_weekend_model_data 補完を通して再生成してください。"
                        )
        elif path.suffix == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            info["date"] = payload.get("date")
            info["summary"] = payload.get("summary", {})
        elif path.suffix == ".html" and "weekend_race_dashboard" in path.name:
            text = path.read_text(encoding="utf-8", errors="ignore")
            info["contains_race_classification"] = "display_race_type_distribution" in text and "display_type_unavailable</td><td>36" not in text
            info["contains_model_tickets"] = "モデル別買い目</div><div class=\"value\">0" not in text
            model_data = _extract_js_array(text, "modelData")
            primary_models = [
                model
                for model in model_data
                if re.fullmatch(r"\d+", str(model.get("trial_id", "")).strip())
            ]
            primary_bets = sum(
                len(race.get("bets", []) or [])
                for model in primary_models
                for race in model.get("races", []) or []
            )
            primary_empty_races = sum(
                1
                for model in primary_models
                for race in model.get("races", []) or []
                if not (race.get("bets", []) or [])
            )
            info["model_data_count"] = len(model_data)
            info["primary_model_count"] = len(primary_models)
            info["primary_model_bets"] = int(primary_bets)
            info["primary_model_empty_races"] = int(primary_empty_races)
            if not info["contains_race_classification"]:
                checks["warnings"].append(f"race_classification_not_rendered:{rel}")
            if not info["contains_model_tickets"]:
                checks["warnings"].append(f"model_tickets_not_rendered:{rel}")
            if primary_models and primary_bets <= 0:
                checks["warnings"].append(
                    f"primary_model_tickets_not_rendered:{rel}: "
                    f"{target_label}: 最終HTMLのモデル別買い目タブが空です。"
                    "原因: CSVやold_model_v2には買い目があっても、HTML内 modelData の primary trial bets が0です。"
                    "影響: モデル別タブで「old diagnosis CSVには該当レースの買い目がありません」と表示されます。"
                    "対処: build_old_diagnosis_artifacts.py -> render_weekend_race_dashboard_v2.py の順に再実行し、reports側HTMLへコピーしてください。"
                )
        checks["files"][rel] = info
    if checks["warnings"]:
        raise RuntimeError("output validation failed: " + "; ".join(checks["warnings"]))
    return checks


def main() -> int:
    args = parse_args()
    _load_dotenv()
    start_date = args.start_date or args.date
    end_date = args.end_date or args.date
    if start_date != end_date:
        raise SystemExit("This current-day generator expects one day. Use identical --start-date/--end-date.")
    date_key = ymd(start_date)
    stem = f"{start_date}_{end_date}"
    py = sys.executable
    psql_url = args.psql_url or os.getenv("PSQL_URL") or os.getenv("DATABASE_URL")
    if not psql_url:
        raise SystemExit("PSQL_URL or DATABASE_URL is required for database-backed generation.")
    common = ["--start-date", start_date, "--end-date", end_date]

    reports_shutuba = ROOT / f"reports/weekend/weekend_shutuba_{stem}.csv"
    outputs_shutuba = ROOT / f"outputs/weekend/weekend_shutuba_{stem}.csv"
    golden_shutuba = ROOT / f"outputs/golden/weekend/weekend_shutuba_{stem}.csv"

    if args.validate_only:
        validation = validate_outputs(stem, date_key, not args.skip_win5)
        out = ROOT / f"outputs/weekend/current_day_generation_manifest_{date_key}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(validation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"validated {stem}")
        print(f"wrote {out}")
        return 0

    if not args.skip_initial_fast_run:
        run(
            [
                py,
                "scripts/run_weekend_view_fast.py",
                *common,
                "--market-phase",
                args.market_phase,
                "--psql-url",
                psql_url,
                "--rebuild",
                "--skip-sanity",
                "--longshot-normalization",
                args.longshot_normalization,
            ]
        )

    if not args.skip_netkeiba_refresh:
        run(
            [
                py,
                "scripts/refresh_weekend_shutuba_from_netkeiba.py",
                *common,
                "--input",
                str(reports_shutuba),
                "--output",
                str(reports_shutuba),
                "--golden-output",
                str(golden_shutuba),
                "--sleep-sec",
                str(args.sleep_sec),
            ]
        )
        outputs_shutuba.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(reports_shutuba, outputs_shutuba)

    # Re-import refreshed gate numbers, then rebuild all artifacts that depend on
    # horse_no/frame_no so old diagnosis and weekend view cannot silently go blank.
    run([py, "scripts/import_weekend_shutuba_to_target_tables.py", *common, "--psql-url", psql_url, "--shutuba-csv", str(reports_shutuba)])
    run([py, "scripts/build_weekend_multidim_rank_v2.py", *common, "--market-phase", args.market_phase])
    run([py, "scripts/build_action_layer_v1.py", *common])
    run([py, "scripts/predict_weekend_fluid_trio_bets.py", *common])
    run([py, "scripts/build_classic_weekend_payload_artifacts.py", *common, "--psql-url", psql_url, "--longshot-normalization", args.longshot_normalization, "--force-prehtml"])
    run([py, "scripts/build_old_diagnosis_artifacts.py", *common])
    run([py, "scripts/build_race_classification_v1.py", *common])
    v2_html = ROOT / f"outputs/weekend/weekend_race_dashboard_v2_{stem}.html"
    run(
        [
            py,
            "scripts/render_weekend_race_dashboard_v2.py",
            *common,
            "--csv",
            f"outputs/weekend/weekend_multidim_rank_v2_{stem}.csv",
            "--output",
            str(v2_html),
            "--static",
            *(
                [
                    "--fast",
                    "--fast-manifest",
                    "outputs/weekend/fast_run_manifest.json",
                ]
                if args.fast_render
                else []
            ),
        ]
    )
    reports_html = ROOT / f"reports/weekend/weekend_race_dashboard_{stem}.html"
    reports_html.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(v2_html, reports_html)

    win5_race_ids = args.win5_race_id
    win5_warnings: list[str] = []
    if not args.skip_win5:
        if win5_race_ids and len(win5_race_ids) != 5:
            raise SystemExit("--win5-race-id must be repeated exactly five times when supplied.")
        if not win5_race_ids:
            win5_race_ids, win5_warnings = infer_win5_race_ids(reports_shutuba)
        if len(win5_race_ids) != 5:
            raise RuntimeError(f"could not infer five WIN5 race ids: {win5_race_ids}; warnings={win5_warnings}")
        race_args = [arg for race_id in win5_race_ids for arg in ["--race-id", race_id]]
        run(
            [
                py,
                "-m",
                "src.reasoning.current_win5_reasoning_bridge",
                "--date-key",
                date_key,
                "--rank-csv",
                f"reports/weekend/weekend_multidim_rank_{stem}.csv",
                "--shutuba-csv",
                str(reports_shutuba),
                *race_args,
            ]
        )
        run(
            [
                py,
                "-m",
                "src.reasoning.current_win5_modern_view",
                "--date-key",
                date_key,
                "--rank-csv",
                f"reports/weekend/weekend_multidim_rank_{stem}.csv",
                "--shutuba-csv",
                str(reports_shutuba),
                *race_args,
            ]
        )

    validation = validate_outputs(stem, date_key, not args.skip_win5)
    validation["win5_race_ids"] = win5_race_ids
    validation["win5_inference_warnings"] = win5_warnings
    out = ROOT / f"outputs/weekend/current_day_generation_manifest_{date_key}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(validation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    if win5_race_ids:
        print("win5_race_ids=" + ",".join(win5_race_ids))
    print(f"weekend_html=reports/weekend/weekend_race_dashboard_{stem}.html")
    if not args.skip_win5:
        print(f"win5_html=outputs/reasoning/win5_view_{date_key}.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import argparse
from functools import reduce
from operator import mul
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/reasoning"

VARIANTS = {
    "pre_rolling_top5": "B_pre_rolling_top5",
    "switch_policy_v3": "H_switch_policy_v3_forbid_uncertain_safe_top3",
    "oracle_top3_if_hit_else_top5": "F_oracle_safe_top3_expand_top5_reference",
    "ultra_conservative": "C_pre_top5_rescue_ultra_conservative",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Backtest WIN5 day ticket compression for pre-only switch policy.")
    parser.add_argument("--output-dir", default=str(OUT))
    args = parser.parse_args(argv)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    detail = load_detail(out_dir)
    day_detail = build_day_detail(detail)
    summary = summarize(day_detail)

    day_detail.to_csv(out_dir / "win5_ticket_compression_detail.csv", index=False)
    summary.to_csv(out_dir / "backtest_win5_ticket_compression_pre_only.csv", index=False)
    (out_dir / "backtest_win5_ticket_compression_pre_only.md").write_text(render(summary, day_detail), encoding="utf-8")
    print(f"wrote {out_dir / 'backtest_win5_ticket_compression_pre_only.md'}")
    return 0


def load_detail(out_dir: Path) -> pd.DataFrame:
    path = out_dir / "pre_only_switch_policy_detail.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run python -m src.reasoning.pre_only_switch_policy first.")
    df = pd.read_csv(path, dtype={"race_id": str, "winner_horse_id": str})
    df["race_date"] = pd.to_datetime(df["race_date"], errors="coerce")
    df = df[df["year"].isin([2023, 2024, 2025])].copy()
    wanted = set(VARIANTS.values()) | {"A_pre_rolling_top3"}
    return df[df["variant"].isin(wanted)].copy()


def build_day_detail(detail: pd.DataFrame) -> pd.DataFrame:
    rows = []
    top3 = detail[detail["variant"].eq("A_pre_rolling_top3")].copy()
    top3_day_hit = {
        d: bool(g["hit"].astype(bool).all())
        for d, g in top3.groupby("race_date", sort=False)
    }
    top5 = detail[detail["variant"].eq(VARIANTS["pre_rolling_top5"])].copy()
    top5_day_hit = {
        d: bool(g["hit"].astype(bool).all())
        for d, g in top5.groupby("race_date", sort=False)
    }
    top5_ticket_count = {
        d: product(pd.to_numeric(g["count"], errors="coerce").fillna(0).astype(int).tolist())
        for d, g in top5.groupby("race_date", sort=False)
    }

    for label, variant in VARIANTS.items():
        v = detail[detail["variant"].eq(variant)].copy()
        for date, g in v.groupby("race_date", sort=False):
            g = g.sort_values("race_id").copy()
            counts = pd.to_numeric(g["count"], errors="coerce").fillna(0).astype(int).tolist()
            hit_day = bool(g["hit"].astype(bool).all())
            ref_top5_hit = bool(top5_day_hit.get(date, False))
            ref_top3_hit = bool(top3_day_hit.get(date, False))
            product_count = product(counts)
            race_ids = g["race_id"].astype(str).tolist()
            safe = g[g["policy"].eq("SAFE_TOP3")]["race_id"].astype(str).tolist() if "policy" in g.columns else []
            lost_races = g[g["lost_vs_top5"].astype(bool)]["race_id"].astype(str).tolist() if "lost_vs_top5" in g.columns else []
            rows.append(
                {
                    "race_date": date.date().isoformat(),
                    "year": int(g["year"].iloc[0]),
                    "variant": label,
                    "source_variant": variant,
                    "evaluated_race_count": int(len(g)),
                    "full_win5_race_count_flag": bool(len(g) == 5),
                    "race_ids": "|".join(race_ids),
                    "race_names": " | ".join(g["race_name"].fillna("").astype(str).tolist()),
                    "policies": " | ".join(g.get("policy", pd.Series("", index=g.index)).fillna("").astype(str).tolist()),
                    "selected_counts": "|".join(str(c) for c in counts),
                    "selected_count_product": int(product_count),
                    "hit_day": hit_day,
                    "pre_top5_hit_day": ref_top5_hit,
                    "pre_top3_hit_day": ref_top3_hit,
                    "missed_day_vs_top5": bool(ref_top5_hit and not hit_day),
                    "rescued_day_vs_top3": bool((not ref_top3_hit) and hit_day),
                    "safe_top3_race_ids": "|".join(safe),
                    "lost_vs_top5_race_ids": "|".join(lost_races),
                    "miss_reason": missed_reason(g, ref_top5_hit, hit_day),
                    "top5_ticket_count_same_races": int(top5_ticket_count.get(date, 0)),
                }
            )
    return pd.DataFrame(rows).sort_values(["variant", "race_date"]).reset_index(drop=True)


def summarize(day_detail: pd.DataFrame) -> pd.DataFrame:
    rows = []
    top5_total = float(day_detail[day_detail["variant"].eq("pre_rolling_top5")]["selected_count_product"].sum())
    for variant, g in day_detail.groupby("variant", sort=False):
        hit = g["hit_day"].astype(bool)
        tickets = pd.to_numeric(g["selected_count_product"], errors="coerce")
        rows.append(
            {
                "variant": variant,
                "year": "ALL",
                "win5_days": int(len(g)),
                "full_win5_days": int(g["full_win5_race_count_flag"].astype(bool).sum()),
                "hit_days": int(hit.sum()),
                "hit_day_rate": float(hit.mean()) if len(g) else np.nan,
                "total_ticket_count": int(tickets.sum()),
                "avg_ticket_count_per_day": float(tickets.mean()),
                "median_ticket_count_per_day": float(tickets.median()),
                "ticket_reduction_rate": 1.0 - float(tickets.sum()) / top5_total if top5_total else np.nan,
                "missed_days_vs_top5": int(g["missed_day_vs_top5"].astype(bool).sum()),
                "rescued_days_vs_top3": int(g["rescued_day_vs_top3"].astype(bool).sum()),
                "per_race_avg_count": per_race_avg_count(g),
                "avg_evaluated_race_count": float(g["evaluated_race_count"].mean()),
            }
        )
        for year, gy in g.groupby("year"):
            h = gy["hit_day"].astype(bool)
            t = pd.to_numeric(gy["selected_count_product"], errors="coerce")
            top5_y = float(day_detail[day_detail["variant"].eq("pre_rolling_top5") & day_detail["year"].eq(year)]["selected_count_product"].sum())
            rows.append(
                {
                    "variant": variant,
                    "year": str(int(year)),
                    "win5_days": int(len(gy)),
                    "full_win5_days": int(gy["full_win5_race_count_flag"].astype(bool).sum()),
                    "hit_days": int(h.sum()),
                    "hit_day_rate": float(h.mean()) if len(gy) else np.nan,
                    "total_ticket_count": int(t.sum()),
                    "avg_ticket_count_per_day": float(t.mean()),
                    "median_ticket_count_per_day": float(t.median()),
                    "ticket_reduction_rate": 1.0 - float(t.sum()) / top5_y if top5_y else np.nan,
                    "missed_days_vs_top5": int(gy["missed_day_vs_top5"].astype(bool).sum()),
                    "rescued_days_vs_top3": int(gy["rescued_day_vs_top3"].astype(bool).sum()),
                    "per_race_avg_count": per_race_avg_count(gy),
                    "avg_evaluated_race_count": float(gy["evaluated_race_count"].mean()),
                }
            )
    return pd.DataFrame(rows)


def missed_reason(g: pd.DataFrame, top5_hit: bool, hit_day: bool) -> str:
    if hit_day:
        return ""
    if top5_hit:
        lost = g[g["lost_vs_top5"].astype(bool)]
        if lost.empty:
            return "missed_vs_top5_without_explicit_lost_race"
        parts = []
        for _, row in lost.iterrows():
            parts.append(
                f"{row['race_id']} SAFE_TOP3 trimmed winner; rule={row.get('selected_rule', '')}; winner={row.get('winner_name', '')}"
            )
        return " | ".join(parts)
    missed = g[~g["hit"].astype(bool)]
    return "top5_reference_also_missed: " + "|".join(missed["race_id"].astype(str).tolist())


def per_race_avg_count(g: pd.DataFrame) -> float:
    counts = []
    for text in g["selected_counts"].astype(str):
        counts.extend([int(x) for x in text.split("|") if x.strip()])
    return float(np.mean(counts)) if counts else np.nan


def product(values: list[int]) -> int:
    if not values:
        return 0
    return int(reduce(mul, values, 1))


def render(summary: pd.DataFrame, day_detail: pd.DataFrame) -> str:
    all_rows = summary[summary["year"].eq("ALL")].copy()
    by_year = summary[~summary["year"].eq("ALL")].copy()
    missed = day_detail[
        day_detail["variant"].eq("switch_policy_v3")
        & day_detail["missed_day_vs_top5"].astype(bool)
    ].copy()
    count_dist = (
        day_detail.groupby(["variant", "selected_count_product"])
        .size()
        .reset_index(name="days")
        .sort_values(["variant", "selected_count_product"])
    )
    return "\n".join(
        [
            "# WIN5 Ticket Compression Backtest - Pre-only",
            "",
            "Market/current odds columns are not used. This report uses strict pre-only walk-forward race decisions for official comparable years 2023-2025.",
            "",
            "Important data note: the current official comparable dataset contains 273 evaluated races across 184 dates, with 1-2 evaluated races per date. Therefore ticket products are calculated over the available evaluated races on each date, not full five-race WIN5 slates.",
            "",
            "## Overall Comparison",
            "",
            all_rows.to_markdown(index=False),
            "",
            "## By Year",
            "",
            by_year.to_markdown(index=False),
            "",
            "## Ticket Count Distribution",
            "",
            count_dist.to_markdown(index=False),
            "",
            "## Missed Days Vs Top5",
            "",
            render_missed(missed),
            "",
            "## Final Judgment",
            "",
            render_judgment(all_rows),
        ]
    )


def render_missed(missed: pd.DataFrame) -> str:
    if missed.empty:
        return "- switch_policy_v3 has no missed days versus pre_rolling_top5 on the official comparable race-date set."
    cols = [
        "race_date",
        "race_ids",
        "race_names",
        "selected_counts",
        "selected_count_product",
        "safe_top3_race_ids",
        "lost_vs_top5_race_ids",
        "miss_reason",
    ]
    return missed[[c for c in cols if c in missed.columns]].to_markdown(index=False)


def render_judgment(all_rows: pd.DataFrame) -> str:
    top5 = all_rows[all_rows["variant"].eq("pre_rolling_top5")].iloc[0]
    v3 = all_rows[all_rows["variant"].eq("switch_policy_v3")].iloc[0]
    lines = [
        f"- pre_rolling_top5: hit_day_rate={top5['hit_day_rate']:.4f}, avg_ticket_count_per_day={top5['avg_ticket_count_per_day']:.2f}, total_ticket_count={int(top5['total_ticket_count'])}.",
        f"- switch_policy_v3: hit_day_rate={v3['hit_day_rate']:.4f}, avg_ticket_count_per_day={v3['avg_ticket_count_per_day']:.2f}, total_ticket_count={int(v3['total_ticket_count'])}, reduction={v3['ticket_reduction_rate']:.4f}, missed_days_vs_top5={int(v3['missed_days_vs_top5'])}.",
    ]
    if int(v3["missed_days_vs_top5"]) == 0:
        lines.append("- On the available official comparable race-date set, switch_policy_v3 preserves top5 day hits while reducing ticket count.")
    else:
        lines.append("- Some top5-hit days are still lost; inspect win5_ticket_compression_detail.csv for SAFE_TOP3 race causes.")
    lines.append("- This is not a full five-race WIN5 slate evaluation because the strict pre-only comparable dataset does not include five evaluated races per date.")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())

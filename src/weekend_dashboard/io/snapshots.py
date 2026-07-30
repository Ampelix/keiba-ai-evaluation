from __future__ import annotations

import os
import json
import subprocess
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
from sqlalchemy import create_engine, text

from ..config import WeekendDashboardConfig


MARKET_SNAPSHOT_VERSION = "market_snapshot_v1_2026_05_31"
DISTANCE_RISK_SNAPSHOT_VERSION = "distance_risk_snapshot_v2_2026_05_31"


def _load_dotenv(root: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    env_path = root / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if "=" not in line or line.strip().startswith("#"):
                continue
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip().strip("'\"")
            os.environ.setdefault(key.strip(), values[key.strip()])
    return values


def _non_missing(series: pd.Series) -> pd.Series:
    return ~(series.isna() | series.astype(str).str.strip().isin(["", "nan", "None", "unknown", "missing", "0", "0.0"]))


def _snapshot_phase(cfg: WeekendDashboardConfig) -> str:
    stem = cfg.stem
    name = cfg.market_snapshot_csv.name
    prefix = f"market_snapshot_{stem}_"
    suffix = ".csv"
    if name.startswith(prefix) and name.endswith(suffix):
        return name[len(prefix) : -len(suffix)]
    return "default"


def _safe_url_parts(url: str | None) -> dict[str, object]:
    if not url:
        return {"exists": False, "scheme": "", "host": "", "port": "", "dbname": ""}
    try:
        parsed = urlparse(url)
        dbname = parsed.path.lstrip("/").split("/", 1)[0] if parsed.path else ""
        return {
            "exists": True,
            "scheme": parsed.scheme,
            "host": parsed.hostname or "",
            "port": parsed.port or "",
            "dbname": dbname,
            "username_set": bool(parsed.username),
            "password_set": bool(parsed.password),
        }
    except Exception:
        return {"exists": True, "parse_failed": True, "scheme": "", "host": "", "port": "", "dbname": ""}


def _mask_probe_text(value: object) -> str:
    text_value = str(value)
    for raw in [os.getenv("DATABASE_URL", ""), os.getenv("PSQL_URL", "")]:
        if raw:
            text_value = text_value.replace(raw, "[masked-db-url]")
    return text_value


def _base_snapshot_rows(frame: pd.DataFrame, cfg: WeekendDashboardConfig) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "race_id": frame["target_race_id"].astype(str),
            "race_date": frame.get("race_date", ""),
            "race_name": frame.get("race_name", frame.get("race", "")),
            "horse_id": frame["horse_id"].astype(str),
            "horse_name": frame.get("horse_name", ""),
            "horse_no": frame.get("horse_no", ""),
            "frame_no": frame.get("frame_no", ""),
            "jockey": frame.get("jockey", ""),
        }
    )
    if "race_date" not in frame.columns:
        out["race_date"] = out["race_id"].map(lambda rid: cfg.start_date if str(rid)[8:10] == "11" else cfg.end_date if str(rid)[8:10] == "12" else "")
    return out


def _query_market_from_db(race_ids: list[str], database_url: str | None) -> tuple[pd.DataFrame, str]:
    if not database_url:
        return pd.DataFrame(), "database_url_not_configured"
    try:
        engine = create_engine(database_url, future=True, connect_args={"connect_timeout": 2})
        placeholders = ", ".join(f":r{i}" for i in range(len(race_ids)))
        params = {f"r{i}": rid for i, rid in enumerate(race_ids)}
        candidates = [
            (
                "v_target_horse_combined_strength",
                f"""
                select target_race_id as race_id, horse_id, horse_name, horse_no, frame_no, null::text as jockey, odds, popularity,
                       null::text as source_record_key, null::timestamp as fetched_at
                from v_target_horse_combined_strength
                where target_race_id in ({placeholders})
                """,
            ),
            (
                "jv_race_entries",
                f"""
                select race_id, horse_id, horse_name, horse_no, frame_no, jockey, odds, popularity,
                       source_record_key, fetched_at
                from jv_race_entries
                where race_id in ({placeholders})
                """,
            ),
            (
                "v_entries",
                f"""
                select race_id, horse_id, horse_name, horse_no, frame_no, null::text as jockey, odds, popularity,
                       null::text as source_record_key, null::timestamp as fetched_at
                from v_entries
                where race_id in ({placeholders})
                """,
            ),
        ]
        with engine.connect() as conn:
            for source, sql in candidates:
                try:
                    df = pd.read_sql(text(sql), conn, params=params)
                except Exception:
                    conn.rollback()
                    continue
                has_market_values = False
                if not df.empty and {"odds", "popularity"}.intersection(df.columns):
                    odds_values = pd.to_numeric(df.get("odds"), errors="coerce") if "odds" in df.columns else pd.Series(dtype=float)
                    popularity_values = (
                        pd.to_numeric(df.get("popularity"), errors="coerce") if "popularity" in df.columns else pd.Series(dtype=float)
                    )
                    has_market_values = bool(odds_values.notna().any() or popularity_values.notna().any())
                if has_market_values:
                    df["odds_source"] = f"db:{source}"
                    df["db_table_source"] = source
                    df["fetch_run_id"] = df.get("source_record_key", pd.Series("unknown", index=df.index)).fillna("unknown")
                    return df, f"db_source_used:{source}"
        return pd.DataFrame(), "db_connected_no_market_rows"
    except Exception as exc:
        return pd.DataFrame(), f"db_unavailable:{type(exc).__name__}"


def _read_text_any_encoding(path: Path) -> str:
    data = path.read_bytes()
    for encoding in ["utf-8", "cp932", "euc-jp", "latin-1"]:
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="ignore")


def _load_market_from_raw_html(race_ids: list[str]) -> tuple[pd.DataFrame, str]:
    try:
        from scripts.fetch_netkeiba_shutuba import parse_shutuba
    except Exception as exc:
        return pd.DataFrame(), f"raw_html_parser_unavailable:{type(exc).__name__}"
    rows: list[pd.DataFrame] = []
    checked = 0
    for race_id in race_ids:
        path = Path("data/raw_html/target_race") / f"{race_id}_shutuba.html"
        if not path.exists():
            continue
        checked += 1
        try:
            parsed = parse_shutuba(_read_text_any_encoding(path))
        except Exception:
            continue
        if parsed.empty:
            continue
        parsed["race_id"] = str(race_id)
        parsed["odds_source"] = f"raw_html:{path}"
        rows.append(parsed)
    if not rows:
        return pd.DataFrame(), f"raw_html_no_parseable_files:checked={checked}"
    out = pd.concat(rows, ignore_index=True)
    return out, f"raw_html_files_checked={checked}"


def _iter_jsonl_records(paths: list[Path]):
    for path in paths:
        try:
            handle = path.open(encoding="utf-8-sig", errors="replace")
        except Exception:
            continue
        try:
            fallback_ts = datetime.fromtimestamp(path.stat().st_mtime)
            for line in handle:
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line.lstrip("\ufeff"))
                except json.JSONDecodeError:
                    continue
                obj["_source_path"] = str(path)
                obj["_fallback_fetched_at"] = fallback_ts
                yield obj
        finally:
            handle.close()


def _load_market_from_jvlink_raw(race_ids: list[str]) -> tuple[pd.DataFrame, str]:
    try:
        from scripts.import_jvlink_normalized import parse_o1
    except Exception as exc:
        return pd.DataFrame(), f"jvlink_o1_parser_unavailable:{type(exc).__name__}"
    race_set = {str(rid) for rid in race_ids}
    paths = sorted(Path("reports/jvlink/raw").glob("RTODDS_*.jsonl"))
    rows: list[dict[str, object]] = []
    checked = 0
    for rec in _iter_jsonl_records(paths):
        if rec.get("record_spec") != "O1":
            continue
        checked += 1
        raw_text = str(rec.get("raw_text") or "")
        if not raw_text:
            continue
        fetched_at = rec.get("_fallback_fetched_at")
        for parsed in parse_o1(raw_text, str(rec.get("record_key") or ""), fetched_at):
            if str(parsed.get("race_id")) not in race_set:
                continue
            parsed["odds_source"] = f"jvlink_raw_o1:{rec.get('_source_path')}"
            parsed["source_path"] = rec.get("_source_path")
            rows.append(parsed)
    if not rows:
        return pd.DataFrame(), f"jvlink_raw_o1_no_matching_rows:files={len(paths)} records={checked}"
    out = pd.DataFrame(rows)
    out["race_id"] = out["race_id"].astype(str)
    out["horse_no"] = out["horse_no"].astype(str).str.lstrip("0").replace("", pd.NA)
    out["odds"] = pd.to_numeric(out["odds"], errors="coerce")
    out["popularity"] = pd.to_numeric(out["popularity"], errors="coerce")
    out["fetched_at"] = pd.to_datetime(out["fetched_at"], errors="coerce")
    out["data_priority"] = pd.to_numeric(out.get("data_priority"), errors="coerce").fillna(-1)
    out = (
        out.sort_values(["race_id", "horse_no", "data_priority", "fetched_at"], ascending=[True, True, False, False])
        .drop_duplicates(["race_id", "horse_no"], keep="first")
        .reset_index(drop=True)
    )
    out["jvlink_sync_run_id"] = out.get("source_record_key", pd.Series("unknown", index=out.index)).fillna("unknown")
    out["fetch_run_id"] = out["jvlink_sync_run_id"]
    out["db_table_source"] = ""
    return out, f"jvlink_raw_o1_rows={len(out)} files={len(paths)} records={checked}"


def build_market_snapshot(frame: pd.DataFrame, shutuba: pd.DataFrame | None, cfg: WeekendDashboardConfig) -> tuple[pd.DataFrame, dict[str, object]]:
    base = _base_snapshot_rows(frame, cfg)
    base["canonical_race_id"] = base["race_id"].astype(str)
    base["odds"] = pd.NA
    base["popularity"] = pd.NA
    base["odds_source"] = "missing"
    base["odds_snapshot_at"] = "unknown"
    base["popularity_snapshot_at"] = "unknown"
    base["shutuba_fetch_run_id"] = f"shutuba_{cfg.stem}_local_csv"
    base["jvlink_sync_run_id"] = "unknown"
    base["fetch_run_id"] = "unknown"
    base["db_table_source"] = ""
    base["market_snapshot_phase"] = _snapshot_phase(cfg)
    base["market_snapshot_status"] = "source_missing"
    base["market_snapshot_version"] = MARKET_SNAPSHOT_VERSION
    report: dict[str, object] = {
        "db_status": "not_attempted",
        "jvlink_raw_status": "not_attempted",
        "raw_html_status": "not_attempted",
        "source_used": "none",
        "join_key": "race_id+horse_id",
        "shutuba_has_market_columns": bool(shutuba is not None and {"odds", "popularity"}.intersection(shutuba.columns)),
    }

    phase = _snapshot_phase(cfg)
    race_ids = sorted(base["race_id"].dropna().astype(str).unique().tolist())
    db_market, db_status = _query_market_from_db(race_ids, cfg.database_url or cfg.psql_url)
    report["db_status"] = db_status
    jvlink_market = pd.DataFrame()
    raw_market = pd.DataFrame()
    if phase != "db":
        jvlink_market, jvlink_status = _load_market_from_jvlink_raw(race_ids)
        report["jvlink_raw_status"] = jvlink_status
    if phase not in {"db", "jvlink"}:
        raw_market, raw_status = _load_market_from_raw_html(race_ids)
        report["raw_html_status"] = raw_status

    sources: list[tuple[str, pd.DataFrame]] = []
    if phase not in {"db", "jvlink"} and shutuba is not None and not shutuba.empty and {"odds", "popularity"}.intersection(shutuba.columns):
        s = shutuba.copy()
        s["race_id"] = s.get("target_race_id", s.get("race_id", "")).astype(str)
        s["horse_id"] = s["horse_id"].astype(str)
        s["odds_source"] = "golden_shutuba_csv"
        sources.append(("golden_shutuba_csv", s))
    if phase != "jvlink" and not db_market.empty:
        db_market = db_market.copy()
        db_market["race_id"] = db_market["race_id"].astype(str)
        db_market["horse_id"] = db_market["horse_id"].astype(str)
        sources.append(("db", db_market))
    if phase != "db" and not jvlink_market.empty:
        jvlink_market = jvlink_market.copy()
        jvlink_market["race_id"] = jvlink_market["race_id"].astype(str)
        sources.append(("jvlink_raw_o1", jvlink_market))
    if phase not in {"db", "jvlink"} and not raw_market.empty:
        raw_market = raw_market.copy()
        raw_market["race_id"] = raw_market["race_id"].astype(str)
        raw_market["horse_id"] = raw_market["horse_id"].astype(str)
        sources.append(("raw_html", raw_market))

    for source_name, source in sources:
        source = source.copy()
        if "horse_id" in source.columns:
            source["horse_id"] = source["horse_id"].astype(str)
        if "horse_no" in source.columns:
            source["horse_no"] = source["horse_no"].astype(str).str.lstrip("0")
        base["horse_no_join"] = base["horse_no"].astype(str).str.lstrip("0")
        join_left = ["race_id", "horse_id"] if "horse_id" in source.columns and source["horse_id"].notna().any() else ["race_id", "horse_no_join"]
        source_key = source.rename(columns={"horse_no": "horse_no_join"}) if join_left == ["race_id", "horse_no_join"] else source
        keep = [
            c
            for c in [
                "race_id",
                "horse_id",
                "horse_no_join",
                "horse_name",
                "odds",
                "popularity",
                "odds_source",
                "fetched_at",
                "fetch_run_id",
                "jvlink_sync_run_id",
                "db_table_source",
            ]
            if c in source_key.columns
        ]
        merged = base.merge(source_key[keep], on=join_left, how="left", suffixes=("", "_src"))
        for col in ["odds", "popularity", "odds_source", "fetch_run_id", "jvlink_sync_run_id", "db_table_source"]:
            alt = f"{col}_src"
            if alt not in merged.columns:
                continue
            needs = ~_non_missing(merged[col])
            has_alt = _non_missing(merged[alt])
            merged[col] = merged[col].where(~(needs & has_alt), merged[alt])
        if "fetched_at" in merged.columns:
            has_fetch = pd.to_datetime(merged["fetched_at"], errors="coerce").notna()
            fetched_text = pd.to_datetime(merged["fetched_at"], errors="coerce").astype(str).replace("NaT", "unknown")
            needs_snapshot = merged["odds_snapshot_at"].astype(str).eq("unknown")
            merged["odds_snapshot_at"] = merged["odds_snapshot_at"].where(~(needs_snapshot & has_fetch), fetched_text)
            merged["popularity_snapshot_at"] = merged["popularity_snapshot_at"].where(~(needs_snapshot & has_fetch), fetched_text)
        base = merged[[c for c in base.columns]]
        if pd.to_numeric(base["odds"], errors="coerce").notna().any() or pd.to_numeric(base["popularity"], errors="coerce").notna().any():
            report["source_used"] = source_name
            break

    base["odds"] = pd.to_numeric(base["odds"], errors="coerce")
    base["popularity"] = pd.to_numeric(base["popularity"], errors="coerce")
    has_odds = base["odds"].notna()
    has_pop = base["popularity"].notna()
    base["market_snapshot_status"] = "source_missing"
    base.loc[has_odds & has_pop, "market_snapshot_status"] = "ok"
    base.loc[has_odds & ~has_pop, "market_snapshot_status"] = "popularity_missing"
    if phase == "db" and not (has_odds | has_pop).any():
        base["market_snapshot_status"] = "db_value_missing" if db_status.startswith(("db_connected", "db_source_used")) else "db_unavailable"
    if phase == "jvlink" and not (has_odds | has_pop).any():
        base["market_snapshot_status"] = "source_missing"
    report["odds_non_missing"] = int(base["odds"].notna().sum())
    report["popularity_non_missing"] = int(base["popularity"].notna().sum())
    return base.drop(columns=["horse_no_join"], errors="ignore"), report


def _load_target_race_meta_from_jvlink_raw(race_ids: list[str]) -> tuple[pd.DataFrame, str]:
    try:
        from scripts.import_jvlink_normalized import parse_ra
    except Exception as exc:
        return pd.DataFrame(), f"jvlink_ra_parser_unavailable:{type(exc).__name__}"
    race_set = {str(rid) for rid in race_ids}
    paths = sorted(Path("reports/jvlink/raw").glob("RACE_*.jsonl"))
    rows: list[dict[str, object]] = []
    checked = 0
    for rec in _iter_jsonl_records(paths):
        if rec.get("record_spec") != "RA":
            continue
        checked += 1
        raw_text = str(rec.get("raw_text") or "")
        if not raw_text:
            continue
        parsed = parse_ra(raw_text, str(rec.get("record_key") or ""), rec.get("_fallback_fetched_at"))
        if str(parsed.get("race_id")) not in race_set:
            continue
        parsed["distance_risk_source"] = f"jvlink_raw_ra:{rec.get('_source_path')}"
        rows.append(parsed)
    if not rows:
        return pd.DataFrame(), f"jvlink_raw_ra_no_matching_rows:files={len(paths)} records={checked}"
    out = pd.DataFrame(rows)
    out["race_id"] = out["race_id"].astype(str)
    out = out.sort_values(["race_id", "data_priority", "fetched_at"], ascending=[True, False, False]).drop_duplicates("race_id")
    return out, f"jvlink_raw_ra_rows={len(out)} files={len(paths)} records={checked}"


def _query_distance_history_from_db(frame: pd.DataFrame, cfg: WeekendDashboardConfig) -> tuple[pd.DataFrame, str]:
    url = cfg.database_url or cfg.psql_url
    if not url:
        return pd.DataFrame(), "database_url_not_configured"
    race_ids = sorted(frame["target_race_id"].astype(str).unique())
    try:
        engine = create_engine(url, future=True, connect_args={"connect_timeout": 2})
        placeholders = ", ".join(f":r{i}" for i in range(len(race_ids)))
        params = {f"r{i}": rid for i, rid in enumerate(race_ids)}
        sql = text(
            f"""
            with targets as (
                select distinct t.target_race_id, t.horse_id, m.distance as target_distance,
                       coalesce(m.race_date, tm.race_date) as target_race_date
                from target_race_entries t
                left join jv_race_metadata m on m.race_id = t.target_race_id
                left join target_race_metadata tm on tm.target_race_id = t.target_race_id
                where t.target_race_id in ({placeholders})
            ),
            past as (
                select t.target_race_id as race_id, t.horse_id, t.target_distance,
                       v.distance, v.race_date,
                       row_number() over (partition by t.target_race_id, t.horse_id order by v.race_date desc nulls last, v.race_id desc) as rn
                from targets t
                left join v_entries v
                  on v.horse_id = t.horse_id
                 and v.distance is not null
                 and v.race_id <> t.target_race_id
                 and (t.target_race_date is null or v.race_date is null or v.race_date < t.target_race_date)
            )
            select race_id, horse_id, max(target_distance) as target_distance,
                   max(distance) filter (where rn = 1) as last1_distance,
                   avg(distance) filter (where rn <= 3) as last3_avg_distance,
                   count(distance) filter (where abs(distance - target_distance) = 0) as same_distance_count,
                   count(distance) filter (where abs(distance - target_distance) <= 200) as near_distance_count,
                   max(distance) as max_past_distance,
                   min(distance) as min_past_distance
            from past
            group by race_id, horse_id
            """
        )
        with engine.connect() as conn:
            return pd.read_sql(sql, conn, params=params), "db:v_entries_distance_history"
    except Exception as exc:
        return pd.DataFrame(), f"db_unavailable:{type(exc).__name__}"


def build_distance_risk_snapshot(frame: pd.DataFrame, cfg: WeekendDashboardConfig) -> tuple[pd.DataFrame, dict[str, object]]:
    base = _base_snapshot_rows(frame, cfg)
    race_ids = sorted(base["race_id"].astype(str).unique())
    meta, meta_status = _load_target_race_meta_from_jvlink_raw(race_ids)
    if not meta.empty:
        base = base.merge(meta[["race_id", "distance", "distance_risk_source"]], on="race_id", how="left")
        base = base.rename(columns={"distance": "target_distance"})
    else:
        base["target_distance"] = pd.NA
        base["distance_risk_source"] = "missing"
    history, history_status = _query_distance_history_from_db(frame, cfg)
    if not history.empty:
        history["race_id"] = history["race_id"].astype(str)
        history["horse_id"] = history["horse_id"].astype(str)
        base = base.merge(history, on=["race_id", "horse_id"], how="left", suffixes=("", "_hist"))
        if "target_distance_hist" in base.columns:
            base["target_distance"] = pd.to_numeric(base["target_distance"], errors="coerce").fillna(pd.to_numeric(base["target_distance_hist"], errors="coerce"))
            base = base.drop(columns=["target_distance_hist"])
    for col in ["last1_distance", "last3_avg_distance", "same_distance_count", "near_distance_count", "max_past_distance", "min_past_distance"]:
        if col not in base.columns:
            base[col] = pd.NA
    target = pd.to_numeric(base["target_distance"], errors="coerce")
    last1 = pd.to_numeric(base["last1_distance"], errors="coerce")
    last3 = pd.to_numeric(base["last3_avg_distance"], errors="coerce")
    max_past = pd.to_numeric(base["max_past_distance"], errors="coerce")
    min_past = pd.to_numeric(base["min_past_distance"], errors="coerce")
    base["distance_extension"] = (target - last1).where(target.notna() & last1.notna())
    base["distance_shortening"] = (last1 - target).where(target.notna() & last1.notna())
    base["distance_unknown_flag"] = target.isna() | max_past.isna()

    known = target.notna() & max_past.notna()
    extension_over_max = (target - max_past).clip(lower=0)
    last3_gap = (target - last3).clip(lower=0)
    same = pd.to_numeric(base["same_distance_count"], errors="coerce").fillna(0)
    near = pd.to_numeric(base["near_distance_count"], errors="coerce").fillna(0)
    risk = pd.Series(0.20, index=base.index, dtype=float)
    risk = risk.where(base["distance_unknown_flag"], 0.08)
    risk = risk + (extension_over_max / 800.0).clip(0, 0.45).fillna(0)
    risk = risk + (last3_gap / 1000.0).clip(0, 0.25).fillna(0)
    risk = risk - (same.clip(0, 3) * 0.04) - (near.clip(0, 5) * 0.025)
    base["distance_risk_score"] = risk.clip(0, 1)
    base["distance_cut_flag"] = known & (extension_over_max >= 400) & (near <= 1)
    base["distance_risk_reason"] = "past_distance_missing; target_distance_known"
    base.loc[target.isna(), "distance_risk_reason"] = "target_and_past_distance_missing"
    base.loc[known & base["distance_cut_flag"], "distance_risk_reason"] = "large_extension_beyond_past_max_and_low_near_distance_experience"
    base.loc[known & ~base["distance_cut_flag"] & (same >= 1), "distance_risk_reason"] = "same_distance_experience_present"
    base.loc[known & ~base["distance_cut_flag"] & (same < 1) & (near >= 2), "distance_risk_reason"] = "near_distance_experience_present"
    base["distance_risk_source"] = base["distance_risk_source"].where(base["distance_risk_source"].ne("missing"), history_status)
    base["distance_risk_version"] = DISTANCE_RISK_SNAPSHOT_VERSION
    report: dict[str, object] = {"source_used": "generated_from_jvlink_ra_and_db_history", "join_key": "race_id+horse_id", "candidate_files_checked": [], "target_meta_status": meta_status, "history_status": history_status}

    candidates = [
        Path("reports/race_diagnosis/distance_filter/distance_filter_target_races_2025_exact/distance_filter_2025_detail.csv"),
        Path("reports/race_diagnosis/distance_filter/distance_filter_target_races_2025_v2/distance_filter_2025_detail.csv"),
        Path("reports/race_diagnosis/distance_filter/distance_filter_target_races_2025/distance_filter_2025_detail.csv"),
    ]
    race_ids = set(base["race_id"].astype(str))
    for path in candidates:
        report["candidate_files_checked"].append(str(path))
        if not path.exists():
            continue
        detail = pd.read_csv(path, dtype={"race_id": str, "horse_id": str})
        if "race_id" not in detail.columns or not (race_ids & set(detail["race_id"].astype(str))):
            continue
        keep = [c for c in ["race_id", "horse_id", "distance_risk_score", "distance_cut_flag", "distance_cut_reason"] if c in detail.columns]
        merged = base.merge(detail[keep], on=["race_id", "horse_id"], how="left", suffixes=("", "_src"))
        if "distance_risk_score_src" in merged.columns:
            has_risk = pd.to_numeric(merged["distance_risk_score_src"], errors="coerce").notna()
            merged["distance_risk_score"] = merged["distance_risk_score"].where(~has_risk, pd.to_numeric(merged["distance_risk_score_src"], errors="coerce") / 100.0)
            merged["distance_risk_source"] = merged["distance_risk_source"].where(~has_risk, str(path))
            if "distance_cut_flag_src" in merged.columns:
                merged["distance_cut_flag"] = merged["distance_cut_flag"].where(~has_risk, merged["distance_cut_flag_src"])
            if "distance_cut_reason" in merged.columns:
                merged["distance_risk_reason"] = merged["distance_risk_reason"].where(~has_risk, merged["distance_cut_reason"])
        base = merged[[c for c in base.columns]]
        if pd.to_numeric(base["distance_risk_score"], errors="coerce").notna().any():
            report["source_used"] = str(path)
            break

    report["distance_risk_non_missing"] = int(pd.to_numeric(base["distance_risk_score"], errors="coerce").notna().sum())
    report["distance_cut_non_missing"] = int(_non_missing(base["distance_cut_flag"]).sum())
    return base, report


def join_market_snapshot(frame: pd.DataFrame, snapshot: pd.DataFrame) -> pd.DataFrame:
    if snapshot.empty:
        return frame
    out = frame.copy()
    out["target_race_id"] = out["target_race_id"].astype(str)
    out["horse_id"] = out["horse_id"].astype(str)
    snap = snapshot.copy()
    snap["race_id"] = snap["race_id"].astype(str)
    snap["horse_id"] = snap["horse_id"].astype(str)
    keep = [
        "race_id",
        "horse_id",
        "odds",
        "popularity",
        "odds_source",
        "odds_snapshot_at",
        "popularity_snapshot_at",
        "market_snapshot_phase",
        "market_snapshot_status",
        "db_table_source",
        "fetch_run_id",
        "shutuba_fetch_run_id",
        "jvlink_sync_run_id",
    ]
    merged = out.merge(snap[[c for c in keep if c in snap.columns]], left_on=["target_race_id", "horse_id"], right_on=["race_id", "horse_id"], how="left", suffixes=("", "_market"))
    for col in ["odds", "popularity", "odds_source", "odds_snapshot_at", "popularity_snapshot_at", "market_snapshot_phase", "market_snapshot_status", "db_table_source", "fetch_run_id", "shutuba_fetch_run_id", "jvlink_sync_run_id"]:
        alt = f"{col}_market"
        if alt not in merged.columns:
            continue
        base = merged[col] if col in merged.columns else pd.Series(pd.NA, index=merged.index)
        needs = ~_non_missing(base)
        has_alt = _non_missing(merged[alt])
        merged[col] = base.where(~(needs & has_alt), merged[alt])
    return merged.drop(columns=["race_id"], errors="ignore")


def join_distance_risk_snapshot(frame: pd.DataFrame, snapshot: pd.DataFrame) -> pd.DataFrame:
    if snapshot.empty:
        return frame
    out = frame.copy()
    out["target_race_id"] = out["target_race_id"].astype(str)
    out["horse_id"] = out["horse_id"].astype(str)
    snap = snapshot.copy()
    snap["race_id"] = snap["race_id"].astype(str)
    snap["horse_id"] = snap["horse_id"].astype(str)
    keep = [
        "race_id",
        "horse_id",
        "target_distance",
        "last1_distance",
        "last3_avg_distance",
        "same_distance_count",
        "near_distance_count",
        "max_past_distance",
        "min_past_distance",
        "distance_extension",
        "distance_shortening",
        "distance_unknown_flag",
        "distance_risk_score",
        "distance_cut_flag",
        "distance_risk_reason",
        "distance_risk_source",
        "distance_risk_version",
    ]
    merged = out.merge(snap[[c for c in keep if c in snap.columns]], left_on=["target_race_id", "horse_id"], right_on=["race_id", "horse_id"], how="left", suffixes=("", "_distance"))
    for col in [c for c in keep if c not in ["race_id", "horse_id"]]:
        alt = f"{col}_distance"
        if alt not in merged.columns:
            continue
        base = merged[col] if col in merged.columns else pd.Series(pd.NA, index=merged.index)
        needs = ~_non_missing(base)
        if col == "distance_risk_score":
            needs = pd.to_numeric(base, errors="coerce").isna()
            has_alt = pd.to_numeric(merged[alt], errors="coerce").notna()
        else:
            has_alt = _non_missing(merged[alt])
        merged[col] = base.where(~(needs & has_alt), merged[alt])
    return merged.drop(columns=["race_id"], errors="ignore")


def db_connection_audit(root: Path) -> dict[str, object]:
    env_values = _load_dotenv(root)
    audit: dict[str, object] = {
        "env_database_url": _safe_url_parts(env_values.get("DATABASE_URL", os.getenv("DATABASE_URL", ""))),
        "env_psql_url": _safe_url_parts(env_values.get("PSQL_URL", os.getenv("PSQL_URL", ""))),
        "pg_env": {
            "PGHOST": os.getenv("PGHOST", ""),
            "PGPORT": os.getenv("PGPORT", ""),
            "PGDATABASE": os.getenv("PGDATABASE", ""),
            "PGUSER_set": bool(os.getenv("PGUSER", "")),
        },
    }
    commands = {
        "pg_isready_5432": ["pg_isready", "-h", "localhost", "-p", "5432", "-d", "keiba"],
        "pg_isready_5433": ["pg_isready", "-h", "localhost", "-p", "5433", "-d", "keiba"],
        "pg_lsclusters": ["pg_lsclusters"],
        "docker_ps": ["docker", "ps", "--format", "{{.Names}}\t{{.Status}}\t{{.Ports}}"],
        "podman_ps": ["podman", "ps", "--format", "{{.Names}}\t{{.Status}}\t{{.Ports}}"],
    }
    for name, cmd in commands.items():
        try:
            res = subprocess.run(cmd, cwd=root, check=False, capture_output=True, text=True, timeout=5)
            audit[name] = {
                "returncode": res.returncode,
                "stdout": _mask_probe_text(res.stdout.strip()),
                "stderr": _mask_probe_text(res.stderr.strip()),
            }
        except Exception as exc:
            audit[name] = {"error": _mask_probe_text(f"{type(exc).__name__}: {exc}")}
    return audit

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from . import MODEL_VERSION, SCORE_VERSION


@dataclass(frozen=True)
class WeekendDashboardConfig:
    start_date: str
    end_date: str
    legacy_rank_csv: Path
    legacy_shutuba_csv: Path
    market_snapshot_csv: Path
    distance_risk_snapshot_csv: Path
    v2_rank_csv: Path
    action_layer_csv: Path
    html_output: Path
    static_html_output: Path
    report_dir: Path
    use_existing_market_snapshot: bool = False
    database_url: str | None = None
    psql_url: str | None = None
    model_version: str = MODEL_VERSION
    score_version: str = SCORE_VERSION

    @property
    def stem(self) -> str:
        return f"{self.start_date}_{self.end_date}"


def default_config(start_date: str, end_date: str) -> WeekendDashboardConfig:
    env_path = Path(".env")
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if "=" not in line or line.strip().startswith("#"):
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))
    stem = f"{start_date}_{end_date}"
    return WeekendDashboardConfig(
        start_date=start_date,
        end_date=end_date,
        legacy_rank_csv=Path(f"outputs/golden/weekend/weekend_multidim_rank_{stem}.csv"),
        legacy_shutuba_csv=Path(f"outputs/golden/weekend/weekend_shutuba_{stem}.csv"),
        market_snapshot_csv=Path(f"outputs/weekend/market_snapshot_{stem}.csv"),
        distance_risk_snapshot_csv=Path(f"outputs/weekend/distance_risk_snapshot_{stem}.csv"),
        v2_rank_csv=Path(f"outputs/weekend/weekend_multidim_rank_v2_{stem}.csv"),
        action_layer_csv=Path(f"outputs/weekend/action_layer_input_{stem}.csv"),
        html_output=Path(f"outputs/weekend/weekend_race_dashboard_v2_{stem}.html"),
        static_html_output=Path(f"outputs/weekend/weekend_race_dashboard_v2_{stem}_static.html"),
        report_dir=Path("outputs/reports"),
        database_url=os.getenv("DATABASE_URL"),
        psql_url=os.getenv("PSQL_URL"),
    )

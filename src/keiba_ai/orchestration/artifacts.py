from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape

from keiba_ai.schemas.prediction import PredictionBundle


def save_bundle(bundle: PredictionBundle, base_dir: str | Path) -> tuple[Path, Path]:
    root = Path(base_dir)
    root.mkdir(parents=True, exist_ok=True)
    json_path = root / f"{bundle.prediction_id}.json"
    json_path.write_text(bundle.model_dump_json(indent=2), encoding="utf-8")
    return json_path, render_bundle_html(bundle, root)


def render_bundle_html(bundle: PredictionBundle, base_dir: str | Path) -> Path:
    root = Path(base_dir)
    env = Environment(
        loader=FileSystemLoader(Path(__file__).resolve().parents[1] / "reporting" / "templates"),
        autoescape=select_autoescape(["html", "xml"]),
    )
    template = env.get_template("prediction_report.html.j2")
    html = template.render(bundle=bundle.model_dump(mode="json"))
    output = root / f"{bundle.prediction_id}.html"
    output.write_text(html, encoding="utf-8")
    return output


def save_run_log(logs: list[dict[str, Any]], output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(logs, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return path

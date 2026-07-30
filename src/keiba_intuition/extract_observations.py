from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

from keiba_ai.intuition.documents.build_observation import build_extracted_document
from keiba_ai.intuition.documents.extract_text import build_source_document, extract_text_from_html


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--source-type", default="manual_note")
    parser.add_argument("--artifact-root", default="artifacts/intuition")
    parser.add_argument("--source-url", default=None)
    args = parser.parse_args()

    input_value = args.input
    path = Path(input_value)
    if path.exists():
        raw = path.read_text(encoding="utf-8")
        source_url = args.source_url or f"file://{path.resolve()}"
    else:
        raw = input_value
        source_url = args.source_url or f"manual://{hashlib.sha1(raw.encode('utf-8')).hexdigest()[:12]}"

    title = ""
    text = raw
    if "<html" in raw.lower() or "<body" in raw.lower():
        title, text = extract_text_from_html(raw)
    document = build_source_document(
        source_url=source_url,
        source_type=args.source_type,
        html_or_text=raw,
        title=title,
        summary=text[:280],
    )
    extracted = build_extracted_document(
        source_url=source_url,
        source_domain=urlparse(source_url).netloc or "manual",
        source_type=args.source_type,
        title=document.title,
        text=text,
    )

    root = Path(args.artifact_root)
    root.mkdir(parents=True, exist_ok=True)
    document_frame = pd.DataFrame(
        [
            {
                "document_id": document.content_hash,
                "source_url": str(document.source_url),
                "source_domain": document.source_domain,
                "title": document.title,
                "published_at": document.published_at,
                "fetched_at": document.fetched_at,
                "source_type": document.source_type,
                "content_hash": document.content_hash,
                "summary": extracted.article_summary,
            }
        ]
    )
    observation_frame = pd.DataFrame(
        [
            {
                "document_id": document.content_hash,
                "race_id": obs.race_id,
                "horse_id": obs.horse_id,
                "observation_type": obs.observation_type.value,
                "text": obs.observation_text,
                "confidence": obs.confidence,
                "source_url": str(document.source_url),
                "published_at": document.published_at,
                "time_validity": obs.time_validity.value,
            }
            for obs in extracted.observations
        ]
    )
    document_frame.to_parquet(root / "source_documents.parquet", index=False)
    observation_frame.to_parquet(root / "document_observations.parquet", index=False)
    coverage = pd.DataFrame(
        [
            {
                "documents": len(document_frame),
                "observations": len(observation_frame),
                "race_linked": int(observation_frame["race_id"].notna().sum()) if not observation_frame.empty else 0,
                "horse_linked": int(observation_frame["horse_id"].notna().sum()) if not observation_frame.empty else 0,
                "link_failures": int(((observation_frame["race_id"].isna()) & (observation_frame["horse_id"].isna())).sum()) if not observation_frame.empty else 0,
            }
        ]
    )
    coverage.to_csv(root / "observation_coverage.csv", index=False)


if __name__ == "__main__":
    main()

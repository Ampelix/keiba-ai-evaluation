from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import urlparse

from keiba_ai.intuition.documents.build_observation import build_extracted_document
from keiba_ai.intuition.documents.extract_text import build_source_document, extract_text_from_html
from keiba_ai.intuition.memory.store import IntuitionMemoryStore


def run_ingest_documents(
    *,
    input_jsonl: str,
    memory_path: str,
    output_summary: str,
) -> int:
    store = IntuitionMemoryStore(memory_path)
    rows: list[dict[str, object]] = []
    for line in Path(input_jsonl).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        html_or_text = str(payload.get("html") or payload.get("text") or "")
        title = str(payload.get("title") or "")
        if not title and ("<html" in html_or_text.lower() or "<body" in html_or_text.lower()):
            title, text = extract_text_from_html(html_or_text)
        else:
            text = html_or_text
        source_url = str(payload["source_url"])
        source_type = str(payload.get("source_type", "unknown"))
        source_document = build_source_document(
            source_url=source_url,
            source_type=source_type,
            html_or_text=html_or_text,
            title=title,
            summary=payload.get("summary", ""),
        )
        document_id = store.add_document(source_document)
        extracted = build_extracted_document(
            source_url=source_url,
            source_domain=urlparse(source_url).netloc,
            source_type=source_type,
            title=source_document.title,
            text=text,
        )
        for observation in extracted.observations:
            store.add_observation(observation, document_id=document_id)
        rows.append(
            {
                "document_id": document_id,
                "source_url": source_url,
                "source_domain": source_document.source_domain,
                "title": source_document.title,
                "observation_count": len(extracted.observations),
            }
        )
    store.close()
    Path(output_summary).parent.mkdir(parents=True, exist_ok=True)
    Path(output_summary).write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    return len(rows)

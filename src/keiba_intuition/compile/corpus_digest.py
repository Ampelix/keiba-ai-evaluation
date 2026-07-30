from __future__ import annotations

from collections import Counter
from pathlib import Path

from keiba_intuition.db.repository import IntuitionRepository


def write_corpus_digest(intuition_repo: IntuitionRepository, *, artifact_root: str | Path) -> Path:
    root = Path(artifact_root)
    root.mkdir(parents=True, exist_ok=True)
    observations = intuition_repo.observations_frame()
    jobs = intuition_repo.list_jobs()
    race_digests = intuition_repo.list_race_digests()
    horse_digests = intuition_repo.list_horse_digests()
    corpus_reasoning = intuition_repo.get_corpus_reasoning(scope_type="corpus", scope_id="global") or {}
    type_counter = Counter(observations["observation_type"].astype(str).tolist()) if not observations.empty else Counter()
    linked_races = observations["race_id"].dropna().astype(str).value_counts().head(10) if not observations.empty and "race_id" in observations.columns else []
    linked_horses = observations["horse_id"].dropna().astype(str).value_counts().head(10) if not observations.empty and "horse_id" in observations.columns else []

    lines = [
        "# Intuition Corpus Digest",
        "",
        f"- observations: {len(observations)}",
        f"- job_count: {len(jobs)}",
        f"- race_digests: {len(race_digests)}",
        f"- horse_digests: {len(horse_digests)}",
        f"- corpus_reasoning: {1 if corpus_reasoning else 0}",
        "- observation_types:",
    ]
    if type_counter:
        lines.extend([f"  - {name}: {count}" for name, count in type_counter.most_common()])
    else:
        lines.append("  - none")
    lines.append("- top_races:")
    if hasattr(linked_races, "items"):
        lines.extend([f"  - {race_id}: {count}" for race_id, count in linked_races.items()])
    else:
        lines.append("  - none")
    lines.append("- top_horses:")
    if hasattr(linked_horses, "items"):
        lines.extend([f"  - {horse_id}: {count}" for horse_id, count in linked_horses.items()])
    else:
        lines.append("  - none")
    lines.append("- corpus_theses:")
    llm_reasoning = corpus_reasoning.get("llm_reasoning", {}) if isinstance(corpus_reasoning, dict) else {}
    theses = llm_reasoning.get("theses", []) if isinstance(llm_reasoning, dict) else []
    if isinstance(theses, list) and theses:
        lines.extend([f"  - {str(item)}" for item in theses])
    else:
        lines.append("  - none")

    output_path = root / "intuition_corpus_digest.md"
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path

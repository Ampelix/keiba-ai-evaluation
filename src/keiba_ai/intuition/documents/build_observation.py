from __future__ import annotations

from datetime import UTC, datetime

from keiba_ai.intuition.documents.link_entities import link_entities
from keiba_ai.intuition.documents.summarize_article import summarize_article
from keiba_ai.intuition.schemas import (
    DocumentObservation,
    ExtractedDocument,
    ObservationType,
    TimeValidity,
)

KEYWORD_RULES: list[tuple[list[str], ObservationType, TimeValidity, float]] = [
    (["着順以上", "負けて強し", "スムーズなら", "不利"], ObservationType.BUYABLE_LOSS, TimeValidity.POST_RACE, 0.75),
    (["危険な人気馬", "過剰人気", "飛ぶ", "取りこぼし"], ObservationType.DANGER_FAVORITE, TimeValidity.PRE_RACE, 0.72),
    (["調教良化", "追い切り良好", "気配上昇"], ObservationType.WORKOUT_POSITIVE, TimeValidity.PRE_RACE, 0.68),
    (["展開向く", "条件好転", "距離短縮", "馬場替わり"], ObservationType.CONDITION_NOTE, TimeValidity.PRE_RACE, 0.66),
    (["陣営強気", "勝負気配", "狙ってきた"], ObservationType.INTENT_NOTE, TimeValidity.PRE_RACE, 0.62),
    (["レース回顧", "内容評価", "進路取り"], ObservationType.RACE_REVIEW, TimeValidity.POST_RACE, 0.58),
]


def infer_observations(
    text: str,
    *,
    race_id: str | None = None,
    horse_id: str | None = None,
) -> list[DocumentObservation]:
    observations: list[DocumentObservation] = []
    for keywords, obs_type, validity, confidence in KEYWORD_RULES:
        if any(keyword in text for keyword in keywords):
            observations.append(
                DocumentObservation(
                    race_id=race_id,
                    horse_id=horse_id,
                    observation_type=obs_type,
                    observation_text=text[:160],
                    confidence=confidence,
                    time_validity=validity,
                    evidence_short=", ".join(keywords[:2]),
                    created_at=datetime.now(UTC),
                )
            )
    if observations:
        return observations
    return [
        DocumentObservation(
            race_id=race_id,
            horse_id=horse_id,
            observation_type=ObservationType.UNKNOWN,
            observation_text=text[:160],
            confidence=0.2,
            time_validity=TimeValidity.UNKNOWN,
            evidence_short="no explicit rule matched",
            created_at=datetime.now(UTC),
        )
    ]


def build_extracted_document(
    *,
    source_url: str,
    source_domain: str,
    source_type: str,
    title: str,
    text: str,
    published_at: datetime | None = None,
    horse_catalog: dict[str, str] | None = None,
    race_catalog: dict[str, str] | None = None,
    jockey_catalog: dict[str, str] | None = None,
    trainer_catalog: dict[str, str] | None = None,
) -> ExtractedDocument:
    entities = link_entities(
        text,
        horse_catalog=horse_catalog,
        race_catalog=race_catalog,
        jockey_catalog=jockey_catalog,
        trainer_catalog=trainer_catalog,
    )
    observations = infer_observations(
        text,
        race_id=entities["mentioned_races"][0] if entities["mentioned_races"] else None,
        horse_id=entities["mentioned_horses"][0] if entities["mentioned_horses"] else None,
    )
    return ExtractedDocument(
        title=title,
        published_at=published_at,
        source_url=source_url,
        source_domain=source_domain,
        source_type=source_type,
        mentioned_horses=entities["mentioned_horses"],
        mentioned_races=entities["mentioned_races"],
        mentioned_jockeys=entities["mentioned_jockeys"],
        mentioned_trainers=entities["mentioned_trainers"],
        article_summary=summarize_article(text),
        observations=observations,
    )

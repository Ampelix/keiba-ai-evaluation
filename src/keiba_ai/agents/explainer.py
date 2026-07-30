from __future__ import annotations

from keiba_ai.agents.provider import NarrativeProvider, TemplateNarrativeProvider
from keiba_ai.schemas.prediction import PredictionBundle


class ExplainerAgent:
    def __init__(self, provider: NarrativeProvider | None = None) -> None:
        self.provider = provider or TemplateNarrativeProvider()

    def explain(self, bundle: PredictionBundle) -> str:
        return self.provider.generate_explanation(bundle)

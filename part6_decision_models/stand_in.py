"""An offline stand-in for a decision model, so everything runs with no API key.

It scores each allowed answer by weighted keyword evidence and turns the scores
into probabilities with a softmax. `temperature` controls how sharp, and so how
confident, the probabilities are. A low temperature reproduces the failure the
JEVal paper reports for real decision models: the top answer is usually right,
but its probability is overstated.

It is not a model of how Jev or any real decision model works inside. It
behaves like one at the interface, which is what the agent code depends on.
"""
import math
import re
from dataclasses import dataclass, field

from part6_decision_models.api import Decision, Question

Evidence = dict[str, dict[str, float]]   # answer -> {regex: weight}


def softmax(scores: dict[str, float], temperature: float) -> dict[str, float]:
    m = max(scores.values())
    exp = {k: math.exp((v - m) / temperature) for k, v in scores.items()}
    z = sum(exp.values())
    return {k: v / z for k, v in exp.items()}


@dataclass
class KeywordDecisionModel:
    name: str
    evidence: dict[str, Evidence]                 # criteria -> answer -> patterns
    temperature: float = 1.0
    price_per_m_input_tokens: float = 0.042
    prior: dict[str, dict[str, float]] = field(default_factory=dict)   # criteria -> answer -> base score

    def _scores(self, state: str, q: Question) -> dict[str, float]:
        text = state.lower()
        ev = self.evidence.get(q.criteria, {})
        base = self.prior.get(q.criteria, {})
        return {a: base.get(a, 0.0) + sum(w for pat, w in ev.get(a, {}).items() if re.search(pat, text))
                for a in q.answers()}

    def decide(self, state: str, questions: dict[str, Question]) -> dict[str, Decision]:
        tokens = max(1, round(len(state.split()) * 1.33))
        out = {}
        for key, q in questions.items():
            probs = softmax(self._scores(state, q), self.temperature)
            out[key] = Decision(probs, latency_ms=80.0, input_tokens=tokens)
        return out

    def with_temperature(self, t: float, name: str | None = None) -> "KeywordDecisionModel":
        return KeywordDecisionModel(name or f"{self.name} (T={t:g})", self.evidence, t,
                                    self.price_per_m_input_tokens, self.prior)

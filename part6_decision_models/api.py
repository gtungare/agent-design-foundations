"""A provider-neutral interface for decision models.

A decision model takes a state (the evidence) and a set of typed questions, and
returns a probability for every allowed answer. It never writes text. Three
question types cover almost every use:

  Noul    yes/no            -> P(yes)
  Choice  pick one of N     -> P(option) for each option
  Score   rate on a scale   -> P(level) for each level, plus the expected level

TypeSafe's Jev, OpenAI's Decisions API, Gemini's Decisions API and the open
models behind LiteLLM's /v1/decisions endpoint all follow this shape, though
field names differ by provider. The agent code in this package talks only to
the `DecisionModel` protocol, so switching providers is one adapter, not a
rewrite. `to_request` shows the common request shape; check your provider's
docs for its exact field names before wiring a real client.
"""
from dataclasses import dataclass, field
from typing import Literal, Protocol

QuestionType = Literal["noul", "choice", "score"]


@dataclass(frozen=True)
class Question:
    type: QuestionType
    criteria: str                          # what is being judged, in plain words
    options: tuple[str, ...] = ()          # choice: the allowed answers; score: the levels, low to high

    def answers(self) -> tuple[str, ...]:
        return ("yes", "no") if self.type == "noul" else self.options


@dataclass
class Decision:
    probabilities: dict[str, float]        # every allowed answer, summing to 1
    latency_ms: float = 0.0
    input_tokens: int = 0

    @property
    def choice(self) -> str:
        return max(self.probabilities, key=self.probabilities.get)

    @property
    def confidence(self) -> float:
        """Probability of the chosen answer. Trust it only after calibration."""
        return self.probabilities[self.choice]

    def expected_level(self, q: Question) -> float:
        """For a Score question: probability-weighted position on the scale (0-based)."""
        return sum(i * self.probabilities[o] for i, o in enumerate(q.options))


class DecisionModel(Protocol):
    name: str
    price_per_m_input_tokens: float        # output tokens are free on the decision APIs

    def decide(self, state: str, questions: dict[str, Question]) -> dict[str, Decision]: ...


@dataclass
class Gate:
    """Act on a decision only above a threshold; otherwise escalate.

    The threshold is not a guess: fit it on labeled data (see calibration.py).
    """
    threshold: float
    escalate_to: str = "llm_or_human"
    log: list[str] = field(default_factory=list)

    def route(self, d: Decision) -> str:
        outcome = d.choice if d.confidence >= self.threshold else self.escalate_to
        self.log.append(f"{d.choice} @ {d.confidence:.2f} -> {outcome}")
        return outcome


def to_request(model: str, state: str, questions: dict[str, Question]) -> dict:
    """The common /v1/decisions request shape (field names vary slightly by provider)."""
    def q(x: Question) -> dict:
        body = {"type": x.type, "criteria": x.criteria}
        if x.type != "noul":
            body["options"] = list(x.options)
        return body
    return {"model": model, "state": state, "questions": {k: q(v) for k, v in questions.items()}}


def cost_per_1k_calls(model: DecisionModel, avg_input_tokens: int) -> float:
    return model.price_per_m_input_tokens * avg_input_tokens * 1000 / 1_000_000

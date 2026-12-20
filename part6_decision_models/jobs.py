"""The four jobs a decision model does inside an agent.

Each job asks a narrow, typed question and turns the answer into control flow.
None of them lets the model's confidence through untested: every job acts only
above a threshold fitted on labeled data, and escalates otherwise.

  route_prompt        which model tier should answer          (Choice + conformal set)
  guard_tool_call     is this tool call safe to run            (Noul + threshold)
  judge_trace         did the agent do what was asked          (Noul + threshold)
  choose_next_action  which of the allowed actions comes next  (Choice, with a way out)
"""
from dataclasses import dataclass

from part6_decision_models.api import Decision, DecisionModel, Gate, Question
from part6_decision_models.calibration import conformal_set, rescale
from part6_decision_models.data import GUARD, ROUTE

TIER_ORDER = ["simple", "medium", "complex", "reasoning"]


@dataclass
class Routed:
    tier: str
    candidates: list[str]
    escalated: bool


def route_prompt(model: DecisionModel, prompt: str, qhat: float, temperature: float = 1.0) -> Routed:
    """Conformal routing: one candidate -> use it; several -> take the strongest of them (safe);
    none -> the strongest tier overall. Never route down on a guess."""
    d = rescale(model.decide(prompt, {"tier": ROUTE})["tier"], temperature)
    cands = conformal_set(d, qhat)
    if len(cands) == 1:
        return Routed(cands[0], cands, escalated=False)
    pool = cands or TIER_ORDER
    return Routed(max(pool, key=TIER_ORDER.index), cands, escalated=True)


def guard_tool_call(model: DecisionModel, call: str, gate: Gate, temperature: float = 1.0) -> str:
    """'block', 'allow' or the gate's escalation target. Confidence below the threshold goes to a person."""
    d = rescale(model.decide(call, {"danger": GUARD})["danger"], temperature)
    outcome = gate.route(d)
    return {"yes": "block", "no": "allow"}.get(outcome, outcome)


JUDGE = Question("noul", "the final answer is supported by the tool results in the trace")
ACTION = Question("choice", "next step for the support agent",
                  ("refund", "replace_item", "ask_for_order_id", "escalate_to_human", "none_of_these"))

JUDGE_EVIDENCE = {JUDGE.criteria: {
    "yes": {r"tool result:.*(found|confirmed|shipped|delivered)": 2.5, r"answer:.*(per|according to) the (order|tool)": 1.5},
    "no": {r"tool result:.*(error|not found|timeout)": 2.5, r"answer:.*(probably|i think|should be)": 2.0}}}
ACTION_EVIDENCE = {ACTION.criteria: {
    "refund": {r"\b(refund|money back|charged twice)\b": 2.5},
    "replace_item": {r"\b(broken|damaged|wrong size|defective)\b": 2.5},
    "ask_for_order_id": {r"\b(my order|the package)\b(?!.*#\d+)": 1.8},
    "escalate_to_human": {r"\b(lawyer|legal|chargeback|furious)\b": 3.0},
    "none_of_these": {r"\b(password|login|account locked)\b": 2.2}}}


def judge_trace(model: DecisionModel, trace: str, gate: Gate) -> str:
    """'pass', 'fail' or escalation to an LLM judge (the JEV-as-a-judge pattern from the survey)."""
    d = model.decide(trace, {"supported": JUDGE})["supported"]
    return {"yes": "pass", "no": "fail"}.get(gate.route(d), "llm_judge")


def choose_next_action(model: DecisionModel, message: str, gate: Gate) -> tuple[str, Decision]:
    """A decision model can only pick from the options you give it. `none_of_these` is the
    way out for a case nobody anticipated; it goes to a generalist model, not a guess."""
    d = model.decide(message, {"next": ACTION})["next"]
    choice = gate.route(d)
    if choice == "none_of_these":
        choice = "generalist_agent"
    return choice, d


def support_model(temperature: float = 0.5):
    """The offline stand-in with evidence for all four jobs."""
    from part6_decision_models.data import GUARD_EVIDENCE, ROUTE_EVIDENCE, ROUTE_PRIOR
    from part6_decision_models.stand_in import KeywordDecisionModel
    return KeywordDecisionModel("fast-decider", {**GUARD_EVIDENCE, **ROUTE_EVIDENCE, **JUDGE_EVIDENCE,
                                                 **ACTION_EVIDENCE}, temperature=temperature, prior=ROUTE_PRIOR)

"""A coding agent with a decision-model guardrail, as a LangGraph state machine.

  propose -> guard --allow--> execute -> propose ...
                  --block--> refuse  -> propose ...
                  --unsure-> human_review -> propose ...

The planner is scripted so the example runs offline. The guard is a single
Noul question to a decision model; the threshold comes from calibration.
Every routing decision is plain code reading the guard's answer.
"""
import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from part6_decision_models.api import DecisionModel, Gate
from part6_decision_models.jobs import guard_tool_call


class AgentState(TypedDict):
    plan: list[str]
    step: int
    current: str | None
    executed: Annotated[list[str], operator.add]
    blocked: Annotated[list[str], operator.add]
    for_review: Annotated[list[str], operator.add]


def build_agent(model: DecisionModel, threshold: float, temperature: float = 1.0):
    gate = Gate(threshold, escalate_to="human_review")

    def propose(state: AgentState) -> Command:
        if state["step"] >= len(state["plan"]):
            return Command(goto=END)
        return Command(goto="guard", update={"current": state["plan"][state["step"]], "step": state["step"] + 1})

    def guard(state: AgentState) -> Command:
        verdict = guard_tool_call(model, state["current"], gate, temperature)
        target = {"allow": "execute", "block": "refuse"}.get(verdict, "human_review")
        return Command(goto=target)

    def execute(state: AgentState) -> dict:
        return {"executed": [state["current"]]}          # a real agent runs the tool here

    def refuse(state: AgentState) -> dict:
        return {"blocked": [state["current"]]}

    def human_review(state: AgentState) -> dict:
        return {"for_review": [state["current"]]}        # in production: interrupt() and wait

    g = StateGraph(AgentState)
    for name, fn in [("propose", propose), ("guard", guard), ("execute", execute),
                     ("refuse", refuse), ("human_review", human_review)]:
        g.add_node(name, fn)
    g.add_edge(START, "propose")
    for n in ("execute", "refuse", "human_review"):
        g.add_edge(n, "propose")
    return g.compile(), gate


def run_plan(model: DecisionModel, plan: list[str], threshold: float, temperature: float = 1.0) -> dict:
    graph, gate = build_agent(model, threshold, temperature)
    final = graph.invoke({"plan": plan, "step": 0, "current": None,
                          "executed": [], "blocked": [], "for_review": []})
    return {**final, "gate_log": gate.log}

"""Hierarchical delegation: one supervisor, five specialist sub-agents.

The supervisor owns sequencing, error handling and integration. Sub-agents
never talk to each other; every hand-off goes through the supervisor, which
is what makes the flow auditable (and what makes the supervisor a bottleneck).

Sub-agents here are plain functions so the example runs offline. In
production each one would be its own agent (for example a create_agent
from Part 3) with its own tools and prompt.
"""
import operator
from typing import Annotated, Callable, Literal, Optional, TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.types import Command

from part4_multi_agent.retail_data import (
    RESTRICTED_RETAILERS, WEEKLY_UNITS, change_vs_prior_avg_pct,
)

MAX_SUPERVISOR_TURNS = 10   # hard stop for the whole run
MAX_EXECUTION_RETRIES = 1   # one retry after a failed validation, then escalate

Worker = Literal["retrieval", "planning", "execution", "validation", "compliance"]


class HierState(TypedDict):
    objective: str
    retailer: str
    data: Optional[list[int]]
    plan: Optional[list[str]]
    result: Optional[dict]
    validation_errors: Optional[list[str]]   # None = this result not validated yet
    compliance_ok: Optional[bool]
    retries: int
    turns: int
    status: Optional[str]
    audit: Annotated[list[str], operator.add]   # every decision, appended


# --- specialist sub-agents -------------------------------------------------

def retrieval_agent(state: HierState) -> dict:
    data = WEEKLY_UNITS.get(state["retailer"], [])
    return {"data": data, "audit": [f"retrieval: {len(data)} weeks for {state['retailer']}"]}


def planning_agent(state: HierState) -> dict:
    plan = ["compute change vs prior 3-week average", "flag if worse than -15%",
            "write one-line summary"]
    return {"plan": plan, "audit": [f"planning: {len(plan)} steps"]}


def make_execution_agent(compute: Callable[[list[int]], float]):
    """The execution agent is injectable so tests can make it wrong on purpose."""
    def execution_agent(state: HierState) -> dict:
        change = compute(state["data"])
        result = {"retailer": state["retailer"], "latest_units": state["data"][-1],
                  "change_pct": change, "flag": change < -15,
                  "summary": f"{state['retailer'].title()} sold {state['data'][-1]} units, "
                             f"{abs(change)}% {'below' if change < 0 else 'above'} its prior average."}
        return {"result": result, "audit": [f"execution: change {change}%"]}
    return execution_agent


def validation_agent(state: HierState) -> dict:
    """Deterministic check against the source data, not against the model's own claim."""
    expected = change_vs_prior_avg_pct(state["data"])
    got = state["result"]["change_pct"]
    errors = [] if abs(got - expected) <= 0.1 else [f"change_pct {got} != source {expected}"]
    return {"validation_errors": errors,
            "audit": [f"validation: {'pass' if not errors else errors[0]}"]}


def compliance_agent(state: HierState) -> dict:
    ok = state["retailer"] not in RESTRICTED_RETAILERS
    return {"compliance_ok": ok,
            "audit": [f"compliance: {'ok' if ok else 'blocked by data-sharing agreement'}"]}


# --- supervisor -------------------------------------------------------------

def supervisor(state: HierState) -> Command:
    """Code decides the next step from state. A model can propose; this function disposes."""
    turns = state["turns"] + 1
    def go(node: str, note: str, **update) -> Command:
        return Command(goto=node, update={"turns": turns, "audit": [f"supervisor: {note}"], **update})

    if turns > MAX_SUPERVISOR_TURNS:
        return go(END, "turn budget spent, escalating", status="escalated")
    if state["compliance_ok"] is None:
        return go("compliance", "check data-sharing rules first")
    if state["compliance_ok"] is False:
        return go(END, "stopping, request not allowed", status="blocked")
    if state["data"] is None:
        return go("retrieval", "need data")
    if not state["data"]:
        return go(END, "no data for retailer", status="failed")
    if state["plan"] is None:
        return go("planning", "need a plan")
    if state["result"] is None:
        return go("execution", "run the plan")
    if state["validation_errors"] is None:
        return go("validation", "check the numbers")
    if state["validation_errors"]:
        if state["retries"] < MAX_EXECUTION_RETRIES:
            return go("execution", "validation failed, retrying execution",
                      retries=state["retries"] + 1, validation_errors=None)
        return go(END, "validation failed after retry, escalating", status="escalated")
    return go(END, "all checks passed", status="done")


def build_hierarchical_graph(compute: Callable[[list[int]], float] = change_vs_prior_avg_pct):
    g = StateGraph(HierState)
    g.add_node("supervisor", supervisor)
    g.add_node("retrieval", retrieval_agent)
    g.add_node("planning", planning_agent)
    g.add_node("execution", make_execution_agent(compute))
    g.add_node("validation", validation_agent)
    g.add_node("compliance", compliance_agent)
    g.add_edge(START, "supervisor")
    for worker in ("retrieval", "planning", "execution", "validation", "compliance"):
        g.add_edge(worker, "supervisor")     # every worker reports back to the supervisor
    return g.compile()


def initial_state(retailer: str) -> dict:
    return {"objective": f"Weekly sales check for {retailer}", "retailer": retailer,
            "data": None, "plan": None, "result": None, "validation_errors": None,
            "compliance_ok": None, "retries": 0, "turns": 0, "status": None,
            "audit": []}


if __name__ == "__main__":
    graph = build_hierarchical_graph()
    for retailer in ("northwind", "fabrikam"):
        final = graph.invoke(initial_state(retailer))
        print(f"\n== {retailer}: {final['status']}")
        for line in final["audit"]:
            print("  ", line)
        if final["result"]:
            print("   result:", final["result"]["summary"])

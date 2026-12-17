"""Reflection as a state machine: draft -> critique -> revise, with a hard budget.

The critic here is deterministic (verifiers.check_summary). In production you can
combine it with a model-based critic, but keep the deterministic checks: they are
what stops a fluent but wrong answer.
"""
from typing import Callable, Literal, Optional, TypedDict

from langgraph.graph import StateGraph, START, END

from part3_smarter_agents.verifiers import check_summary

MAX_ROUNDS = 3


class ReflectState(TypedDict):
    task: str
    draft: str
    problems: list[str]
    rounds: int
    status: Optional[str]


def build_reflection_graph(write: Callable[[str, list[str]], str]):
    """write(task, problems) returns a draft. Problems is empty on the first call."""

    def draft_node(state: ReflectState) -> dict:
        return {"draft": write(state["task"], state["problems"]), "rounds": state["rounds"] + 1}

    def critique_node(state: ReflectState) -> dict:
        return {"problems": check_summary(state["draft"])}

    def accept(state: ReflectState) -> dict:
        return {"status": "accepted"}

    def escalate(state: ReflectState) -> dict:
        return {"status": "needs_human_review"}

    def route(state: ReflectState) -> Literal["accept", "revise", "escalate"]:
        if not state["problems"]:
            return "accept"
        return "revise" if state["rounds"] < MAX_ROUNDS else "escalate"

    g = StateGraph(ReflectState)
    g.add_node("draft", draft_node)
    g.add_node("critique", critique_node)
    g.add_node("accept", accept)
    g.add_node("escalate", escalate)
    g.add_edge(START, "draft")
    g.add_edge("draft", "critique")
    g.add_conditional_edges("critique", route,
                            {"accept": "accept", "revise": "draft", "escalate": "escalate"})
    g.add_edge("accept", END)
    g.add_edge("escalate", END)
    return g.compile()


def scripted_writer():
    """Stand-in for a model: first draft is wrong, second fixes it after feedback."""
    drafts = iter([
        "Northwind sales dipped last week compared with recent weeks, which needs attention.",
        "Northwind sold 2210 units last week, 30.6% below its prior three-week average.",
    ])
    return lambda task, problems: next(drafts)


if __name__ == "__main__":
    graph = build_reflection_graph(scripted_writer())
    start = {"task": "Summarize Northwind's latest week", "draft": "", "problems": [],
             "rounds": 0, "status": None}
    for step in graph.stream(start, stream_mode="updates"):
        node, update = next(iter(step.items()))
        print(f"{node:9} {update}")
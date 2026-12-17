"""Why parallel branches need reducers in LangGraph.

Two branches write the same field at the same time. Without a reducer the run
fails with InvalidUpdateError; with operator.add the results are combined.
"""
import operator
from typing import Annotated, TypedDict

from langgraph.graph import StateGraph, START, END


class WithoutReducer(TypedDict):
    findings: list[str]


class WithReducer(TypedDict):
    findings: Annotated[list[str], operator.add]


def build(schema):
    g = StateGraph(schema)
    g.add_node("sales", lambda s: {"findings": ["sales ok"]})
    g.add_node("inventory", lambda s: {"findings": ["inventory ok"]})
    g.add_edge(START, "sales")
    g.add_edge(START, "inventory")
    g.add_edge("sales", END)
    g.add_edge("inventory", END)
    return g.compile()


if __name__ == "__main__":
    try:
        build(WithoutReducer).invoke({"findings": []})
    except Exception as e:
        print("without reducer:", type(e).__name__)
    print("with reducer:", build(WithReducer).invoke({"findings": []}))
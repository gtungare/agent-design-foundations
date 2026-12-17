"""A tool-calling agent written as an explicit state machine with LangGraph.

Runs offline: plan_step() and the tool are stubs. Swap in your own model and tools.
"""
from typing import TypedDict, Literal, Optional

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver

MAX_RETRIES = 3


# 1. STATE: everything the system knows at this moment
class AgentState(TypedDict):
    task: str
    tool_args: dict
    result: Optional[dict]
    error: Optional[str]
    retries: int
    answer: Optional[str]


# 2. ACTIONS: the work done in each state (nodes)
def plan_step(state: AgentState) -> dict:
    # Replace with an LLM call that turns the task into tool arguments.
    return {"tool_args": {"retailer": "northwind", "date": "2026-11-01"}}


calls = {"n": 0}


def flaky_sales_tool(args: dict) -> dict:
    # Stand-in for a real API: fails twice, then succeeds.
    calls["n"] += 1
    if calls["n"] < 3:
        return {"rows": None}
    return {"rows": 412, "units": 3170}


def call_tool(state: AgentState) -> dict:
    return {"result": flaky_sales_tool(state["tool_args"])}


def capture_error(state: AgentState) -> dict:
    return {"error": "tool returned no rows", "retries": state["retries"] + 1}


def adjust_args(state: AgentState) -> dict:
    # Replace with an LLM call that repairs the arguments using state["error"].
    return {"tool_args": {**state["tool_args"], "attempt": state["retries"]}}


def finalize(state: AgentState) -> dict:
    r = state["result"]
    return {"answer": f"{r['units']} units across {r['rows']} rows", "error": None}


def fail_gracefully(state: AgentState) -> dict:
    return {"answer": f"Gave up after {state['retries']} retries: {state['error']}"}


# 3. GUARDS: deterministic checks that pick the next transition
def is_valid(state: AgentState) -> Literal["valid", "invalid"]:
    rows = (state["result"] or {}).get("rows")
    return "valid" if rows else "invalid"


def retry_budget(state: AgentState) -> Literal["retry", "give_up"]:
    return "retry" if state["retries"] < MAX_RETRIES else "give_up"


# 4. TRANSITIONS: the only moves the agent is allowed to make
builder = StateGraph(AgentState)
builder.add_node("plan", plan_step)
builder.add_node("call_tool", call_tool)
builder.add_node("capture_error", capture_error)
builder.add_node("adjust_args", adjust_args)
builder.add_node("finalize", finalize)
builder.add_node("fail_gracefully", fail_gracefully)

builder.add_edge(START, "plan")
builder.add_edge("plan", "call_tool")
builder.add_conditional_edges("call_tool", is_valid,
                              {"valid": "finalize", "invalid": "capture_error"})
builder.add_conditional_edges("capture_error", retry_budget,
                              {"retry": "adjust_args", "give_up": "fail_gracefully"})
builder.add_edge("adjust_args", "call_tool")
builder.add_edge("finalize", END)          # 5. TERMINATION
builder.add_edge("fail_gracefully", END)

# Checkpointing: every step is saved, so a run can be inspected or resumed.
graph = builder.compile(checkpointer=InMemorySaver())

if __name__ == "__main__":
    config = {"configurable": {"thread_id": "sales-check-1"}}
    start = {"task": "Daily units for Northwind", "tool_args": {}, "result": None,
             "error": None, "retries": 0, "answer": None}
    for step in graph.stream(start, config, stream_mode="updates"):
        print(list(step.keys())[0])
    print(graph.get_state(config).values["answer"])
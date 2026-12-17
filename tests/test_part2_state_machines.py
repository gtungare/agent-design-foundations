import importlib

import pytest
from langgraph.errors import InvalidUpdateError

from part2_state_machines import reducers_demo


def fresh_tool_agent(max_retries):
    mod = importlib.import_module("part2_state_machines.tool_agent")
    mod = importlib.reload(mod)          # reset the flaky tool's call counter
    mod.MAX_RETRIES = max_retries
    return mod


def run(mod):
    config = {"configurable": {"thread_id": "t"}}
    start = {"task": "x", "tool_args": {}, "result": None, "error": None, "retries": 0, "answer": None}
    path = [next(iter(s)) for s in mod.graph.stream(start, config, stream_mode="updates")]
    return path, mod.graph.get_state(config).values


def test_succeeds_within_budget():
    path, state = run(fresh_tool_agent(3))
    assert path[-1] == "finalize"
    assert state["answer"] == "3170 units across 412 rows"


def test_gives_up_when_budget_spent():
    path, state = run(fresh_tool_agent(1))
    assert path == ["plan", "call_tool", "capture_error", "fail_gracefully"]
    assert state["answer"].startswith("Gave up after 1 retries")


def test_guards_are_plain_functions():
    mod = fresh_tool_agent(2)
    assert mod.is_valid({"result": {"rows": 5}}) == "valid"
    assert mod.is_valid({"result": {"rows": None}}) == "invalid"
    assert mod.retry_budget({"retries": 1}) == "retry"
    assert mod.retry_budget({"retries": 2}) == "give_up"


def test_parallel_updates_need_a_reducer():
    with pytest.raises(InvalidUpdateError):
        reducers_demo.build(reducers_demo.WithoutReducer).invoke({"findings": []})
    out = reducers_demo.build(reducers_demo.WithReducer).invoke({"findings": []})
    assert sorted(out["findings"]) == ["inventory ok", "sales ok"]
import pytest
from langchain_core.messages import ToolMessage

from part3_smarter_agents import react_agent
from part3_smarter_agents.reflection_loop import build_reflection_graph, scripted_writer
from part3_smarter_agents.test_time_compute import best_of_n, rank_with_judge, refine_until_valid
from part3_smarter_agents.verifiers import check_summary, expected_change_pct, score_summary

GOOD = "Northwind sold 2210 units last week, 30.6% below its prior three-week average."


def test_verifier_math():
    assert expected_change_pct([3170, 2980, 3410, 2210]) == pytest.approx(-30.6, abs=0.1)
    assert check_summary(GOOD) == []
    assert len(check_summary("Sales were soft.")) == 2


def test_react_agent_calls_tool_and_returns_structured_output():
    agent = react_agent.build_agent(model=react_agent.scripted_model())
    result = agent.invoke({"messages": [{"role": "user", "content": "How did Northwind do?"}]},
                          {"configurable": {"thread_id": "t1"}})
    tool_msgs = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert any(m.name == "get_weekly_units" for m in tool_msgs)
    summary = result["structured_response"]
    assert summary.flag is True and summary.latest_week_units == 2210


def test_reflection_accepts_after_fix():
    out = build_reflection_graph(scripted_writer()).invoke(
        {"task": "t", "draft": "", "problems": [], "rounds": 0, "status": None})
    assert out["status"] == "accepted" and out["rounds"] == 2


def test_reflection_escalates_when_budget_spent():
    out = build_reflection_graph(lambda task, problems: "Sales were soft.").invoke(
        {"task": "t", "draft": "", "problems": [], "rounds": 0, "status": None})
    assert out["status"] == "needs_human_review" and out["rounds"] == 3


def test_best_of_n_stops_early_on_a_verified_answer():
    samples = ["Sales were soft.", GOOD, "never reached"]
    r = best_of_n(lambda i: samples[i], score_summary, n=3)
    assert r.answer == GOOD and r.attempts == 2


def test_best_of_n_returns_best_when_none_pass():
    samples = ["Sales were soft.", "Northwind sold 2210 units."]
    r = best_of_n(lambda i: samples[i], score_summary, n=2)
    assert r.answer == samples[1] and r.score < 1.0


def test_refine_respects_budget():
    r = refine_until_valid("Sales were soft.", lambda a, p: a, check_summary, max_rounds=3)
    assert r.score == 0.0 and r.attempts == 3


def test_judge_must_score_every_candidate():
    with pytest.raises(ValueError):
        rank_with_judge(["a", "b"], lambda c: [1.0])
    ranked = rank_with_judge(["Sales were soft.", GOOD], lambda c: [score_summary(x) for x in c])
    assert ranked[0][0] == GOOD
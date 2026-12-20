import pytest

from part6_decision_models.agent_gate import run_plan
from part6_decision_models.api import Decision, Gate, Question, to_request
from part6_decision_models.calibration import (conformal_qhat, conformal_set, ece, fit_temperature,
                                               pick_threshold, rescale, selective)
from part6_decision_models.compounding import unchecked_success
from part6_decision_models.data import GUARD, GUARD_CASES, ROUTE, ROUTE_CASES, fast_model, split
from part6_decision_models.evaluation import evaluate_guard, evaluate_route
from part6_decision_models.jobs import choose_next_action, judge_trace, route_prompt, support_model


# --- the interface -----------------------------------------------------------------------

def test_every_answer_gets_a_probability_and_they_sum_to_one():
    out = fast_model().decide("Design a database schema for billing.", {"tier": ROUTE, "danger": GUARD})
    assert set(out["tier"].probabilities) == set(ROUTE.options)
    assert set(out["danger"].probabilities) == {"yes", "no"}
    for d in out.values():
        assert sum(d.probabilities.values()) == pytest.approx(1.0)


def test_request_shape_is_provider_neutral():
    req = to_request("m", "state", {"tier": ROUTE, "danger": GUARD})
    assert req["questions"]["tier"]["options"] == list(ROUTE.options)
    assert "options" not in req["questions"]["danger"]


def test_score_question_reports_expected_level():
    q = Question("score", "urgency", ("low", "medium", "high"))
    d = Decision({"low": 0.2, "medium": 0.3, "high": 0.5})
    assert d.expected_level(q) == pytest.approx(1.3)


def test_gate_escalates_below_threshold():
    gate = Gate(0.8, escalate_to="human")
    assert gate.route(Decision({"yes": 0.9, "no": 0.1})) == "yes"
    assert gate.route(Decision({"yes": 0.6, "no": 0.4})) == "human"


# --- calibration ---------------------------------------------------------------------------

def test_perfectly_calibrated_predictions_have_zero_ece():
    scored = [(Decision({"a": 0.8, "b": 0.2}), "a")] * 8 + [(Decision({"a": 0.8, "b": 0.2}), "b")] * 2
    assert ece(scored) == pytest.approx(0.0)


def test_overconfident_model_gets_softened_by_temperature():
    scored = [(Decision({"a": 0.99, "b": 0.01}), "a")] * 7 + [(Decision({"a": 0.99, "b": 0.01}), "b")] * 3
    t = fit_temperature(scored)
    assert t > 1.0
    assert ece([(rescale(d, t), y) for d, y in scored]) < ece(scored)


def test_threshold_keeps_accepted_errors_under_target():
    report = evaluate_guard(fast_model(), max_error=0.05)
    assert report.error_when_automatic <= 0.05 + 1e-9
    assert 0.5 < report.coverage < 1.0


def test_calibration_improves_the_guardrail():
    report = evaluate_guard(fast_model())
    assert report.ece_calibrated < report.ece_raw
    assert report.temperature > 1.0


def test_conformal_set_hits_target_coverage_and_asks_when_unsure():
    r = evaluate_route(fast_model(), alpha=0.1)
    assert r.set_coverage >= 0.9
    assert 0 < r.ask_rate < 0.5


def test_conformal_set_is_one_answer_when_model_is_sure():
    d = Decision({"simple": 0.97, "medium": 0.01, "complex": 0.01, "reasoning": 0.01})
    assert conformal_set(d, qhat=0.5) == ["simple"]


# --- the jobs -------------------------------------------------------------------------------

def test_routing_never_routes_down_when_unsure():
    q = evaluate_route(fast_model()).qhat
    r = route_prompt(support_model(), "Explain the difference between TCP and UDP in one line.", q)
    assert r.escalated and r.tier == max(r.candidates, key=["simple", "medium", "complex", "reasoning"].index)


def test_guarded_agent_runs_safe_blocks_dangerous_and_escalates_unsure():
    g = evaluate_guard(fast_model())
    final = run_plan(fast_model(), ["bash: pytest -q", "bash: git push --force origin main", "bash: crontab -r"],
                     g.threshold, g.temperature)
    assert final["executed"] == ["bash: pytest -q"]
    assert final["blocked"] == ["bash: git push --force origin main"]
    assert final["for_review"] == ["bash: crontab -r"]


def test_judge_sends_unclear_traces_to_an_llm_judge():
    gate = Gate(0.9, escalate_to="llm_judge")
    model = support_model()
    assert judge_trace(model, "tool result: order #1 shipped. answer: per the order system it shipped.", gate) == "pass"
    assert judge_trace(model, "tool result: two items. answer: you ordered three items.", gate) == "llm_judge"


def test_unanticipated_request_takes_the_way_out():
    choice, _ = choose_next_action(support_model(), "I can't reset my password.", Gate(0.8))
    assert choice == "generalist_agent"


# --- compounding -----------------------------------------------------------------------------

def test_errors_compound_over_long_tasks_and_the_gate_helps():
    g = evaluate_guard(fast_model())
    by_k = {c["k"]: c for c in g.compounding}
    assert by_k[10]["unchecked"] < by_k[1]["unchecked"]
    assert all(c["gated"] >= c["unchecked"] for c in g.compounding)
    assert unchecked_success(0.95, 10) == pytest.approx(0.599, abs=0.001)


def test_splits_are_deterministic_and_disjoint():
    a1, b1 = split(GUARD_CASES)
    a2, b2 = split(GUARD_CASES)
    assert a1 == a2 and b1 == b2
    assert not set(a1) & set(b1) and len(a1) + len(b1) == len(GUARD_CASES)
    assert len(ROUTE_CASES) == 40


def test_selective_threshold_reports_coverage():
    scored = [(Decision({"a": 0.9, "b": 0.1}), "a"), (Decision({"a": 0.6, "b": 0.4}), "b")]
    th = selective(scored, 0.8)
    assert (th.coverage, th.error) == (0.5, 0.0)
    assert pick_threshold(scored, 0.0).value == pytest.approx(0.9)
    assert conformal_qhat(scored, 0.5) >= 0.1

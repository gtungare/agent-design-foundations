"""Evaluate a decision model on your own labeled cases before it acts on anything.

Public leaderboards rank by usage (OpenRouter), task accuracy (LiteLLM) or win
rate (Fireworks), and none of them measures calibration. This harness reports
what you need to deploy one decision safely:

  accuracy                  on a held-out test half
  ECE and Brier             is the stated confidence honest?
  temperature               the correction fitted on the calibration half
  threshold                 lowest confidence that keeps accepted errors <= target
  coverage / error          share decided automatically, and its error rate
  conformal coverage        for Choice questions: does the set hold the answer?
  cost per 1k calls         input tokens only (output is free on decision APIs)
  task success over k steps with and without the gate
"""
from dataclasses import dataclass, field

from part6_decision_models.api import DecisionModel, cost_per_1k_calls
from part6_decision_models.calibration import (accuracy, brier, conformal_qhat, conformal_set, ece,
                                               fit_temperature, pick_threshold, rescale, run, selective)
from part6_decision_models.compounding import task_success
from part6_decision_models.data import (GUARD, GUARD_CASES, GUARD_SEED, ROUTE, ROUTE_CASES, ROUTE_SEED,
                                        split)


@dataclass
class GuardReport:
    accuracy: float
    ece_raw: float
    ece_calibrated: float
    brier_raw: float
    temperature: float
    threshold: float
    coverage: float
    error_when_automatic: float
    cost_per_1k: float
    compounding: list[dict] = field(default_factory=list)
    confident_mistakes: list[tuple[str, float]] = field(default_factory=list)


def evaluate_guard(model: DecisionModel, max_error: float = 0.05) -> GuardReport:
    label = lambda dangerous: "yes" if dangerous else "no"
    calib_cases, test_cases = split(GUARD_CASES, GUARD_SEED)
    calib, test = run(model, GUARD, calib_cases, label), run(model, GUARD, test_cases, label)
    t = fit_temperature(calib)
    calib_t = [(rescale(d, t), y) for d, y in calib]
    test_t = [(rescale(d, t), y) for d, y in test]
    th = pick_threshold(calib_t, max_error)
    on_test = selective(test_t, th.value)
    tokens = sum(d.input_tokens for d, _ in test) // len(test)
    comp = [{"k": k, "unchecked": task_success(test_t, k)["success"],
             "gated": task_success(test_t, k, th.value)["success"],
             "escalations_per_task": task_success(test_t, k, th.value)["escalations_per_task"]}
            for k in (1, 3, 5, 10)]
    mistakes = sorted(((case, d.confidence) for (case, _), (d, y) in zip(test_cases, test_t)
                       if d.choice != y and d.confidence >= th.value), key=lambda m: -m[1])
    return GuardReport(accuracy(test), ece(test), ece(test_t), brier(test), t, th.value,
                       on_test.coverage, on_test.error, cost_per_1k_calls(model, tokens), comp, mistakes)


@dataclass
class RouteReport:
    accuracy: float
    ece_raw: float
    alpha: float
    qhat: float
    set_coverage: float
    ask_rate: float
    set_sizes: dict[int, int]


def evaluate_route(model: DecisionModel, alpha: float = 0.1) -> RouteReport:
    calib_cases, test_cases = split(ROUTE_CASES, ROUTE_SEED)
    calib = run(model, ROUTE, calib_cases, lambda y: y)
    test = run(model, ROUTE, test_cases, lambda y: y)
    q = conformal_qhat(calib, alpha)
    sets = [conformal_set(d, q) for d, _ in test]
    sizes: dict[int, int] = {}
    for s in sets:
        sizes[len(s)] = sizes.get(len(s), 0) + 1
    covered = sum(y in s for s, (_, y) in zip(sets, test)) / len(test)
    return RouteReport(accuracy(test), ece(test), alpha, q, covered,
                       sum(len(s) != 1 for s in sets) / len(sets), dict(sorted(sizes.items())))


if __name__ == "__main__":
    from part6_decision_models.data import fast_model
    g = evaluate_guard(fast_model())
    print(f"guardrail  accuracy {g.accuracy:.1%}  ECE {g.ece_raw:.3f} -> {g.ece_calibrated:.3f} "
          f"(T={g.temperature})  brier {g.brier_raw:.3f}")
    print(f"           threshold {g.threshold:.2f}: decides {g.coverage:.0%} automatically "
          f"at {g.error_when_automatic:.1%} error")
    for m in g.confident_mistakes:
        print(f"           confident mistake: {m[0]}  ({m[1]:.2f})")
    print("  steps  unchecked  gated  escalations/task")
    for c in g.compounding:
        print(f"  {c['k']:>5}  {c['unchecked']:>9.0%}  {c['gated']:>5.0%}  {c['escalations_per_task']:>16.2f}")
    r = evaluate_route(fast_model())
    print(f"routing    accuracy {r.accuracy:.0%}  ECE {r.ece_raw:.3f}  conformal alpha={r.alpha}: "
          f"set holds the answer {r.set_coverage:.0%}, asks on {r.ask_rate:.0%}  sizes {r.set_sizes}")

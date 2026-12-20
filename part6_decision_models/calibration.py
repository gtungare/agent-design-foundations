"""Can you trust the probability? Measure it, fix it, then set the threshold.

  ece               expected calibration error: average gap between stated
                    confidence and observed accuracy, over confidence bins
  fit_temperature   temperature scaling (Guo et al., 2017): one number, fitted
                    on held-out labels, that softens or sharpens probabilities
  pick_threshold    the lowest confidence at which accepted decisions stay under
                    a target error rate; everything below it escalates
  conformal_sets    split conformal prediction (as in KnowNo, Ren et al., 2023):
                    a set of answers that contains the right one with
                    probability >= 1 - alpha; more than one answer = ask
"""
import math
from dataclasses import dataclass
from typing import Callable

from part6_decision_models.api import Decision, Question

Scored = list[tuple[Decision, str]]          # (decision, true answer)


def run(model, question: Question, cases: list[tuple[str, object]],
        label: Callable[[object], str]) -> Scored:
    return [(model.decide(state, {"q": question})["q"], label(y)) for state, y in cases]


def accuracy(scored: Scored) -> float:
    return sum(d.choice == y for d, y in scored) / len(scored)


def ece(scored: Scored, bins: int = 10) -> float:
    total, err = len(scored), 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        inside = [(d, y) for d, y in scored if lo < d.confidence <= hi or (b == 0 and d.confidence == 0)]
        if inside:
            conf = sum(d.confidence for d, _ in inside) / len(inside)
            acc = sum(d.choice == y for d, y in inside) / len(inside)
            err += len(inside) / total * abs(conf - acc)
    return err


def brier(scored: Scored) -> float:
    return sum(sum((p - (a == y)) ** 2 for a, p in d.probabilities.items()) for d, y in scored) / len(scored)


def reliability(scored: Scored, bins: int = 5) -> list[dict]:
    rows = []
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        inside = [(d, y) for d, y in scored if lo < d.confidence <= hi]
        if inside:
            rows.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": len(inside),
                         "confidence": round(sum(d.confidence for d, _ in inside) / len(inside), 3),
                         "accuracy": round(sum(d.choice == y for d, y in inside) / len(inside), 3)})
    return rows


def rescale(d: Decision, factor: float) -> Decision:
    """Temperature scaling on probabilities: p_i^(1/factor), renormalized."""
    w = {a: max(p, 1e-12) ** (1 / factor) for a, p in d.probabilities.items()}
    z = sum(w.values())
    return Decision({a: v / z for a, v in w.items()}, d.latency_ms, d.input_tokens)


def nll(scored: Scored) -> float:
    return -sum(math.log(max(d.probabilities[y], 1e-12)) for d, y in scored) / len(scored)


def fit_temperature(calib: Scored, grid=None) -> float:
    grid = grid or [round(0.5 + 0.1 * i, 2) for i in range(76)]    # 0.5 .. 8.0
    return min(grid, key=lambda t: nll([(rescale(d, t), y) for d, y in calib]))


@dataclass
class Threshold:
    value: float
    coverage: float        # share of decisions taken automatically
    error: float           # error rate among those taken


def selective(scored: Scored, t: float) -> Threshold:
    taken = [(d, y) for d, y in scored if d.confidence >= t]
    if not taken:
        return Threshold(t, 0.0, 0.0)
    return Threshold(t, len(taken) / len(scored), sum(d.choice != y for d, y in taken) / len(taken))


def pick_threshold(calib: Scored, max_error: float = 0.05) -> Threshold:
    """Lowest threshold whose accepted decisions stay at or under `max_error` on the calibration set."""
    for t in sorted({round(d.confidence, 4) for d, _ in calib}):
        th = selective(calib, t)
        if th.error <= max_error:
            return th
    return Threshold(1.01, 0.0, 0.0)              # nothing is safe enough: escalate everything


def conformal_qhat(calib: Scored, alpha: float = 0.1) -> float:
    """Split conformal: quantile of nonconformity 1 - p(true answer)."""
    scores = sorted(1 - d.probabilities[y] for d, y in calib)
    n = len(scores)
    k = min(n - 1, math.ceil((n + 1) * (1 - alpha)) - 1)
    return scores[k]


def conformal_set(d: Decision, qhat: float) -> list[str]:
    return [a for a, p in sorted(d.probabilities.items(), key=lambda kv: -kv[1]) if 1 - p <= qhat]

"""Why fast local decisions can sink a long task.

The JEVal paper (Duan et al., 2026) found that on tau-bench, faster local
decisions lowered task success because errors accumulate over a trajectory.
Here a "task" is a run of k consecutive decisions from the test set; it
succeeds only if every decision is right. With a gate, low-confidence decisions
go to a slower fallback (assumed right, at a cost), so fewer errors get through.
"""
from part6_decision_models.calibration import Scored


def task_success(scored: Scored, k: int, threshold: float | None = None) -> dict:
    windows = [scored[i:i + k] for i in range(len(scored) - k + 1)]
    ok = escalations = 0
    for w in windows:
        good = True
        for d, y in w:
            if threshold is not None and d.confidence < threshold:
                escalations += 1          # the fallback handles it
                continue
            good &= d.choice == y
        ok += good
    return {"k": k, "tasks": len(windows), "success": ok / len(windows),
            "escalations_per_task": escalations / len(windows)}


def unchecked_success(step_accuracy: float, k: int) -> float:
    return step_accuracy ** k

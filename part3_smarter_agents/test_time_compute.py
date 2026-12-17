"""Spending more compute at answer time, in three patterns.

1. best_of_n:          sample N answers in parallel, keep the one a verifier scores best.
2. refine_until_valid: improve one answer step by step until it passes, within a budget.
3. rank_with_judge:    when no exact verifier exists, ask a judge to score candidates
                       side by side (relative scoring is more stable than one-at-a-time).

Each takes plain callables, so you can plug in any model.
"""
from dataclasses import dataclass
from typing import Callable, Sequence


@dataclass
class Result:
    answer: str
    score: float
    attempts: int


def best_of_n(generate: Callable[[int], str], score: Callable[[str], float], n: int = 5,
              good_enough: float = 1.0) -> Result:
    """Repeated sampling. generate(i) returns the i-th sample; stop early if one is good enough."""
    best = Result(answer="", score=float("-inf"), attempts=0)
    for i in range(n):
        candidate = generate(i)
        s = score(candidate)
        if s > best.score:
            best = Result(candidate, s, i + 1)
        if s >= good_enough:
            return Result(candidate, s, i + 1)
    best.attempts = n
    return best


def refine_until_valid(first: str, refine: Callable[[str, list[str]], str],
                       check: Callable[[str], list[str]], max_rounds: int = 3) -> Result:
    """Sequential refinement: each round sees the previous answer and what was wrong with it."""
    answer, problems = first, check(first)
    rounds = 1
    while problems and rounds < max_rounds:
        answer = refine(answer, problems)
        problems = check(answer)
        rounds += 1
    return Result(answer, 1.0 if not problems else 0.0, rounds)


def rank_with_judge(candidates: Sequence[str],
                    judge: Callable[[Sequence[str]], Sequence[float]]) -> list[tuple[str, float]]:
    """Relative judging: the judge sees every candidate at once and returns one score each."""
    scores = list(judge(candidates))
    if len(scores) != len(candidates):
        raise ValueError("judge must return one score per candidate")
    return sorted(zip(candidates, scores), key=lambda pair: pair[1], reverse=True)


if __name__ == "__main__":
    from part3_smarter_agents.verifiers import check_summary, score_summary

    # Simulated samples from a model at a non-zero temperature.
    samples = [
        "Northwind had a softer week; worth a look.",
        "Northwind sold 2210 units, down 25% on recent weeks.",
        "Northwind sold 2210 units last week, 30.6% below its prior three-week average.",
        "Northwind sold 2,210 units, roughly 31% under the prior three-week average.",
    ]
    r = best_of_n(lambda i: samples[i], score_summary, n=len(samples))
    print(f"best_of_n          -> attempts={r.attempts} score={r.score:.2f} | {r.answer}")

    fixes = {
        "Northwind had a softer week; worth a look.":
            "Northwind sold 2210 units last week, a softer week.",
        "Northwind sold 2210 units last week, a softer week.":
            "Northwind sold 2210 units last week, 30.6% below its prior three-week average.",
    }
    r = refine_until_valid(samples[0], lambda a, p: fixes[a], check_summary, max_rounds=3)
    print(f"refine_until_valid -> rounds={r.attempts} score={r.score:.2f} | {r.answer}")

    # A stand-in judge; in production this is a model prompted to compare all candidates.
    ranked = rank_with_judge(samples, lambda cands: [score_summary(c) for c in cands])
    print("rank_with_judge    ->", [round(s, 2) for _, s in ranked])
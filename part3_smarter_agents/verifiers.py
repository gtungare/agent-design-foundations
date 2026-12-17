"""Deterministic checks used as verifiers. Cheap, exact and testable."""
import re

WEEKLY_UNITS = [3170, 2980, 3410, 2210]  # northwind, oldest week first


def expected_change_pct(weeks: list[int]) -> float:
    prior = sum(weeks[:-1]) / len(weeks[:-1])
    return round((weeks[-1] - prior) / prior * 100, 1)


def check_summary(text: str, weeks: list[int] = WEEKLY_UNITS, max_words: int = 40) -> list[str]:
    """Return a list of problems. An empty list means the summary passes."""
    problems = []
    if str(weeks[-1]) not in text.replace(",", ""):
        problems.append(f"missing the latest week's units ({weeks[-1]})")
    pct = abs(expected_change_pct(weeks))
    found = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*%", text)]
    if not any(abs(f - pct) <= 0.5 for f in found):
        problems.append(f"change should be about {pct}%")
    if len(text.split()) > max_words:
        problems.append(f"longer than {max_words} words")
    return problems


def score_summary(text: str) -> float:
    """1.0 when every check passes, minus a third for each problem."""
    return max(0.0, 1.0 - len(check_summary(text)) / 3)
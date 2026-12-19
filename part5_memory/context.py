"""Context assembly: memory is retrieved, but context is budgeted.

The builder splits the model's context window into fixed shares and fills each
share in priority order until it is full. Recent turns are chosen by token
budget, not by a fixed count, so the same code works for any model size.
"""
import math
from dataclasses import dataclass

from part5_memory.records import Message
from part5_memory.retrieval import Retrieved

DEFAULT_SHARES = {"recent": 0.20, "memories": 0.30, "structured": 0.15,
                  "instructions": 0.15, "generation": 0.20}


def count_tokens(text: str) -> int:
    """Rough estimate (about 0.75 words per token). Use the model's tokenizer in production."""
    return math.ceil(len(text.split()) * 1.33)


@dataclass
class Context:
    sections: dict[str, list[str]]
    used: dict[str, int]
    budget: dict[str, int]
    dropped: int

    def render(self) -> str:
        out = []
        for name in ("instructions", "structured", "memories", "recent"):
            if self.sections.get(name):
                out.append(f"## {name}\n" + "\n".join(self.sections[name]))
        return "\n\n".join(out)


def working_memory(turns: list[Message], budget: int) -> list[Message]:
    """Newest turns that fit the budget, returned oldest first."""
    kept, used = [], 0
    for msg in reversed(turns):
        cost = count_tokens(msg.text)
        if used + cost > budget:
            break
        kept.append(msg)
        used += cost
    return list(reversed(kept))


def build_context(window_tokens: int, instructions: str, recent: list[Message],
                  retrieved: list[Retrieved], structured: list[str],
                  shares: dict[str, float] = DEFAULT_SHARES) -> Context:
    budget = {k: int(window_tokens * v) for k, v in shares.items()}
    sections, used, dropped = {}, {}, 0

    def fill(name: str, items: list[str]) -> None:
        nonlocal dropped
        sections[name], used[name] = [], 0
        for item in items:
            cost = count_tokens(item)
            if used[name] + cost > budget[name]:
                dropped += 1
                continue
            sections[name].append(item)
            used[name] += cost

    fill("instructions", [instructions])
    fill("structured", structured)
    fill("memories", [f"- {r.record.content} [{r.record.kind}; source: {r.record.provenance()}"
                      + ("" if r.record.is_current else
                         f"; valid until {r.record.valid_to:%b %Y}") + "]"
                      for r in retrieved])
    recent_kept = working_memory(recent, budget["recent"])
    sections["recent"] = [f"{m.role}: {m.text}" for m in recent_kept]
    used["recent"] = sum(count_tokens(m.text) for m in recent_kept)
    return Context(sections, used, budget, dropped)

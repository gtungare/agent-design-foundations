"""Swarm: many lightweight scouts search in parallel, a consolidator decides.

Search space: 12 stores. The router gives every store to two scouts, so each
signal is seen twice (redundancy = signal validation). Scouts run in parallel
through LangGraph's Send API and drop their findings into a shared pool.

The consolidator keeps only findings confirmed by at least QUORUM scouts.
One scout is deliberately noisy and reports a store that is fine; the quorum
filters it out.

Exit conditions are explicit: a cap on scouts and a cap on findings per
scout, so the swarm cannot grow its own cost.
"""
import operator
from typing import Annotated, Callable, Optional, TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.types import Send

from part4_multi_agent.retail_data import STORE_UNITS_BASELINE, STORE_UNITS_LATEST

MAX_SCOUTS = 6
MAX_FINDINGS_PER_SCOUT = 3
QUORUM = 2
DROP_THRESHOLD_PCT = -25


class Finding(TypedDict):
    scout: int
    store: str
    change_pct: float


class SwarmState(TypedDict):
    stores: list[str]
    findings: Annotated[list[Finding], operator.add]   # the findings pool
    confirmed: Optional[list[dict]]
    rejected: Optional[list[str]]
    scouts_used: Annotated[int, operator.add]           # summed across parallel scouts


class ScoutTask(TypedDict):
    scout: int
    stores: list[str]


def assign_shards(stores: list[str], n_scouts: int, copies: int = 2) -> list[list[str]]:
    """Give store i to scouts i, i+1, ... (mod n), so every store is checked `copies` times
    and no two scouts share the same full shard."""
    shards = [[] for _ in range(n_scouts)]
    for i, store in enumerate(stores):
        for c in range(copies):
            shards[(i + c) % n_scouts].append(store)
    return shards


def default_scan(scout: int, stores: list[str]) -> list[Finding]:
    """A scout's check. Scout 0 is noisy: it also reports S06, which is fine."""
    out = []
    for s in stores:
        change = round((STORE_UNITS_LATEST[s] - STORE_UNITS_BASELINE[s]) / STORE_UNITS_BASELINE[s] * 100, 1)
        if change <= DROP_THRESHOLD_PCT or (scout == 0 and s == "S06"):
            out.append({"scout": scout, "store": s, "change_pct": change})
    return out


def build_swarm_graph(scan: Callable[[int, list[str]], list[Finding]] = default_scan,
                      n_scouts: int = MAX_SCOUTS):
    if n_scouts > MAX_SCOUTS:
        raise ValueError(f"at most {MAX_SCOUTS} scouts")   # exit condition, enforced up front

    def router(state: SwarmState):
        shards = assign_shards(state["stores"], n_scouts)
        return [Send("scout", {"scout": i, "stores": shard}) for i, shard in enumerate(shards)]

    def scout(task: ScoutTask) -> dict:
        found = scan(task["scout"], task["stores"])[:MAX_FINDINGS_PER_SCOUT]
        return {"findings": found, "scouts_used": 1}

    def consolidator(state: SwarmState) -> dict:
        votes: dict[str, set[int]] = {}
        for f in state["findings"]:
            votes.setdefault(f["store"], set()).add(f["scout"])
        change = {f["store"]: f["change_pct"] for f in state["findings"]}
        confirmed = [{"store": s, "change_pct": change[s], "confirmed_by": sorted(v)}
                     for s, v in sorted(votes.items()) if len(v) >= QUORUM]
        rejected = sorted(s for s, v in votes.items() if len(v) < QUORUM)
        return {"confirmed": confirmed, "rejected": rejected}

    g = StateGraph(SwarmState)
    g.add_node("scout", scout)
    g.add_node("consolidator", consolidator)
    g.add_conditional_edges(START, router, ["scout"])
    g.add_edge("scout", "consolidator")
    g.add_edge("consolidator", END)
    return g.compile()


def initial_state() -> dict:
    return {"stores": sorted(STORE_UNITS_LATEST), "findings": [], "confirmed": None,
            "rejected": None, "scouts_used": 0}


if __name__ == "__main__":
    print("shards:", assign_shards(sorted(STORE_UNITS_LATEST), MAX_SCOUTS))
    final = build_swarm_graph().invoke(initial_state())
    print(f"scouts: {final['scouts_used']}, raw findings: {len(final['findings'])}")
    for f in final["findings"]:
        print("  ", f)
    print("confirmed:", final["confirmed"])
    print("rejected (no quorum):", final["rejected"])

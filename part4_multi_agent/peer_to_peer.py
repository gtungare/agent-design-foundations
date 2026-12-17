"""Peer-to-peer negotiation: three equal agents, three local objectives.

The task: pick a refresh design for the weekly sales pipeline.
  - the cost agent wants the cheapest option
  - the speed agent wants the freshest data
  - the robustness agent wants the fewest failure points

There is no supervisor. Each round, every agent states which options it can
accept at its current aspiration level, then concedes a little. The protocol,
not a boss, guarantees termination:
  - agreement: an option every agent accepts (ties broken by the Nash product)
  - reservation values: an agent never accepts below its floor (a hard veto)
  - round budget: if peers cannot agree, a consolidation checkpoint decides
    and marks the result for human review
"""
from dataclasses import dataclass, field
from math import log, prod

MAX_ROUNDS = 6
CONCESSION_PER_ROUND = 0.15


@dataclass(frozen=True)
class Option:
    name: str
    monthly_cost_usd: int
    freshness_minutes: int     # how stale the data can be
    robustness: float          # 0..1, share of runs that need no manual fix


OPTIONS = [
    Option("Nightly batch, on-demand slots", 400, 1440, 0.95),
    Option("4-hourly batch, on-demand slots", 650, 240, 0.92),
    Option("Hourly micro-batch, reserved slots", 1500, 60, 0.90),
    Option("Hourly micro-batch, on-demand slots", 950, 60, 0.80),
    Option("Streaming, Pub/Sub + Dataflow", 4200, 2, 0.75),
]


def _scale(value, lo, hi, higher_is_better=True):
    x = (value - lo) / (hi - lo) if hi != lo else 1.0
    return round(x if higher_is_better else 1 - x, 3)


@dataclass
class Peer:
    name: str
    reservation: float                    # will never accept utility below this
    aspiration: float = 1.0
    utilities: dict = field(default_factory=dict)

    def acceptable(self) -> set[str]:
        return {o for o, u in self.utilities.items()
                if u >= max(self.aspiration, self.reservation)}

    def concede(self) -> None:
        self.aspiration = max(self.reservation, round(self.aspiration - CONCESSION_PER_ROUND, 3))


def make_peers(options=OPTIONS) -> list[Peer]:
    costs = [o.monthly_cost_usd for o in options]
    fresh = [log(o.freshness_minutes) for o in options]   # 2 min vs 60 min matters more than 1380 vs 1440
    robust = [o.robustness for o in options]
    cost = Peer("cost", reservation=0.40, utilities={
        o.name: _scale(o.monthly_cost_usd, min(costs), max(costs), higher_is_better=False) for o in options})
    speed = Peer("speed", reservation=0.40, utilities={
        o.name: _scale(log(o.freshness_minutes), min(fresh), max(fresh), higher_is_better=False) for o in options})
    robustness = Peer("robustness", reservation=0.50, utilities={
        o.name: _scale(o.robustness, min(robust), max(robust)) for o in options})
    return [cost, speed, robustness]


def negotiate(peers: list[Peer], max_rounds: int = MAX_ROUNDS) -> dict:
    transcript, messages = [], 0
    for rnd in range(1, max_rounds + 1):
        offers = {p.name: p.acceptable() for p in peers}
        messages += len(peers) * (len(peers) - 1)          # everyone tells everyone
        transcript.append({"round": rnd, "offers": {k: sorted(v) for k, v in offers.items()}})
        agreed = set.intersection(*offers.values())
        if agreed:
            best = max(agreed, key=lambda o: prod(p.utilities[o] for p in peers))
            return {"status": "agreed", "option": best, "rounds": rnd,
                    "messages": messages, "transcript": transcript}
        for p in peers:
            p.concede()
    # Consolidation checkpoint: peers could not converge, so an explicit rule decides.
    feasible = [o for o in peers[0].utilities
                if all(p.utilities[o] >= p.reservation for p in peers)]
    pool = feasible or list(peers[0].utilities)
    best = max(pool, key=lambda o: sum(p.utilities[o] for p in peers))
    return {"status": "consolidated_needs_review", "option": best, "rounds": max_rounds,
            "messages": messages, "transcript": transcript}


if __name__ == "__main__":
    peers = make_peers()
    for p in peers:
        print(f"{p.name:10} utilities:", p.utilities)
    outcome = negotiate(peers)
    for t in outcome["transcript"]:
        print(f"round {t['round']}:", {k: len(v) for k, v in t["offers"].items()})
    print(f"\n{outcome['status']}: {outcome['option']} "
          f"after {outcome['rounds']} rounds, {outcome['messages']} messages")

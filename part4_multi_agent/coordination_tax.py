"""Back-of-envelope numbers for the coordination tax.

Messages per coordination round, for N worker agents:
  hub-based (hierarchical, blackboard, swarm): each agent sends one message to
      the hub and gets one back, plus one hub decision  -> 2N + 1
  peer-to-peer: every agent tells every other agent     -> N(N - 1)

Error amplification: if each hand-off is right with probability p and nothing
checks it, a chain of k hand-offs is right with probability p**k.
"""


def messages_per_round(pattern: str, n_agents: int) -> int:
    if pattern == "peer_to_peer":
        return n_agents * (n_agents - 1)
    if pattern in {"hierarchical", "blackboard", "swarm"}:
        return 2 * n_agents + 1
    raise ValueError(f"unknown pattern: {pattern}")


def chain_accuracy(p_step: float, handoffs: int) -> float:
    """Probability that an unchecked chain of hand-offs is still correct."""
    return round(p_step ** handoffs, 3)


def checked_chain_accuracy(p_step: float, handoffs: int, catch_rate: float) -> float:
    """Same chain, but a validator after each hand-off catches `catch_rate` of errors
    and the step is redone once (assumed correct after the redo)."""
    p_ok = p_step + (1 - p_step) * catch_rate
    return round(p_ok ** handoffs, 3)


if __name__ == "__main__":
    print(" N  hub-based  peer-to-peer")
    for n in range(2, 11, 2):
        print(f"{n:2}  {messages_per_round('hierarchical', n):9}  {messages_per_round('peer_to_peer', n):12}")
    for k in (3, 5, 10):
        print(f"{k:2} hand-offs at 95%: unchecked {chain_accuracy(0.95, k):.0%}, "
              f"checked (90% catch) {checked_chain_accuracy(0.95, k, 0.9):.0%}")

import pytest

from part4_multi_agent import blackboard, coordination_tax, hierarchical, peer_to_peer, swarm


# --- hierarchical --------------------------------------------------------------

def test_supervisor_happy_path():
    final = hierarchical.build_hierarchical_graph().invoke(hierarchical.initial_state("northwind"))
    assert final["status"] == "done"
    assert final["result"]["change_pct"] == -30.6 and final["result"]["flag"] is True
    assert final["audit"][0].startswith("supervisor: check data-sharing")   # compliance runs first


def test_supervisor_blocks_restricted_retailer_before_touching_data():
    final = hierarchical.build_hierarchical_graph().invoke(hierarchical.initial_state("fabrikam"))
    assert final["status"] == "blocked" and final["data"] is None


def test_supervisor_retries_once_then_escalates():
    wrong_then_right = iter([-25.0, -30.6])
    final = hierarchical.build_hierarchical_graph(lambda d: next(wrong_then_right)).invoke(
        hierarchical.initial_state("northwind"))
    assert final["status"] == "done" and final["retries"] == 1

    always_wrong = hierarchical.build_hierarchical_graph(lambda d: -25.0)
    assert always_wrong.invoke(hierarchical.initial_state("northwind"))["status"] == "escalated"


# --- peer-to-peer --------------------------------------------------------------

def test_peers_reach_agreement_within_budget():
    out = peer_to_peer.negotiate(peer_to_peer.make_peers())
    assert out["status"] == "agreed"
    assert out["option"] == "Hourly micro-batch, reserved slots"
    assert out["messages"] == out["rounds"] * 3 * 2


def test_agreement_respects_every_reservation_value():
    peers = peer_to_peer.make_peers()
    out = peer_to_peer.negotiate(peers)
    assert all(p.utilities[out["option"]] >= p.reservation for p in peers)


def test_no_agreement_falls_back_to_consolidation_checkpoint():
    out = peer_to_peer.negotiate(peer_to_peer.make_peers(), max_rounds=2)
    assert out["status"] == "consolidated_needs_review"


# --- blackboard ----------------------------------------------------------------

def test_blackboard_accepts_after_revision():
    final = blackboard.build_blackboard_graph(blackboard.SCRIPTED_DRAFTS).invoke(blackboard.initial_board())
    assert final["status"] == "accepted"
    assert "fabrikam" in final["final"].lower()
    assert [p["author"] for p in final["posts"]].count("drafting") == 2


def test_blackboard_stops_when_budget_is_spent():
    stuck = blackboard.build_blackboard_graph(blackboard.SCRIPTED_DRAFTS[:1])
    final = stuck.invoke(blackboard.initial_board())
    assert final["status"] == "stopped_needs_review"
    assert final["round"] <= blackboard.MAX_ROUNDS + 1


def test_blackboard_posts_are_append_only_audit_trail():
    final = blackboard.build_blackboard_graph(blackboard.SCRIPTED_DRAFTS).invoke(blackboard.initial_board())
    rounds = [p["round"] for p in final["posts"]]
    assert rounds == sorted(rounds)


# --- swarm ---------------------------------------------------------------------

def test_every_store_is_checked_twice_by_different_scouts():
    stores = [f"S{i:02}" for i in range(1, 13)]
    shards = swarm.assign_shards(stores, 6)
    for s in stores:
        holders = [i for i, shard in enumerate(shards) if s in shard]
        assert len(holders) == 2


def test_quorum_filters_the_noisy_scout():
    final = swarm.build_swarm_graph().invoke(swarm.initial_state())
    assert [c["store"] for c in final["confirmed"]] == ["S03", "S09"]
    assert final["rejected"] == ["S06"]
    assert final["scouts_used"] == 6


def test_swarm_refuses_to_exceed_scout_cap():
    with pytest.raises(ValueError):
        swarm.build_swarm_graph(n_scouts=swarm.MAX_SCOUTS + 1)


# --- coordination tax ----------------------------------------------------------

def test_peer_to_peer_messages_grow_quadratically():
    assert coordination_tax.messages_per_round("peer_to_peer", 10) == 90
    assert coordination_tax.messages_per_round("hierarchical", 10) == 21


def test_unchecked_chains_lose_accuracy():
    assert coordination_tax.chain_accuracy(0.95, 10) == pytest.approx(0.599, abs=0.001)
    assert coordination_tax.checked_chain_accuracy(0.95, 10, 0.9) > 0.9

"""Blackboard: agents post to shared memory, a controller decides who acts next.

The board is the LangGraph state. Every post is appended (never overwritten)
with its author and round, so the board doubles as an audit trail.

  research agent    posts findings
  drafting agent    writes or revises the proposal
  critique agent    annotates issues in the latest draft
  validator         updates the confidence score

The controller (aggregator / decider) reads the board and picks the next
agent. It also owns termination: stop when confidence is high enough, when
the round budget is spent, or when the board grows past its size limit.
"""
import operator
from typing import Annotated, Callable, Optional, TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.types import Command

from part4_multi_agent.retail_data import WEEKLY_UNITS, change_vs_prior_avg_pct

CONFIDENCE_TARGET = 0.9
MAX_ROUNDS = 8          # controller decisions
MAX_BOARD_ENTRIES = 20  # guards against memory overload


class Post(TypedDict):
    round: int
    author: str
    kind: str           # finding | draft | issue | confidence
    content: object


class Board(TypedDict):
    problem: str
    posts: Annotated[list[Post], operator.add]
    round: int
    status: Optional[str]
    final: Optional[str]


def latest(posts: list[Post], kind: str) -> Optional[Post]:
    return next((p for p in reversed(posts) if p["kind"] == kind), None)


def after(posts: list[Post], kind: str, ref: Optional[Post]) -> list[Post]:
    """Posts of a kind that came after a reference post."""
    if ref is None:
        return []
    start = posts.index(ref)
    return [p for p in posts[start + 1:] if p["kind"] == kind]


# --- specialist agents (stand-ins for LLM agents) --------------------------

def research_agent(board: Board) -> dict:
    findings = [{"retailer": r, "latest": s[-1], "change_pct": change_vs_prior_avg_pct(s)}
                for r, s in WEEKLY_UNITS.items()]
    return {"posts": [{"round": board["round"], "author": "research", "kind": "finding",
                       "content": f} for f in findings]}


def make_drafting_agent(drafts: list[str]):
    """Replays scripted drafts in order; a real system would call a model here."""
    calls = {"n": 0}
    def drafting_agent(board: Board) -> dict:
        text = drafts[min(calls["n"], len(drafts) - 1)]   # a stuck model repeats itself
        calls["n"] += 1
        return {"posts": [{"round": board["round"], "author": "drafting", "kind": "draft",
                           "content": text}]}
    return drafting_agent


def critique_agent(board: Board) -> dict:
    draft = latest(board["posts"], "draft")["content"]
    issues = []
    for f in (p["content"] for p in board["posts"] if p["kind"] == "finding"):
        if f["change_pct"] < -15 and f["retailer"] not in draft.lower():
            issues.append(f"missing {f['retailer']} ({f['change_pct']}%)")
        if f["retailer"] in draft.lower() and f"{abs(f['change_pct'])}%" not in draft:
            issues.append(f"{f['retailer']} figure should be {abs(f['change_pct'])}%")
    posts = [{"round": board["round"], "author": "critique", "kind": "issue", "content": i}
             for i in issues] or [{"round": board["round"], "author": "critique",
                                   "kind": "issue", "content": None}]   # None = no issues
    return {"posts": posts}


def validator_agent(board: Board) -> dict:
    draft = latest(board["posts"], "draft")
    open_issues = [p for p in after(board["posts"], "issue", draft) if p["content"]]
    findings = [p for p in board["posts"] if p["kind"] == "finding"]
    covered = sum(1 for p in findings if p["content"]["retailer"] in draft["content"].lower())
    score = round(0.5 * covered / len(findings) + 0.5 * (0 if open_issues else 1), 2)
    return {"posts": [{"round": board["round"], "author": "validator", "kind": "confidence",
                       "content": score}]}


# --- controller ---------------------------------------------------------------

def controller(board: Board) -> Command:
    rnd = board["round"] + 1
    posts = board["posts"]
    def go(node, **update):
        return Command(goto=node, update={"round": rnd, **update})

    draft = latest(posts, "draft")
    conf = latest(posts, "confidence")

    if conf and conf["content"] >= CONFIDENCE_TARGET and posts.index(conf) > posts.index(draft):
        return go(END, status="accepted", final=draft["content"])
    if rnd > MAX_ROUNDS or len(posts) >= MAX_BOARD_ENTRIES:
        return go(END, status="stopped_needs_review", final=draft["content"] if draft else None)
    if not any(p["kind"] == "finding" for p in posts):
        return go("research")
    if draft is None:
        return go("drafting")
    issues = after(posts, "issue", draft)
    if not issues:
        return go("critique")
    if any(p["content"] for p in issues):
        return go("drafting")                      # revise against the open issues
    if not after(posts, "confidence", draft):
        return go("validator")
    return go("drafting")                          # validated but below target


def build_blackboard_graph(drafts: list[str]):
    g = StateGraph(Board)
    g.add_node("controller", controller)
    g.add_node("research", research_agent)
    g.add_node("drafting", make_drafting_agent(drafts))
    g.add_node("critique", critique_agent)
    g.add_node("validator", validator_agent)
    g.add_edge(START, "controller")
    for agent in ("research", "drafting", "critique", "validator"):
        g.add_edge(agent, "controller")
    return g.compile()


SCRIPTED_DRAFTS = [
    "Weekly review: Northwind fell 30.6% versus its prior three-week average.",
    "Weekly review: Northwind fell 30.6% and Fabrikam fell 30.7% versus their prior "
    "three-week averages. Contoso grew 2.5%.",
]


def initial_board(problem: str = "Draft this week's sales review") -> dict:
    return {"problem": problem, "posts": [], "round": 0, "status": None, "final": None}


if __name__ == "__main__":
    final = build_blackboard_graph(SCRIPTED_DRAFTS).invoke(initial_board())
    for p in final["posts"]:
        print(f"r{p['round']:<2} {p['author']:9} {p['kind']:10} {p['content']}")
    print(f"\n{final['status']} after {final['round']} controller rounds, {len(final['posts'])} posts")
    print("final:", final["final"])

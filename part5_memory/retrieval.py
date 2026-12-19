"""Hybrid retrieval and the memory orchestrator.

score = w_sem * semantic relevance + w_rec * recency + w_imp * importance
      + w_ent * entity match + w_tmp * temporal match

The weights are not fixed: the orchestrator reads the query's intent first and
picks the memory sources and weights that fit it. A relevance gate runs before
ranking, so a query unrelated to anything stored gets no memories at all.
"""
import re
from dataclasses import dataclass, field
from datetime import datetime

from part5_memory.embedding import cosine, embed
from part5_memory.records import MemoryRecord, Namespace
from part5_memory.store import MemoryStore, Principal
from part5_memory.writer import find_project, find_values

MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


@dataclass
class QueryPlan:
    intent: str
    kinds: set[str]
    weights: dict[str, float]
    include_history: bool = False      # also return superseded facts, with their validity
    search_archive: bool = False       # pull verbatim evidence from the archive
    month: int | None = None
    attribute: str | None = None       # "What <attribute> does X use?": the thing being asked about
    notes: list[str] = field(default_factory=list)


ASKED = re.compile(r"\bwhat ([a-z][a-z ]*?) (?:does|did|do|is|are|was|were) ")


def asked_attribute(q: str) -> str | None:
    m = ASKED.search(q)
    return m.group(1).strip() if m and m.group(1).strip() not in {"", "exactly"} else None


def plan_query(query: str) -> QueryPlan:
    q = query.lower()
    month = next((i + 1 for i, m in enumerate(MONTHS) if re.search(rf"\b{m}[a-z]*\b", q)), None)
    history = bool(re.search(r"\b(before|previously|used to|history|last year|originally)\b", q))
    if re.search(r"\b(exactly|what did we say|verbatim|quote)\b", q):
        return QueryPlan("verbatim", set(), {}, search_archive=True, month=month)
    if re.search(r"\b(process|procedure|normal|how do we|steps)\b", q):
        return QueryPlan("procedural", {"procedural"},
                         {"sem": 0.6, "rec": 0.1, "imp": 0.3, "ent": 0.0, "tmp": 0.0})
    if re.search(r"\b(prefer|preference|like my)\b", q):
        return QueryPlan("preference", {"preference"},
                         {"sem": 0.5, "rec": 0.3, "imp": 0.2, "ent": 0.0, "tmp": 0.0})
    if re.search(r"\b(why|reject|rejected|decide|decided|agreed|approved|final)\b", q):
        return QueryPlan("decision", {"episodic", "semantic"},
                         {"sem": 0.35, "rec": 0.05, "imp": 0.3, "ent": 0.2, "tmp": 0.1},
                         include_history=True, search_archive=q.startswith("why"), month=month)
    if re.search(r"\b(yesterday|just|recent|recently|last week)\b", q):
        return QueryPlan("recent", {"episodic", "semantic"},
                         {"sem": 0.3, "rec": 0.5, "imp": 0.1, "ent": 0.1, "tmp": 0.0})
    return QueryPlan("fact", {"semantic", "episodic"},
                     {"sem": 0.4, "rec": 0.05, "imp": 0.15, "ent": 0.35, "tmp": 0.05},
                     include_history=history, month=month, attribute=asked_attribute(q))


SLOT_WORDS = {"database": "database", "db": "database", "authentication": "authentication",
              "auth": "authentication", "orchestration": "orchestration", "cloud": "cloud"}


def entity_match(r: MemoryRecord, query: str) -> float:
    """Share of the query's entities (values, project, asked-about slot) the memory matches."""
    q = query.lower()
    wanted = set(find_values(q)) | ({find_project(q)} - {None})
    slots = {s for w, s in SLOT_WORDS.items() if re.search(rf"\b{w}\b", q)}
    have = {e.lower() for e in r.entities}
    hits = len(wanted & have) + sum(1 for s in slots if r.slot and r.slot.endswith("/" + s))
    total = len(wanted) + len(slots)
    return hits / total if total else 0.0


def score(r: MemoryRecord, query: str, plan: QueryPlan, now: datetime) -> dict[str, float]:
    parts = {
        "sem": max(0.0, cosine(embed(query), r.embedding)),
        "rec": 0.99 ** max(0, (now - r.created_at).days),          # exponential decay per day
        "imp": r.importance,
        "ent": entity_match(r, query),
        "tmp": 1.0 if plan.month and r.created_at.month == plan.month else 0.0,
    }
    parts["total"] = sum(plan.weights.get(k, 0) * v for k, v in parts.items())
    return parts


@dataclass
class Retrieved:
    record: MemoryRecord
    score: float


MIN_RELEVANCE = 0.15   # below this, a memory has nothing to do with the query


def covers(r: MemoryRecord, attribute: str) -> bool:
    """Does this memory say anything about the attribute asked for?

    Any word of the attribute counts ("auth provider", "database engine"), and a
    plural matches its singular ("databases"). A word matches if it names the
    memory's slot or appears in the memory's text.
    """
    content = set(re.findall(r"[a-z0-9]+", r.content.lower()))
    for word in attribute.split():
        for w in {word, word[:-1] if word.endswith("s") else word}:
            slot = SLOT_WORDS.get(w)
            if (slot and r.slot and r.slot.endswith("/" + slot)) or w in content:
                return True
    return False


def relevance(r: MemoryRecord, query: str) -> float:
    """Is this memory about the query at all? Recency and importance don't count here."""
    return max(cosine(embed(query), r.embedding), entity_match(r, query))


def retrieve(store: MemoryStore, who: Principal, ns: Namespace, query: str,
             now: datetime, k: int = 5,
             min_relevance: float = MIN_RELEVANCE) -> tuple[QueryPlan, list[Retrieved], list]:
    plan = plan_query(query)
    candidates = store.authorized_records(who, ns)                      # 1. authorize
    candidates = [r for r in candidates if r.kind in plan.kinds]        # 2. metadata filter
    if not plan.include_history:
        candidates = [r for r in candidates if r.is_current]
    # Relevance gate: a recent, important memory about something else must not
    # leak into an unrelated answer (over-personalization). No hits is a valid result.
    candidates = [r for r in candidates if relevance(r, query) >= min_relevance]
    # Abstention: "What message queue does Project X use?" shares words with every
    # Project X memory, but none of them is about a message queue. Similar is not
    # the same as answering; if nothing covers the attribute, return nothing.
    if plan.attribute:
        candidates = [r for r in candidates if covers(r, plan.attribute)]
        if not candidates:
            plan.notes.append(f"abstain: nothing stored about '{plan.attribute}'")
    ranked = sorted((Retrieved(r, score(r, query, plan, now)["total"]) for r in candidates),
                    key=lambda x: x.score, reverse=True)[:k]              # 3. hybrid rank
    evidence = (store.search_archive(who, ns, query, month=plan.month)
                if plan.search_archive else [])
    return plan, ranked, evidence

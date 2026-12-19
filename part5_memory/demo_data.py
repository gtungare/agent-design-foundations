"""Synthetic history: nine months of Project X conversations, plus another user's project.

Everything here is invented for the example.
"""
from datetime import datetime

from part5_memory.records import Message, Namespace
from part5_memory.store import MemoryStore, Principal

ALICE = Namespace("acme", "alice", "project-x")
BOB = Namespace("acme", "bob", "project-y")
NOW = datetime(2026, 12, 19)

_HISTORY = [
    # (conversation, message id, date, role, text)
    ("conv-101", 1, "2026-01-10", "user", "For Project X we will use PostgreSQL as the primary database."),
    ("conv-101", 2, "2026-01-10", "assistant", "Noted. I will design the schema for PostgreSQL."),
    ("conv-101", 3, "2026-01-10", "user", "Thanks."),
    ("conv-140", 14, "2026-02-02", "user", "Let's use Okta for authentication on Project X."),
    ("conv-188", 40, "2026-03-14", "user", "Set the API gateway timeout to 29 seconds and the client retry timeout to 10 seconds."),
    ("conv-188", 41, "2026-03-14", "assistant", "Done. Gateway timeout 29 seconds, client retry timeout 10 seconds."),
    ("conv-188", 42, "2026-03-14", "user", "Sounds good."),
    ("conv-230", 77, "2026-05-20", "user", "Architecture review: the security team rejected Approach A because of shared database credentials."),
    ("conv-230", 78, "2026-05-20", "user", "The team selected Approach B after the architecture review."),
    ("conv-260", 122, "2026-07-03", "user", "We moved off PostgreSQL because write latency spiked during the holiday load test."),
    ("conv-260", 123, "2026-07-03", "user", "We migrated Project X to DynamoDB."),
    ("conv-301", 150, "2026-08-11", "user", "Always run security validation before generating a production deployment."),
    ("conv-301", 151, "2026-08-11", "user", "I prefer concise architecture summaries with the diagram first."),
    ("conv-355", 190, "2026-09-12", "user", "Security approved architecture version 3 for Project X."),
    ("conv-355", 191, "2026-09-12", "user", "Great."),
    ("conv-402", 240, "2026-12-18", "user", "Compare architecture A and B for the reporting service."),
    ("conv-402", 241, "2026-12-18", "assistant", "B keeps reads on DynamoDB and moves aggregates to a nightly job."),
    ("conv-402", 242, "2026-12-18", "user", "Let's go with B, and add a cache in front of the aggregates."),
    ("conv-402", 243, "2026-12-18", "user", "What security risks do you see?"),
]

_OTHER_USER = [
    ("conv-900", 1, "2026-06-01", "user", "Project Y uses MongoDB for the confidential pricing data."),
]


def _msgs(rows):
    return [Message(c, i, datetime.fromisoformat(d), role, text) for c, i, d, role, text in rows]


def build_store() -> MemoryStore:
    store = MemoryStore()
    for msg in _msgs(_HISTORY):
        store.ingest(ALICE, msg)
    for msg in _msgs(_OTHER_USER):
        store.ingest(BOB, msg)
    return store


def alice() -> Principal:
    return Principal("alice", {ALICE.key()})


def recent_turns() -> list[Message]:
    return [m for m in _msgs(_HISTORY) if m.conversation_id == "conv-402"]


def all_messages() -> list[Message]:
    return _msgs(_HISTORY)

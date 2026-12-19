"""Storage: long-term memories plus the full conversation archive.

Every read takes the caller's authorized namespaces and filters on them FIRST.
Nothing outside those namespaces is ever scored, ranked or returned, so a
ranking bug can't leak another user's or project's memory.
"""
from dataclasses import dataclass, field

from part5_memory.consolidation import consolidate
from part5_memory.embedding import cosine, embed
from part5_memory.records import MemoryRecord, Message, Namespace
from part5_memory.writer import MemoryWriter


class AuthorizationError(Exception):
    pass


@dataclass
class Principal:
    """Who is asking, and which namespaces they may read."""
    user: str
    allowed: set[str]                  # Namespace.key() values

    def check(self, ns: Namespace) -> None:
        if ns.key() not in self.allowed:
            raise AuthorizationError(f"{self.user} may not access {ns.key()}")


@dataclass
class MemoryStore:
    records: list[MemoryRecord] = field(default_factory=list)
    archive: dict[str, list[tuple[Message, list[float]]]] = field(default_factory=dict)
    writer: MemoryWriter = field(default_factory=MemoryWriter)
    write_log: list[str] = field(default_factory=list)
    quarantine: list[MemoryRecord] = field(default_factory=list)

    # --- write path ------------------------------------------------------------
    def ingest(self, ns: Namespace, msg: Message, trusted: bool = True) -> None:
        """Archive every message; promote only what the writer judges durable.

        `trusted=False` marks content the user didn't write themselves: a web page,
        a retrieved document, a tool result, another agent's output. It is archived
        and can still become an ordinary fact, but it can never become a procedural
        memory (an instruction the agent will follow) without review. Poisoned
        procedures are how memory attacks turn into actions.
        """
        self.archive.setdefault(ns.key(), []).append((msg, embed(msg.text)))
        record = self.writer.write(ns, msg)
        if not record:
            return
        if not trusted and record.kind == "procedural":
            self.quarantine.append(record)
            self.write_log.append(f"quarantined {record.id} [procedural from untrusted source]")
            return
        self.write_log += consolidate(self.records, record)

    # --- read path (authorization first) ---------------------------------------
    def authorized_records(self, who: Principal, ns: Namespace) -> list[MemoryRecord]:
        who.check(ns)
        return [r for r in self.records if r.namespace == ns]

    def search_archive(self, who: Principal, ns: Namespace, query: str, k: int = 3,
                       month: int | None = None, min_ratio: float = 0.6):
        """Verbatim evidence. Keeps hits scoring at least `min_ratio` of the best hit."""
        who.check(ns)
        q = embed(query)
        scored = [(cosine(q, vec), msg) for msg, vec in self.archive.get(ns.key(), [])
                  if month is None or msg.timestamp.month == month]
        scored = sorted(scored, key=lambda p: p[0], reverse=True)[:k]
        best = scored[0][0] if scored else 0.0
        return [m for s, m in scored if s > 0 and s >= min_ratio * best]

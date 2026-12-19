"""Self-managed memory: give the model tools to edit and search its own memory (MemGPT style).

Three tiers, as in MemGPT (Packer et al.):

  working context   in the prompt. Small, always visible, edited with append/replace.
  recall storage    every past message. Searched, never edited by the model.
  archival storage  long-term text the model chooses to keep. Inserted and searched.

There is no search tool for working context because it is already in the prompt.
When the conversation queue grows past its budget, the oldest messages are evicted
(they remain in recall storage) and a "memory pressure" alert asks the model to
save anything important before it scrolls out of view.

Every method here is a tool the agent can call. The model decides when to call
them; this module only enforces limits, scoping and pagination.
"""
from dataclasses import dataclass, field

from part5_memory.context import count_tokens
from part5_memory.embedding import cosine, embed
from part5_memory.records import Message, Namespace
from part5_memory.store import MemoryStore, Principal

PAGE_SIZE = 3


@dataclass
class Page:
    results: list[str]
    page: int
    pages: int
    total: int

    def render(self) -> str:
        head = f"Showing {len(self.results)} of {self.total} results (page {self.page}/{max(self.pages, 1)}):"
        return "\n".join([head, *[f"  {r}" for r in self.results]])


def _paginate(items: list[str], page: int) -> Page:
    pages = (len(items) + PAGE_SIZE - 1) // PAGE_SIZE
    start = (page - 1) * PAGE_SIZE
    return Page(items[start:start + PAGE_SIZE], page, pages, len(items))


@dataclass
class SelfManagedMemory:
    who: Principal
    ns: Namespace
    store: MemoryStore                         # recall storage lives in store.archive
    working_limit: int = 60                    # tokens allowed in working context
    queue_limit: int = 40                      # tokens allowed in the message queue
    working_context: list[str] = field(default_factory=list)
    queue: list[Message] = field(default_factory=list)
    archival: list[tuple[str, list[float]]] = field(default_factory=list)
    alerts: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.who.check(self.ns)                # authorize once, before any tool runs

    # --- the queue manager (not a tool: runs on every message) ------------------
    def receive(self, msg: Message) -> list[str]:
        """Add a message to the queue and recall storage; evict on overflow."""
        self.store.ingest(self.ns, msg)
        self.queue.append(msg)
        alerts = []
        used = sum(count_tokens(m.text) for m in self.queue)
        if used > 0.7 * self.queue_limit:
            alerts.append("System alert: memory pressure. Save anything important to working context.")
        while sum(count_tokens(m.text) for m in self.queue) > self.queue_limit and len(self.queue) > 1:
            self.queue.pop(0)                  # still searchable in recall storage
        self.alerts += alerts
        return alerts

    # --- working context tools ----------------------------------------------
    def working_context_append(self, text: str) -> str:
        used = sum(count_tokens(t) for t in self.working_context)
        if used + count_tokens(text) > self.working_limit:
            return "error: working context full. Replace or move something to archival storage first."
        self.working_context.append(text)
        return "ok"

    def working_context_replace(self, old: str, new: str) -> str:
        for i, line in enumerate(self.working_context):
            if old in line:
                self.working_context[i] = line.replace(old, new)
                return "ok"
        return f"error: '{old}' not found in working context"

    # --- recall storage: search only ------------------------------------------
    def recall_search(self, query: str, page: int = 1) -> Page:
        words = query.lower().split()
        msgs = sorted((m for m, _ in self.store.archive.get(self.ns.key(), [])),
                      key=lambda m: m.timestamp, reverse=True)       # newest first
        hits = [f"[{m.timestamp:%m/%d/%Y}] {m.text}" for m in msgs
                if all(w in m.text.lower() for w in words)]
        return _paginate(hits, page)

    # --- archival storage: insert and search ----------------------------------
    def archival_insert(self, text: str) -> str:
        self.archival.append((text, embed(text)))
        return "ok"

    def archival_search(self, query: str, page: int = 1) -> Page:
        q = embed(query)
        ranked = sorted(((cosine(q, v), t) for t, v in self.archival), reverse=True)
        return _paginate([t for s, t in ranked if s > 0], page)

    def prompt(self) -> str:
        """What the model actually sees on its next turn."""
        return "\n".join(["[working context]", *self.working_context,
                          "[recent messages]", *[f"{m.role}: {m.text}" for m in self.queue]])


if __name__ == "__main__":
    from datetime import datetime

    ns = Namespace("acme", "sam", "personal")
    mem = SelfManagedMemory(Principal("sam", {ns.key()}), ns, MemoryStore(), queue_limit=25)

    def say(i, when, text, role="user"):
        return mem.receive(Message(f"c{i}", i, datetime(*when), role, text))

    say(1, (2023, 10, 12), "james and I actually first met at six flags")
    say(2, (2024, 1, 14), "i love six flags, been like 100 times")
    alerts = say(3, (2024, 2, 7), "fun, my boyfriend james baked me a birthday cake")
    print(alerts[0] if alerts else "(no alert)")
    # The model reacts to the alert by saving what matters before it scrolls away:
    mem.working_context_append("Birthday is February 7")
    mem.working_context_append("Boyfriend named James")
    say(4, (2024, 2, 14), "actually james and i broke up")
    mem.working_context_replace("Boyfriend named James", "Ex-boyfriend named James")
    print("\n" + mem.prompt())
    print("\nrecall_search('six flags'):")
    print(mem.recall_search("six flags").render())
    for doc in ["The Nobel Prizes, beginning in 1901, are awarded annually.",
                "The 1901 Nobel Prize in Physics was awarded to Wilhelm Conrad Rontgen.",
                "The Nobel Prize in Chemistry recognises advances in chemistry.",
                "Six Flags is a chain of amusement parks.",
                "Physics is the study of matter and energy."]:
        mem.archival_insert(doc)
    print("\narchival_search('nobel physics'):")
    print(mem.archival_search("nobel physics").render())

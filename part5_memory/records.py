"""Memory records: what a long-term memory looks like once it leaves the conversation.

Every record carries three things a production memory needs:
  - a namespace (tenant, user, project), so retrieval can be authorized first
  - provenance (conversation and message ids), so "why do you remember that?" has an answer
  - a validity window, so a fact can be superseded without being deleted
"""
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal, Optional

MemoryKind = Literal["semantic", "episodic", "procedural", "preference"]


@dataclass(frozen=True)
class Namespace:
    tenant: str
    user: str
    project: str

    def key(self) -> str:
        return f"{self.tenant}/{self.user}/{self.project}"


@dataclass
class Message:
    conversation_id: str
    message_id: int
    timestamp: datetime
    role: str                  # "user" or "assistant"
    text: str


@dataclass
class MemoryRecord:
    id: str
    namespace: Namespace
    kind: MemoryKind
    content: str
    entities: list[str]
    importance: float                  # 0..1, set by the memory writer
    created_at: datetime
    source_conversation: str
    source_messages: list[int]
    slot: Optional[str] = None         # e.g. "project-x/database": facts in one slot can conflict
    value: Optional[str] = None        # e.g. "DynamoDB"
    valid_from: Optional[datetime] = None
    valid_to: Optional[datetime] = None          # None = still current
    superseded_by: Optional[str] = None
    confidence: float = 0.8
    reinforcements: int = 1
    embedding: list[float] = field(default_factory=list, repr=False)

    @property
    def is_current(self) -> bool:
        return self.valid_to is None

    def provenance(self) -> str:
        msgs = f"{min(self.source_messages)}-{max(self.source_messages)}" \
            if len(self.source_messages) > 1 else str(self.source_messages[0])
        return f"{self.source_conversation}, messages {msgs}, {self.created_at:%Y-%m-%d}"

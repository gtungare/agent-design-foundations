"""The memory writer: decides what becomes long-term memory.

It scores each message for importance, novelty and durability, classifies it
(semantic, episodic, procedural, preference) and attaches provenance. Chit-chat
never becomes memory; neither do one-off details, which stay searchable in the
archive instead.

The rules below are a deterministic stand-in for an LLM extraction call, so the
pipeline runs offline. In production, replace `extract` with a model call that
returns the same `Candidate` shape, and keep everything around it.
"""
import re
from dataclasses import dataclass
from typing import Optional

from part5_memory.embedding import embed
from part5_memory.records import MemoryKind, MemoryRecord, Message, Namespace

# Known values and the slot they fill. A real system would resolve entities with a model.
VALUE_SLOTS = {
    "postgresql": "database", "postgres": "database", "dynamodb": "database", "mongodb": "database",
    "okta": "authentication", "cognito": "authentication",
    "langgraph": "orchestration", "aws": "cloud", "gcp": "cloud",
}
CANONICAL = {"postgres": "postgresql"}
DISPLAY = {"postgresql": "PostgreSQL", "dynamodb": "DynamoDB", "mongodb": "MongoDB", "okta": "Okta",
           "cognito": "Cognito", "langgraph": "LangGraph", "aws": "AWS", "gcp": "GCP"}

CHITCHAT = {"thanks", "thank you", "ok", "okay", "sounds good", "great", "got it", "cool", "perfect"}
ADOPT = re.compile(r"\b(use|uses|using|migrated|moved to|switch(?:ed)? to|selected|chose|standardi[sz]e on)\b")
EVENT = re.compile(r"\b(approved|rejected|decided|agreed|review|selected)\b")
REASON = re.compile(r"\bbecause\b")
PROCEDURE = re.compile(r"\b(always|never|must|before (?:generating|deploying|releasing))\b")
PREFERENCE = re.compile(r"\b(i prefer|i'd prefer|please always|i like)\b")


@dataclass
class Candidate:
    kind: MemoryKind
    importance: float
    slot: Optional[str] = None
    value: Optional[str] = None


def find_values(text: str) -> list[str]:
    found = []
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if word in VALUE_SLOTS:
            canon = CANONICAL.get(word, word)
            if canon not in found:
                found.append(canon)
    return found


def find_project(text: str) -> Optional[str]:
    m = re.search(r"\bproject ([a-z0-9]+)\b", text.lower())
    return f"project-{m.group(1)}" if m else None


def extract(msg: Message) -> Optional[Candidate]:
    text = msg.text.lower().strip(" .!")
    if text in CHITCHAT or len(text.split()) < 4:
        return None                                    # never memory
    values = find_values(text)
    if PREFERENCE.search(text):
        return Candidate("preference", 0.6)
    if PROCEDURE.search(text):
        return Candidate("procedural", 0.8)
    if REASON.search(text) and values:
        return Candidate("episodic", 0.8)              # why a decision was made
    if EVENT.search(text):
        return Candidate("episodic", 0.9)              # what happened, and when
    if ADOPT.search(text) and values:
        value = values[-1]                             # "migrated from A to B" -> B
        return Candidate("semantic", 0.7, slot=VALUE_SLOTS[value], value=value)
    return None                                        # one-off detail: archive only


class MemoryWriter:
    def __init__(self) -> None:
        self._next_id = 1

    def write(self, ns: Namespace, msg: Message) -> Optional[MemoryRecord]:
        cand = extract(msg)
        if cand is None:
            return None
        project = find_project(msg.text) or ns.project
        record = MemoryRecord(
            id=f"m{self._next_id:04d}", namespace=ns, kind=cand.kind, content=msg.text,
            entities=sorted(set(find_values(msg.text) + [project])), importance=cand.importance,
            created_at=msg.timestamp, source_conversation=msg.conversation_id,
            source_messages=[msg.message_id],
            slot=f"{project}/{cand.slot}" if cand.slot else None,
            value=DISPLAY.get(cand.value, cand.value) if cand.value else None,
            valid_from=msg.timestamp, embedding=embed(msg.text))
        self._next_id += 1
        return record

"""Hierarchical compression: messages -> episodes -> session summary.

Instead of folding a whole conversation into one ever-growing summary (which
loses detail every time it is rewritten), the conversation is cut into
episodes at topic boundaries, and each episode gets its own summary. A query
about authentication can then retrieve the authentication episode alone.
"""
import re
from dataclasses import dataclass

from part5_memory.records import Message

TOPICS = {
    "authentication": r"\b(auth|authentication|okta|cognito|sso|login)\b",
    "database": r"\b(database|postgres\w*|dynamodb|mongodb|schema)\b",
    "orchestration": r"\b(langgraph|orchestrat\w*|agent graph)\b",
    "security": r"\b(security|threat|credential\w*|encrypt\w*)\b",
    "deployment": r"\b(deploy\w*|release|rollout|kubernetes)\b",
    "api": r"\b(api|gateway|timeout)\b",
}
DECISION = re.compile(r"\b(decided|agreed|selected|approved|rejected|use|migrated)\b", re.I)


def topic_of(text: str) -> str | None:
    for topic, pattern in TOPICS.items():
        if re.search(pattern, text, re.I):
            return topic
    return None


@dataclass
class Episode:
    topic: str
    messages: list[Message]

    def summary(self) -> str:
        """Extractive stand-in for an LLM summary: keep the decision lines."""
        decisions = [m.text for m in self.messages if DECISION.search(m.text)]
        body = " ".join(decisions) or self.messages[0].text
        first, last = self.messages[0], self.messages[-1]
        return (f"[{self.topic}] {body} (messages {first.message_id}-{last.message_id}, "
                f"{first.timestamp:%Y-%m-%d})")


def segment(messages: list[Message]) -> list[Episode]:
    """Start a new episode at every new conversation and whenever the topic changes.
    Untagged turns ("Thanks.", "Sounds good.") stay with the current episode."""
    episodes: list[Episode] = []
    for msg in messages:
        topic = topic_of(msg.text)
        same_conv = bool(episodes) and episodes[-1].messages[-1].conversation_id == msg.conversation_id
        if same_conv and (topic is None or topic == episodes[-1].topic):
            episodes[-1].messages.append(msg)
        else:
            episodes.append(Episode(topic or "general", [msg]))
    return episodes


def topic_summaries(episodes: list[Episode]) -> dict[str, list[str]]:
    """The next level up: every episode summary, grouped by topic."""
    out: dict[str, list[str]] = {}
    for e in episodes:
        out.setdefault(e.topic, []).append(e.summary())
    return out

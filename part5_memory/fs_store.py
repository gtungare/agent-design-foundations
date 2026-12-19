"""A filesystem memory backend: every memory is a file.

    memory/
      procedural/AGENTS.md            rules and skills the agent follows
      semantic/<topic>.md             facts, one line each, with sources
      semantic/preferences.md         how this user likes to work
      episodic/events.md              decisions and events, with dates and sources
      episodic/conversations/<id>.json  raw conversation logs

Hierarchy comes for free, people can read and edit the files, and the agent's
memory tools are the ones it already has: list, read, write and grep. This is
the simplest backend that works; move to a database or a knowledge graph when
you need ranking, metadata filters or relationship queries.
"""
import json
import re
from pathlib import Path

from part5_memory.records import MemoryRecord, Message


class FileMemory:
    def __init__(self, root: Path) -> None:
        self.root = Path(root).resolve()
        for sub in ("procedural", "semantic", "episodic/conversations"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)

    def _safe(self, rel: str) -> Path:
        path = (self.root / rel).resolve()
        if path != self.root and self.root not in path.parents:
            raise ValueError(f"path escapes memory root: {rel}")   # no ../ tricks
        return path

    def write_record(self, r: MemoryRecord) -> Path:
        if r.kind == "procedural":
            path = self.root / "procedural" / "AGENTS.md"
        elif r.kind == "episodic":
            path = self.root / "episodic" / "events.md"
        elif r.kind == "preference":
            path = self.root / "semantic" / "preferences.md"
        else:
            topic = (r.slot or "general").split("/")[-1]
            path = self.root / "semantic" / f"{topic}.md"
        status = "" if r.is_current else f" (superseded {r.valid_to:%Y-%m-%d})"
        with path.open("a", encoding="utf-8") as f:
            f.write(f"- {r.content}{status} [source: {r.provenance()}]\n")
        return path

    def write_conversation(self, conversation_id: str, messages: list[Message]) -> Path:
        path = self.root / "episodic" / "conversations" / f"{conversation_id}.json"
        rows = [{"id": m.message_id, "ts": m.timestamp.isoformat(), "role": m.role, "text": m.text}
                for m in messages]
        path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        return path

    def ls(self, rel: str = ".") -> list[str]:
        return sorted(str(p.relative_to(self.root)) for p in self._safe(rel).rglob("*") if p.is_file())

    def read(self, rel: str) -> str:
        return self._safe(rel).read_text(encoding="utf-8")

    def grep(self, pattern: str, rel: str = ".") -> list[tuple[str, str]]:
        rx = re.compile(pattern, re.I)
        hits = []
        for name in self.ls(rel):
            for line in self.read(name).splitlines():
                if rx.search(line):
                    hits.append((name, line.strip()))
        return hits

"""Consolidation: keep long-term memory consistent as facts change.

  - same slot, same value      -> reinforce the existing memory (no duplicate)
  - same slot, different value -> close the old memory's validity window and
                                  link it to the new one (superseded, not deleted)
  - duplicate content          -> reinforce instead of storing twice
"""
from part5_memory.records import MemoryRecord


def consolidate(existing: list[MemoryRecord], new: MemoryRecord) -> list[str]:
    """Apply `new` to `existing` in place. Returns a log of what happened."""
    log = []
    same_ns = [r for r in existing if r.namespace == new.namespace and r.is_current]
    dup = next((r for r in same_ns if r.content.lower() == new.content.lower()), None)
    if dup:
        dup.reinforcements += 1
        dup.confidence = min(1.0, dup.confidence + 0.05)
        return [f"reinforced {dup.id} (duplicate)"]
    if new.slot:
        for old in (r for r in same_ns if r.slot == new.slot):
            if old.value == new.value:
                old.reinforcements += 1
                old.confidence = min(1.0, old.confidence + 0.05)
                old.source_messages += new.source_messages
                return [f"reinforced {old.id} ({old.value})"]
            old.valid_to = new.valid_from
            old.superseded_by = new.id
            log.append(f"superseded {old.id} ({old.value}, valid "
                       f"{old.valid_from:%b %Y} to {old.valid_to:%b %Y}) with {new.id} ({new.value})")
    existing.append(new)
    log.append(f"stored {new.id} [{new.kind}]")
    return log

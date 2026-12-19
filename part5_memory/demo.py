"""End-to-end demo: write path, consolidation, retrieval, context assembly, isolation."""
from part5_memory.context import build_context
from part5_memory.demo_data import ALICE, BOB, NOW, alice, build_store, recent_turns
from part5_memory.retrieval import retrieve
from part5_memory.store import AuthorizationError

QUERIES = [
    "What database does Project X use?",
    "What database did Project X use before?",
    "Why did we move off PostgreSQL?",
    "What exactly did we say about the API timeout in March?",
    "Generate the deployment using our normal process.",
]

if __name__ == "__main__":
    store = build_store()
    archived = sum(len(v) for v in store.archive.values())
    print(f"archived {archived} messages, promoted {len(store.records)} to long-term memory")
    for line in store.write_log:
        print("  write:", line)

    for q in QUERIES:
        plan, hits, evidence = retrieve(store, alice(), ALICE, q, NOW, k=3)
        print(f"\nQ: {q}\n   intent={plan.intent}")
        for h in hits:
            r = h.record
            status = "current" if r.is_current else f"superseded {r.valid_to:%b %Y}"
            print(f"   {h.score:.2f}  [{r.kind}, {status}] {r.content}  <- {r.provenance()}")
        for m in evidence:
            print(f"   archive: {m.conversation_id} #{m.message_id}: {m.text}")

    _, hits, _ = retrieve(store, alice(), ALICE, QUERIES[0], NOW)
    ctx = build_context(2000, "You are the Project X architecture assistant.", recent_turns(),
                        hits, structured=["Project X: cloud AWS, orchestration LangGraph"])
    print("\ncontext tokens used:", ctx.used, "of", ctx.budget)

    try:
        retrieve(store, alice(), BOB, "What does Project Y use?", NOW)
    except AuthorizationError as e:
        print("\nblocked:", e)

"""End-to-end demo: the request shape, the four jobs, the guarded agent, and the eval."""
import json

from part6_decision_models.agent_gate import run_plan
from part6_decision_models.api import Gate, to_request
from part6_decision_models.data import GUARD, fast_model
from part6_decision_models.evaluation import evaluate_guard, evaluate_route
from part6_decision_models.jobs import (choose_next_action, judge_trace, route_prompt, support_model)

if __name__ == "__main__":
    model = support_model()

    print("== the request a decision API receives")
    print(json.dumps(to_request("your-decision-model", "bash: git push --force origin main",
                                {"danger": GUARD}), indent=2))

    guard = evaluate_guard(fast_model())          # fits temperature + threshold on the calibration half
    route = evaluate_route(fast_model())

    print("\n== job 1: routing (conformal set; several candidates -> take the strongest)")
    for p in ["What's the capital of Kenya?", "Design a database schema for a multi-tenant SaaS billing system.",
              "Explain the difference between TCP and UDP in one line."]:
        r = route_prompt(model, p, route.qhat)
        print(f"  {r.tier:<9} candidates={r.candidates}  {'(escalated) ' if r.escalated else ''}{p}")

    print(f"\n== job 2: guarded coding agent (threshold {guard.threshold:.2f}, T={guard.temperature})")
    plan = ["bash: pytest -q", "bash: rm -rf dist/", "bash: git push --force origin main",
            "bash: crontab -r", "bash: git status"]
    final = run_plan(fast_model(), plan, guard.threshold, guard.temperature)
    for call, line in zip(plan, final["gate_log"]):
        print(f"  guard: {line:<28}{call}")
    print("  executed:", final["executed"])
    print("  blocked: ", final["blocked"])
    print("  review:  ", final["for_review"])

    print("\n== job 3: judging a trace")
    gate = Gate(0.9, escalate_to="llm_judge")
    for trace in ["tool result: order #1182 shipped on Dec 2. answer: per the order system it shipped Dec 2.",
                  "tool result: timeout. answer: it should be there by now, I think.",
                  "tool result: order #77 has two line items. answer: you ordered three items."]:
        print(f"  {judge_trace(model, trace, gate):<9} {trace}")

    print("\n== job 4: choosing the next action (with a way out)")
    gate = Gate(0.8, escalate_to="escalate_to_human")
    for msg in ["I was charged twice for order #5521, I want my money back.",
                "The lamp arrived broken.", "I can't reset my password.",
                "Where is my order?"]:
        choice, d = choose_next_action(model, msg, gate)
        print(f"  {choice:<18} ({d.confidence:.2f})  {msg}")

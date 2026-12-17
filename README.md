# Agent Design Foundations

Runnable, tested code for the article series **Data Foundations for AI Agents**.

| Part | Article | Code |
|---|---|---|
| 2 | *Foundations of Agent Design: Why Every Reliable AI Agent Is a State Machine* | [`part2_state_machines/`](part2_state_machines) |
| 3 | *Making Agents Smarter: Reasoning, Reflection and Test-Time Compute* | [`part3_smarter_agents/`](part3_smarter_agents) |

Part 1 (agent skills) lives in [enterprise-agent-skills](https://github.com/gtungare/enterprise-agent-skills).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q                                           # 12 tests, no API key needed
```

Every example runs offline with a scripted stand-in model, so results are repeatable.
To use a real model, install its provider package, set its API key, and set `AGENT_MODEL`:

```bash
pip install langchain-anthropic        # or langchain-openai, etc.
export AGENT_MODEL="anthropic:<model-name>"
```

## What's inside

### Part 2: state machines

| File | Shows |
|---|---|
| `tool_agent.py` | A tool-calling agent as an explicit state machine: guards, a retry budget, graceful failure, checkpointing |
| `reducers_demo.py` | Why parallel branches need reducers (`InvalidUpdateError` without one) |

```bash
python -m part2_state_machines.tool_agent
python -m part2_state_machines.reducers_demo
```

### Part 3: smarter agents

| File | Shows |
|---|---|
| `react_agent.py` | A ReAct agent with LangChain `create_agent`: tools, structured output (`ToolStrategy`), call-limit middleware, checkpointing |
| `reflection_loop.py` | Draft, critique, revise as a LangGraph state machine, with a round budget and escalation to a human |
| `test_time_compute.py` | Best-of-N with a verifier, sequential refinement, and relative ranking with a judge |
| `verifiers.py` | The deterministic checks that make all of the above trustworthy |

```bash
python -m part3_smarter_agents.react_agent
python -m part3_smarter_agents.reflection_loop
python -m part3_smarter_agents.test_time_compute
```

## Design principles

- **Code decides, models propose.** Every loop has a guard written in plain Python.
- **Every loop has a budget** and a named way out.
- **Verify before you trust.** Deterministic checks catch fluent but wrong answers.
- **Tests run offline.** Scripted models keep behavior repeatable in CI.

All data in this repo is synthetic. Tested with LangGraph 1.3 and LangChain 1.7.

## License

MIT
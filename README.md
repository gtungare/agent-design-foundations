# Agent Design Foundations

Runnable, tested code for the article series **Data Foundations for AI Agents**.

| Part | Article | Code |
|---|---|---|
| 2 | *Foundations of Agent Design: Why Every Reliable AI Agent Is a State Machine* | [`part2_state_machines/`](part2_state_machines) |
| 3 | *Making Agents Smarter: Reasoning, Reflection and Test-Time Compute* | [`part3_smarter_agents/`](part3_smarter_agents) |
| 4 | *From One Agent to Many: The Four Multi-Agent Patterns and the Coordination Tax* | [`part4_multi_agent/`](part4_multi_agent) |

Part 1 (agent skills) lives in [enterprise-agent-skills](https://github.com/gtungare/enterprise-agent-skills).

> **No API key needed.** Every example runs offline with a scripted stand-in model, so you can clone and run it right away, at no cost, with the same results every time. Set `AGENT_MODEL` to use a real model instead (see below).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q                                           # 26 tests, no API key needed
```

### Why no API key?

- **Part 2** doesn't call a model at all: the agent is a LangGraph state machine of plain Python steps, and the flaky tool is a local function.
- **Part 3** uses `ScriptedChatModel` (`common/scripted_model.py`), a stand-in that replays pre-written model responses. LangChain's `create_agent` treats it like a real LLM, so the agent loop, tool calls, structured output and call limits all really run.
- **Part 4** agents are plain functions standing in for model-backed agents, so the coordination logic (routing, negotiation, the board, the quorum) runs exactly as it would with real ones.
- The sample data is fixed in the code, so the tests can check exact answers.

The scripted model shows how the agent machinery behaves, not how well a real model reasons.

### Using a real model (optional)

Install the provider package, set its API key, and set `AGENT_MODEL` (format `provider:model-name`):

```bash
pip install langchain-anthropic        # or langchain-openai, etc.
export ANTHROPIC_API_KEY="your-key"    # or OPENAI_API_KEY
export AGENT_MODEL="anthropic:<model-name>"
python -m part3_smarter_agents.react_agent
```

On Windows PowerShell:

```powershell
python -m pip install langchain-anthropic
$env:ANTHROPIC_API_KEY = "your-key"
$env:AGENT_MODEL = "anthropic:<model-name>"
python -m part3_smarter_agents.react_agent
```

Never commit an API key. Setting it in the terminal keeps it out of git.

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

### Part 4: multi-agent patterns

| File | Shows |
|---|---|
| `hierarchical.py` | A supervisor delegating to retrieval, planning, execution, validation and compliance agents, with a retry budget and escalation |
| `peer_to_peer.py` | Three peers (cost, speed, robustness) negotiating a pipeline design, with reservation values and a consolidation checkpoint |
| `blackboard.py` | Agents posting to shared memory while a controller picks the next agent and owns termination |
| `swarm.py` | Parallel scouts via LangGraph `Send`, redundant coverage, and a quorum consolidator that filters a noisy scout |
| `coordination_tax.py` | Message counts per pattern and how unchecked hand-offs amplify errors |

```bash
python -m part4_multi_agent.hierarchical
python -m part4_multi_agent.peer_to_peer
python -m part4_multi_agent.blackboard
python -m part4_multi_agent.swarm
python -m part4_multi_agent.coordination_tax
```

## Design principles

- **Code decides, models propose.** Every loop has a guard written in plain Python.
- **Every loop has a budget** and a named way out.
- **Verify before you trust.** Deterministic checks catch fluent but wrong answers.
- **Tests run offline.** Scripted models keep behavior repeatable in CI.

All data in this repo is synthetic. Tested with LangGraph 1.3 and LangChain 1.7.

## License

MIT

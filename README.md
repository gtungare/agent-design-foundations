# Agent Design Foundations

Runnable, tested code for the article series **Data Foundations for AI Agents**.

| Part | Article | Code |
|---|---|---|
| 2 | *Foundations of Agent Design: Why Every Reliable AI Agent Is a State Machine* | [`part2_state_machines/`](part2_state_machines) |
| 3 | *Making Agents Smarter: Reasoning, Reflection and Test-Time Compute* | [`part3_smarter_agents/`](part3_smarter_agents) |
| 4 | *From One Agent to Many: The Four Multi-Agent Patterns and the Coordination Tax* | [`part4_multi_agent/`](part4_multi_agent) |
| 5 | *Agent Memory: How to Build an Agent That Remembers a Million Conversations* | [`part5_memory/`](part5_memory) |
| 6 | *Decision Models: When Your Agent Should Choose, Not Write* | [`part6_decision_models/`](part6_decision_models) |
| 7 | *Mistral 7B from Scratch* (in progress) | [`part7_mistral_from_scratch/`](part7_mistral_from_scratch) |

Part 1 (agent skills) lives in [enterprise-agent-skills](https://github.com/gtungare/enterprise-agent-skills).

> **No API key needed.** Every example runs offline with a scripted stand-in model, so you can clone and run it right away, at no cost, with the same results every time. Set `AGENT_MODEL` to use a real model instead (see below).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q                                           # 77 tests (Parts 2-6), no API key needed
```

Part 7 also needs PyTorch: `pip install -r part7_mistral_from_scratch/requirements.txt` (55 more tests). Without it, its tests are skipped and the rest still run.

### Why no API key?

- **Part 2** doesn't call a model at all: the agent is a LangGraph state machine of plain Python steps, and the flaky tool is a local function.
- **Part 3** uses `ScriptedChatModel` (`common/scripted_model.py`), a stand-in that replays pre-written model responses. LangChain's `create_agent` treats it like a real LLM, so the agent loop, tool calls, structured output and call limits all really run.
- **Part 4** agents are plain functions standing in for model-backed agents, so the coordination logic (routing, negotiation, the board, the quorum) runs exactly as it would with real ones.
- **Part 5** uses a deterministic hashing embedder and a rule-based memory writer as stand-ins for an embedding model and an LLM extraction call, so the whole memory pipeline runs offline.
- **Part 6** uses a keyword-based stand-in decision model, deliberately overconfident, so calibration, thresholds and conformal sets can be shown with exact, repeatable numbers.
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

### Part 5: agent memory

| File | Shows |
|---|---|
| `records.py` | A memory record with a namespace, provenance and a validity window |
| `writer.py` | The memory writer: what becomes memory (semantic, episodic, procedural, preference) and what stays archive-only |
| `consolidation.py` | Reinforcing repeated facts and superseding changed ones without deleting history |
| `store.py` | Long-term memory plus the full archive, with authorization checked before any read |
| `retrieval.py` | Intent-aware hybrid scoring (semantic, recency, importance, entity, temporal) and the orchestrator |
| `context.py` | Token-budgeted context assembly and budget-based working memory |
| `episodes.py` | Conversation-aware segmentation into topic episodes, with per-episode summaries |
| `workflows.py` | Procedural memory learned from successful trajectories, reused and composed on new tasks; lessons from failed runs |
| `memgpt_tools.py` | Self-managed memory: working-context append/replace, recall and archival search with pagination, queue eviction with a memory-pressure alert |
| `evaluation.py` | A verifiable memory eval: LongMemEval-style abilities plus over-personalization, isolation and poisoning checks |
| `fs_store.py` | A filesystem memory backend: procedural, semantic and episodic memory as files, searched with grep |
| `demo.py` | Nine months of synthetic Project X history, five query types and a blocked cross-user read |

```bash
python -m part5_memory.demo
python -m part5_memory.workflows
python -m part5_memory.memgpt_tools
python -m part5_memory.evaluation
```

### Part 6: decision models

| File | Shows |
|---|---|
| `api.py` | A provider-neutral decision-model interface: typed questions (Noul, Choice, Score), a probability per answer, the threshold gate, the request shape |
| `stand_in.py` | An offline stand-in decision model with an adjustable temperature |
| `data.py` | Labeled guardrail and routing cases, hard ones included, with a fixed calibration/test split |
| `calibration.py` | ECE, Brier score, temperature scaling, threshold selection and split conformal prediction |
| `jobs.py` | The four jobs: routing, guardrail, judging and next action (with a `none_of_these` way out) |
| `agent_gate.py` | A LangGraph coding agent whose tool calls pass through a decision-model guardrail |
| `compounding.py` | Task success over runs of decisions, with and without the gate |
| `evaluation.py` | The harness: accuracy, calibration, coverage at an error budget, conformal coverage, compounding |

```bash
python -m part6_decision_models.demo
python -m part6_decision_models.evaluation
```

### Part 7: Mistral 7B from scratch

The Mistral 7B architecture (Jiang et al., [arXiv:2310.06825](https://arxiv.org/abs/2310.06825)) rebuilt in plain PyTorch, one building block per step, each with its own tests and a runnable demo. A tiny version trains on a laptop CPU in under two minutes, and the same code is built to load the real 7B weights (Step 9). See [`part7_mistral_from_scratch/README.md`](part7_mistral_from_scratch/README.md).

```bash
python -m part7_mistral_from_scratch.step07_train          # train the tiny model
python -m part7_mistral_from_scratch.step08_rolling_cache  # sliding window + rolling cache
```

## Design principles

- **Code decides, models propose.** Every loop has a guard written in plain Python.
- **Every loop has a budget** and a named way out.
- **Verify before you trust.** Deterministic checks catch fluent but wrong answers.
- **Tests run offline.** Scripted models keep behavior repeatable in CI.

All data in this repo is synthetic. Tested with LangGraph 1.3 and LangChain 1.7.

## License

MIT

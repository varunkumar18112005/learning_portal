---
slug: ai-agents
summary: An AI agent is an LLM that works in a loop. It decides on actions, calls tools, observes the results and continues until a goal is met. Learn when to use agents versus fixed workflows, the core loop (ReAct), tools, memory and planning, stopping conditions and budgets, compounding error, human-in-the-loop checkpoints, guardrails and sandboxing, evaluating agents on task success, and the main agent patterns. A traced agent runtime is built and reliability is quantified in code.
difficulty: intermediate
minutes: 50
prerequisites: [function-calling, prompt-engineering, rag]
visualizations: [agent-workflow]
next: multi-agent
tags: [ai agents, agentic ai, react, tool use, planning, memory, agent loop, human in the loop, guardrails, agent evaluation, workflows vs agents]
practice:
  - q: "When should you build a fixed workflow instead of an autonomous agent?"
    solution: "When the steps are known in advance and the same for every input, e.g. extract fields, validate them, then write to a database. Workflows (prompt chains, routing, parallel steps written in code) are more predictable, cheaper, faster and easier to test. Use agents when the number and order of steps depend on intermediate results and can't be predicted, e.g. debugging code, open-ended research or multi-system troubleshooting. Many systems mix the two: a workflow with one agentic step."
  - q: "An agent performs 10 dependent steps, each succeeding with probability 0.95. What is the end-to-end success rate, and how can you improve it?"
    solution: "0.95¹⁰ = 0.60. Errors compound. Improve it with fewer steps (better tools that do more per call), verification after critical steps (tests, schema checks, re-reading results), the ability to retry or recover from tool errors, human checkpoints for risky actions, better tool descriptions and prompts, and a stronger model for planning. Raising per-step success to 0.99 gives 0.99¹⁰ = 0.90."
interview:
  - q: "Design a coding agent that fixes failing tests in a repository. What components and safeguards does it need?"
    a: "Loop: read the issue and test output → explore code (search and read-file tools) → plan → edit files (patch tool) → run tests (sandboxed shell) → observe → iterate until the tests pass or the budget runs out. Components: an LLM with a system prompt defining goals and conventions; tools with clear schemas (list files, grep, read, apply patch, run command with timeouts); context management (summarise long outputs, keep a scratchpad of findings); budgets (max steps, tokens, wall-clock time); and a termination check (tests green plus lint). Safeguards: run in an isolated container with no production credentials and restricted network; an allowlist of commands; human review before merging (the agent opens a PR, never pushes to main); prompt-injection awareness (repo content is untrusted); and tracing of every step. Evaluate on a benchmark of real issues (SWE-bench-style success rate), plus cost and time per task and the rate of harmful actions."
quiz:
  - kind: mcq
    prompt: "The ReAct pattern interleaves:"
    options: ["Training and testing", "Reasoning, actions (tool calls) and observations", "Encoding and decoding", "Retrieval and indexing"]
    answer: 1
    explanation: "Thought → Action → Observation loop."
  - kind: numeric
    prompt: "End-to-end success of 5 independent steps at 90% each? (3 decimals)"
    answer: 0.59
    tolerance: 0.001
    explanation: "0.9⁵ = 0.590."
  - kind: mcq
    prompt: "A key safeguard for agents that take real-world actions is:"
    options: ["Higher temperature", "Human approval for irreversible or high-risk actions", "More tools", "Longer prompts"]
    answer: 1
    explanation: "Human-in-the-loop."
---

## [overview] What is an AI agent?

An **agent** = LLM + tools + a loop: the model decides what to do next based on the goal and what it has observed so far.

```text
goal ─▶ [LLM decides] ─▶ tool call ─▶ [runtime executes] ─▶ observation ─┐
            ▲                                                             │
            └─────────────────────────────────────────────────────────────┘
        until: goal met (final answer) | budget exhausted | needs human
```

| Building block | Role |
|---|---|
| Model | reasoning, planning, choosing tools |
| Tools | search, code execution, APIs, databases, file ops, browser |
| Memory | short-term (context), long-term (vector store, files, DB) |
| Planning | implicit (ReAct), explicit plans, task lists, reflection |
| Runtime | executes tools, enforces budgets/permissions, traces |
| Guardrails | input/output checks, approvals, sandboxing |

Workflows vs agents (a spectrum): prompt chaining → routing → parallelisation → orchestrator-workers → evaluator-optimizer → autonomous agent.

## [why] Why this matters for AI engineers

- Agents automate **multi-step, open-ended tasks**: coding, research, data analysis, customer operations, IT troubleshooting.
- They introduce new engineering problems: **compounding errors, cost blow-ups, non-determinism, security** (agents that act can do damage).
- Knowing when *not* to use an agent is as important as building one.

## [intuition] The intuition

A chatbot answers; an agent gets things done. Think of an intern with a laptop: you give a goal, they search, try things, check results and adjust — and you set rules about what they may do without asking (read files: fine; send money: ask first). The more steps they take alone, the more small mistakes can pile up, so you give them good tools, checkpoints and a time limit.

## [technical] How it works

### The loop (ReAct style)

1. System prompt: role, goal, tools, constraints, output format, stop criteria.
2. Model emits reasoning + tool call(s) → runtime validates and executes → returns observation.
3. Repeat; finish with a final answer or hand off to a human.

### Reliability engineering

- **Budgets**: max steps, tokens, time, cost; graceful stop with partial results.
- **Verification**: tests, validators, re-reading outputs, a "check your work" step.
- **Error recovery**: informative tool errors, retries, alternative tools.
- **Context management**: summarise long observations, keep notes, use sub-agents.
- **Human-in-the-loop**: approvals for irreversible actions; escalation paths.
- **Security**: least privilege, sandboxed code execution, network egress limits, treat all tool output (web pages, files, emails) as untrusted — prompt injection is the top agent risk.

### Evaluation

Task success rate on realistic task suites (with environment state checks), steps/tokens/cost per task, harmful or disallowed actions, robustness to tool failures, trajectory review.

```pysnippet
import anthropic
client = anthropic.Anthropic()
messages = [{"role": "user", "content": goal}]
for step in range(20):                                    # budget
    resp = client.messages.create(model="claude-sonnet-5-5", max_tokens=2048, system=SYSTEM, tools=TOOLS, messages=messages)
    messages.append({"role": "assistant", "content": resp.content})
    if resp.stop_reason != "tool_use":
        break                                             # final answer
    results = [run_tool_safely(b) for b in resp.content if b.type == "tool_use"]   # validate, approve, execute, trace
    messages.append({"role": "user", "content": results})
```

## [simple] A simple program to start with

An agent works in a loop: think, act, look at the result, repeat.

```python
goal = 20
number = 5

for step in range(1, 10):
    if number == goal:                       # check
        print("Goal reached!")
        break
    if number * 2 <= goal:                   # think
        action = "double"
        number = number * 2                  # act
    else:
        action = "add 1"
        number = number + 1
    print("step", step, action, "->", number)
```

```output
step 1 double -> 10
step 2 double -> 20
Goal reached!
```

**What it does:** Nobody wrote down the exact steps. The agent looks at where it is and chooses the next action. In a real agent, a language model makes that choice. The limit of 9 steps stops it from running for ever.

## [example] Worked example: budgeting an agent

Average task: 12 steps; each step sends ~6,000 input tokens (growing context) and gets 400 output tokens. Tokens ≈ 12 × 6,400 = 76,800 per task. At illustrative prices of $3 / $15 per million input/output tokens: 12 × (6,000 × 3 + 400 × 15)/1e6 = $0.29 per task. Prompt caching of the stable prefix and context compaction can cut input cost substantially; a step cap of 30 bounds the worst case at ~$0.72.

## [python_full] Full program (longer)

```python
import numpy as np, re, json

# An agent runtime with tools, budget, approvals and tracing.
# The 'policy' below is a scripted stand-in for the LLM's decisions so the example runs offline;
# in a real agent, decide() is a model call that sees the goal, tools and the trace so far.
KB = {"refund policy": "Refunds are allowed within 30 days of delivery.",
      "order ORD-981": "Delivered on 2026-11-20. Total 54.99 USD."}
def search_kb(query):
    hits = [v for k, v in KB.items() if any(w in k for w in query.lower().split())]
    return hits or ["no results"]
def days_between(a, b):
    from datetime import date
    return abs((date.fromisoformat(b) - date.fromisoformat(a)).days)
def issue_refund(order_id, amount):
    return {"refund_id": "RF-77", "order_id": order_id, "amount": amount}
TOOLS = {"search_kb": (search_kb, False), "days_between": (days_between, False), "issue_refund": (issue_refund, True)}  # True = needs approval

def decide(goal, trace):
    """Scripted policy standing in for the LLM: choose the next action from what has been observed."""
    seen = " ".join(json.dumps(t["observation"]) for t in trace)
    if "Refunds are allowed" not in seen:
        return {"tool": "search_kb", "args": {"query": "refund policy"}}
    if "Delivered on" not in seen:
        return {"tool": "search_kb", "args": {"query": "order ORD-981"}}
    if not any(t["action"]["tool"] == "days_between" for t in trace):
        delivered = re.search(r"Delivered on (\d{4}-\d{2}-\d{2})", seen).group(1)
        return {"tool": "days_between", "args": {"a": delivered, "b": "2026-12-14"}}
    days = next(t["observation"] for t in trace if t["action"]["tool"] == "days_between")
    if days <= 30 and not any(t["action"]["tool"] == "issue_refund" for t in trace):
        return {"tool": "issue_refund", "args": {"order_id": "ORD-981", "amount": 54.99}}
    return {"final": f"Order ORD-981 was delivered {days} days ago; " + ("refund issued." if days <= 30 else "outside the 30-day window.")}

def run_agent(goal, approve, max_steps=8):
    trace = []
    for step in range(1, max_steps + 1):
        action = decide(goal, trace)
        if "final" in action:
            return action["final"], trace
        fn, risky = TOOLS[action["tool"]]
        if risky and not approve(action):
            observation = "DENIED by human reviewer"
        else:
            try:
                observation = fn(**action["args"])
            except Exception as e:
                observation = f"error: {e}"
        trace.append({"step": step, "action": action, "observation": observation})
        print(f"step {step}: {action['tool']}({action['args']}) -> {observation}")
    return "stopped: step budget exhausted", trace

answer, trace = run_agent("Customer asks for a refund on ORD-981", approve=lambda a: print(f"  [approval requested for {a['tool']}: granted]") or True)
print("final:", answer)

# Compounding errors: end-to-end success of an n-step task
print(f"\n{'steps':>5s} " + " ".join(f"p={p:<5}" for p in [0.9, 0.95, 0.99]))
for n in [1, 5, 10, 20, 50]:
    print(f"{n:5d} " + " ".join(f"{p ** n:7.3f}" for p in [0.9, 0.95, 0.99]))
# With a verifier that catches 80% of step errors and allows one retry:
p, catch = 0.95, 0.8
p_eff = p + (1 - p) * catch * p
print(f"per-step 0.95 + verifier/retry -> effective {p_eff:.3f}; 10 steps: {p ** 10:.3f} -> {p_eff ** 10:.3f}")

# Cost per task (illustrative prices)
steps, inp, out = 12, 6000, 400
print(f"cost per task ≈ ${steps * (inp * 3 + out * 15) / 1e6:.2f}; worst case at 30 steps ≈ ${30 * (inp * 3 + out * 15) / 1e6:.2f}")
```

## [mistakes] Common mistakes

- **Using an agent for a fixed workflow** — slower, costlier, less reliable.
- **No budgets or stop conditions** → infinite loops and surprise bills.
- **Over-privileged tools** (full shell, production credentials, unrestricted network).
- **Trusting tool output** — web pages and documents can contain prompt injections.
- **No verification step** for critical actions; no human approval for irreversible ones.
- **Evaluating on demos** instead of a task suite with success criteria.
- **Letting context grow unbounded** with raw tool outputs.

## [summary] Key takeaways

- Agents loop: decide → act with tools → observe → repeat, under budgets and guardrails.
- Prefer simple workflows when steps are predictable; use agents for open-ended, multi-step tasks.
- Errors compound over steps — invest in good tools, verification, recovery and human checkpoints.
- Secure agents with least privilege, sandboxing and injection-aware design; evaluate on realistic tasks.

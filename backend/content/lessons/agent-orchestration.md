---
slug: agent-orchestration
summary: Agent orchestration is the engineering that coordinates LLM calls, tools and humans into reliable workflows. Learn the core patterns (prompt chaining, routing, parallelisation, orchestrator–workers, evaluator–optimiser), modelling workflows as state machines and graphs, shared state and reducers, checkpointing and durable execution, human-in-the-loop interrupts, retries and error handling, concurrency limits, and observability. A small graph engine with checkpoints, interrupts and resume is built in code.
difficulty: advanced
minutes: 45
prerequisites: [ai-agents, multi-agent]
visualizations: [agent-workflow]
next: langchain
tags: [agent orchestration, workflows, state machine, graph, checkpointing, durable execution, human in the loop, routing, evaluator optimizer, temporal, observability]
practice:
  - q: "Match each pattern to a use case: routing, parallelisation, evaluator–optimiser."
    solution: "Routing: classify an incoming support message and send it to a billing, technical or sales prompt, or to a cheaper or stronger model. Parallelisation: run independent checks at the same time (toxicity, PII, policy) or split a long document into sections summarised concurrently. Evaluator–optimiser: generate a draft (e.g. a translation or SQL query), have an evaluator score it against criteria or tests, and revise until it passes or a retry limit is reached."
  - q: "Why do long-running agent workflows need checkpointing?"
    solution: "Workflows can run for minutes or days, call flaky external services, and wait for human approval. Without persisted state, a crash, deploy or timeout loses all progress, forcing costly reruns that repeat side effects. Checkpointing saves the state after each step, so the workflow can resume from the last completed step, pause for humans, be inspected (time travel and debugging), and retry only failed steps — ideally with idempotent side effects."
interview:
  - q: "How would you build a document-processing pipeline using LLMs that must handle 100k documents per day reliably?"
    a: "Model it as an explicit workflow, not a free-form agent: ingest → classify or route by document type → extract fields with structured outputs → validate with business rules → resolve low-confidence cases (a second model pass, then a human review queue) → write to downstream systems. Run it on a durable execution or queue platform (Temporal, Celery or SQS workers, Airflow for batches) with per-step retries, exponential backoff and idempotency keys. Persist state per document so failures resume and reruns don't duplicate writes. Use concurrency limits and rate limiting per provider, the batch API for non-urgent work, and caching. Add observability with per-step latency, cost and error dashboards, traces per document and dead-letter queues. Quality comes from offline evals per document type, sampled human audits and drift monitoring. Version prompts and models, and roll out changes with canaries."
quiz:
  - kind: mcq
    prompt: "The evaluator–optimiser pattern:"
    options: ["Runs tasks in parallel", "Iteratively generates, evaluates and revises until criteria are met", "Routes requests", "Caches outputs"]
    answer: 1
    explanation: "Generate → critique → refine loop."
  - kind: mcq
    prompt: "A human-in-the-loop 'interrupt' in a workflow graph:"
    options: ["Crashes the workflow", "Pauses execution and persists state until a human responds, then resumes", "Deletes state", "Skips the step"]
    answer: 1
    explanation: "Needs checkpointing."
  - kind: mcq
    prompt: "Idempotent steps matter for retries because:"
    options: ["They are faster", "Re-running them doesn't duplicate side effects", "They use fewer tokens", "They avoid LLM calls"]
    answer: 1
    explanation: "Safe to retry."
---

## [overview] What is agent orchestration?

Orchestration decides **what runs when, with what state, and what happens on failure** across LLM calls, tools and people.

| Pattern | Shape | Use |
|---|---|---|
| Prompt chaining | A → B → C (with gates) | decomposable tasks |
| Routing | classify → one of N branches | different handling per input type |
| Parallelisation | fan-out → fan-in (sectioning / voting) | independent subtasks, speed |
| Orchestrator–workers | dynamic fan-out decided by an LLM | unpredictable subtasks |
| Evaluator–optimiser | generate ⇄ evaluate loop | iterative refinement |
| Autonomous agent | LLM-chosen loop of tool calls | open-ended tasks |

Infrastructure: graph/state-machine frameworks (LangGraph, LlamaIndex Workflows, Agent SDKs), durable execution (Temporal, Restate, DBOS), queues/schedulers (Celery, SQS, Airflow, Prefect), tracing (OpenTelemetry, LangSmith, Langfuse, Phoenix).

## [why] Why this matters for AI engineers

- Production LLM apps are mostly **workflows with a few agentic steps** — orchestration determines reliability.
- Long-running, multi-step processes need **state, retries, resumability and human approvals**.
- Clear orchestration makes systems **testable and observable**, unlike monolithic prompt loops.

## [intuition] The intuition

Orchestration is the project manager's plan: which tasks run in order, which can happen in parallel, which need sign-off, and what to do if something fails. The LLM calls are the workers; the orchestration is the board on the wall that tracks where every task is, so nothing is lost if someone goes home sick.

## [technical] How it works

### State and graphs

- **State**: typed object passed between nodes (messages, extracted fields, flags). Nodes return *updates*; **reducers** merge them (e.g. append to a list).
- **Edges**: fixed or **conditional** (a function of state) — enables routing and loops.
- **Checkpointer**: persists state after each node (thread/run ID) → resume, time-travel debugging, interrupts.

### Reliability

Per-node retries with backoff, timeouts, idempotency keys, compensation steps (sagas) for multi-system side effects, dead-letter queues, concurrency limits, step/loop caps.

### Human-in-the-loop

Interrupt before risky nodes → persist → notify reviewer → resume with their decision (approve, edit, reject).

```pysnippet
from typing import TypedDict
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
class State(TypedDict):
    ticket: str
    category: str
    draft: str
    approved: bool
g = StateGraph(State)
g.add_node("classify", classify)
g.add_node("draft", draft_reply)
g.add_node("send", send_reply)
g.set_entry_point("classify")
g.add_edge("classify", "draft")
g.add_edge("draft", "send")
g.add_edge("send", END)
app = g.compile(checkpointer=MemorySaver(), interrupt_before=["send"])   # pause for human approval
app.invoke({"ticket": "..."}, config={"configurable": {"thread_id": "t-1"}})
app.invoke(None, config={"configurable": {"thread_id": "t-1"}})          # resume after approval
```

## [simple] A simple program to start with

The orchestrator decides which helper gets each request.

```python
def billing(message):
    return "Billing team: we will check your payment"

def support(message):
    return "Support team: please restart the app"

def route(message):
    if "payment" in message or "refund" in message:
        return billing(message)
    return support(message)

print(route("my payment failed"))
print(route("the app is slow"))
```

```output
Billing team: we will check your payment
Support team: please restart the app
```

**What it does:** `route` reads the message and sends it to the right helper, like a receptionist. A language model can make this decision when simple words are not enough.

## [example] Worked example: evaluator–optimiser budget

Each generate+evaluate round costs ~$0.01 and 4 s. Pass rates: 60% after round 1, 85% after round 2, 93% after round 3. With max 3 rounds: expected rounds = 1 + 0.4 + 0.15 = 1.55 → $0.0155 and 6.2 s per item, 93% pass, 7% to human review.

## [python_full] Full program (longer)

```python
import json, copy

# A tiny graph engine: nodes, conditional edges, reducers, checkpoints, interrupts, retries and resume
class Interrupt(Exception): pass
class Graph:
    def __init__(self):
        self.nodes, self.edges, self.retries = {}, {}, {}
    def node(self, name, retries=0):
        def wrap(fn):
            self.nodes[name] = fn
            self.retries[name] = retries
            return fn
        return wrap
    def edge(self, src, dst):
        self.edges[src] = dst                     # dst: node name or function(state) -> name
    def run(self, state, start, checkpoints, thread, interrupt_before=(), approvals=None, max_steps=20):
        cp = checkpoints.get(thread)
        node, state = (cp["next"], copy.deepcopy(cp["state"])) if cp else (start, state)
        for _ in range(max_steps):
            if node == "END":
                checkpoints[thread] = {"next": "END", "state": state}
                return state
            if node in interrupt_before and not (approvals or {}).get(node):
                checkpoints[thread] = {"next": node, "state": state}
                raise Interrupt(f"waiting for approval before '{node}'")
            for attempt in range(self.retries[node] + 1):
                try:
                    update = self.nodes[node](state)
                    break
                except RuntimeError as e:
                    state["log"].append(f"{node} failed (attempt {attempt + 1}): {e}")
                    if attempt == self.retries[node]:
                        checkpoints[thread] = {"next": node, "state": state}
                        raise
            for k, v in update.items():                                    # reducer: lists append, others overwrite
                state[k] = state.get(k, []) + v if isinstance(v, list) else v
            nxt = self.edges[node]
            node = nxt(state) if callable(nxt) else nxt
            checkpoints[thread] = {"next": node, "state": state}           # checkpoint after every node
        raise RuntimeError("step budget exhausted")

g = Graph()
flaky = {"calls": 0}
@g.node("classify")
def classify(s):
    return {"category": "billing" if "charge" in s["ticket"] else "tech", "log": ["classified"]}
@g.node("draft")
def draft(s):
    n = s.get("revisions", 0) + 1                                          # stand-in for an LLM draft: gets shorter each revision
    text = f"Hello, we reviewed your {s['category']} issue and " + "we will make it right promptly " * max(1, 4 - n) + "."
    return {"draft": text, "revisions": n, "log": [f"draft v{n} ({len(text.split())} words)"]}
@g.node("evaluate")
def evaluate(s):                                                           # deterministic evaluator: length policy
    ok = len(s["draft"].split()) <= 15
    return {"passed": ok, "log": [f"evaluation {'passed' if ok else 'failed: too long'}"]}
@g.node("refund_api", retries=2)
def refund_api(s):
    flaky["calls"] += 1
    if flaky["calls"] < 2:
        raise RuntimeError("503 from payments")       # first call fails, retry succeeds
    return {"refund": "RF-77 (idempotency key: ticket-42)", "log": ["refund issued"]}
@g.node("send")
def send(s):
    return {"sent": True, "log": ["reply sent"]}

g.edge("classify", lambda s: "refund_api" if s["category"] == "billing" else "draft")
g.edge("refund_api", "draft")
g.edge("draft", "evaluate")
g.edge("evaluate", lambda s: "send" if s["passed"] or s["revisions"] >= 3 else "draft")
g.edge("send", "END")

checkpoints = {}
try:
    g.run({"ticket": "I was charged twice", "log": []}, "classify", checkpoints, "t-42", interrupt_before=("send",))
except Interrupt as e:
    print("paused:", e)
    print("checkpoint saved:", json.dumps(checkpoints["t-42"]["state"]["log"]))
final = g.run(None, "classify", checkpoints, "t-42", interrupt_before=("send",), approvals={"send": True})
print("\nresumed after approval ->", final["log"][-1])
print("full log:", final["log"])
print("refund:", final["refund"], "| draft:", final["draft"])

# Worked example: expected cost of an evaluator-optimiser loop
pass_after = [0.60, 0.85, 0.93]
expected_rounds = 1 + (1 - pass_after[0]) + (1 - pass_after[1])
print(f"\nexpected rounds {expected_rounds:.2f} -> ${expected_rounds * 0.01:.4f}, {expected_rounds * 4:.1f}s per item; {1 - pass_after[-1]:.0%} to human review")
```

## [mistakes] Common mistakes

- **One giant prompt loop** instead of explicit, testable steps.
- **No persisted state** — crashes lose progress; reruns duplicate side effects.
- **Unbounded loops** in evaluator–optimiser or agent cycles.
- **Non-idempotent side effects** (double refunds, duplicate emails) on retry.
- **Human approval implemented as blocking waits** in a web request instead of interrupts + resume.
- **No tracing** of node inputs/outputs, latency and cost.

## [summary] Key takeaways

- Use the simplest pattern that works: chaining, routing, parallelisation, orchestrator–workers, evaluator–optimiser, then agents.
- Model workflows as graphs/state machines with typed state, reducers and conditional edges.
- Checkpoint every step for resumability, interrupts and debugging; make side effects idempotent.
- Add retries, budgets, concurrency limits and tracing for production reliability.

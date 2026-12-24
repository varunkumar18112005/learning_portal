---
slug: langgraph
summary: LangGraph builds stateful, controllable agents and workflows as graphs, with nodes that update shared state, conditional edges, cycles for agent loops, reducers such as add_messages, checkpointers for memory and resumption, interrupts for human-in-the-loop, streaming, subgraphs, and the Send API for map-reduce. Learn when a graph beats a prebuilt agent loop, how the ReAct agent graph works (model node → tools node → back), and how to persist conversations. A message-state agent graph with a tool node, a reducer and streaming is rebuilt in Python.
difficulty: advanced
minutes: 45
prerequisites: [agent-orchestration, langchain, function-calling]
visualizations: [agent-workflow]
next: llamaindex
tags: [langgraph, stategraph, agents, reducers, add_messages, checkpointer, interrupts, human in the loop, react agent, map reduce, send api, streaming]
practice:
  - q: "What is a reducer in LangGraph state, and why does the messages key use add_messages?"
    solution: "A reducer defines how a node's returned update is merged into the existing state value. Without one, the value is overwritten. add_messages appends new messages to the list and replaces any existing message with the same ID, so each node can return just its new messages ([AIMessage(...)] or tool results) without copying the whole history, and updates or edits remain possible."
  - q: "Describe the graph behind a prebuilt ReAct agent."
    solution: "START → 'agent' node (calls the chat model with the bound tools on the message history) → a conditional edge: if the last AI message contains tool calls, go to the 'tools' node (ToolNode executes them and appends ToolMessages), then loop back to 'agent'; otherwise go to END. The cycle continues until the model answers without tool calls or the recursion limit is reached."
interview:
  - q: "Why use LangGraph instead of a simple while-loop agent?"
    a: "For simple agents a loop is fine. LangGraph helps when you need explicit control flow, such as mixing deterministic steps with LLM decisions, branching or routing, parallel branches and map-reduce. It provides persistence through checkpointers keyed by thread ID, for multi-turn memory, resuming after failures and time-travel debugging, and human-in-the-loop interrupts that pause before or after nodes and resume with edited state. It also offers streaming of tokens and node updates to UIs, subgraphs for modular multi-agent designs, and deployment and observability tooling (LangGraph Platform, LangSmith). The cost is extra concepts and a framework dependency, so keep graphs small and well-typed, and test nodes as plain functions."
quiz:
  - kind: mcq
    prompt: "In LangGraph, conditional edges:"
    options: ["Always go to END", "Choose the next node based on a function of the current state", "Run nodes in parallel", "Store checkpoints"]
    answer: 1
    explanation: "Routing and loops."
  - kind: mcq
    prompt: "A checkpointer with a thread_id enables:"
    options: ["GPU training", "Persistent conversation memory and resuming workflows", "Tokenization", "Vector search"]
    answer: 1
    explanation: "State saved per thread."
  - kind: mcq
    prompt: "The Send API is used for:"
    options: ["Emails", "Dynamically fanning out work to parallel node invocations (map-reduce)", "Streaming tokens", "Authentication"]
    answer: 1
    explanation: "One Send per item."
---

## [overview] What is LangGraph?

A library for building **stateful, multi-step LLM applications as graphs**.

| Concept | Meaning |
|---|---|
| `StateGraph(State)` | graph over a typed state (TypedDict/Pydantic) |
| Node | function `state -> partial update` |
| Edge / conditional edge | fixed next node / function choosing next node |
| Reducer | how updates merge (`Annotated[list, add_messages]`, `operator.add`) |
| START / END | entry and exit |
| Checkpointer | persists state per `thread_id` (memory, SQLite, Postgres) |
| Interrupt | pause for human input; resume with `Command(resume=...)` |
| Send | dynamic fan-out (map-reduce) |
| Subgraph | a compiled graph used as a node |
| Streaming | `stream_mode="values" | "updates" | "messages"` |

## [why] Why this matters for AI engineers

- Real agents need **control**: deterministic steps, approvals, retries, memory — graphs make this explicit and inspectable.
- LangGraph is a common foundation for **production agents and multi-agent systems** in the Python ecosystem.
- The same ideas (state, reducers, checkpoints, interrupts) transfer to other orchestration frameworks.

## [intuition] The intuition

Picture a flowchart on a whiteboard where each box is a function and the arrows can depend on what just happened — including arrows that loop back. A shared notebook (the state) travels along the arrows; each box writes a few new lines into it. A photocopier (the checkpointer) copies the notebook after every box, so you can pause, resume or rewind.

## [technical] How it works

### ReAct agent as a graph

```pysnippet
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver
from langchain_anthropic import ChatAnthropic

class State(TypedDict):
    messages: Annotated[list, add_messages]
llm = ChatAnthropic(model="claude-sonnet-5-5").bind_tools(tools)
def agent(state: State):
    return {"messages": [llm.invoke(state["messages"])]}
g = StateGraph(State)
g.add_node("agent", agent)
g.add_node("tools", ToolNode(tools))
g.add_edge(START, "agent")
g.add_conditional_edges("agent", tools_condition)
g.add_edge("tools", "agent")
app = g.compile(checkpointer=MemorySaver())
cfg = {"configurable": {"thread_id": "user-42"}}
for update in app.stream({"messages": [("user", "What's 17% of 2,340?")]}, cfg, stream_mode="updates"):
    print(update)
```

### Human-in-the-loop

`interrupt("Approve refund?")` inside a node (or `interrupt_before=["tools"]`) pauses; the app resumes with `app.invoke(Command(resume="yes"), cfg)`.

### Map-reduce with Send

A conditional edge returns `[Send("summarise", {"doc": d}) for d in docs]`; results merge via an `operator.add` reducer into a list; a final node reduces.

## [simple] A simple program to start with

In LangGraph, each box does some work, and arrows decide where to go next. It can also go back.

```python
def write(state):
    state["tries"] = state["tries"] + 1
    state["text"] = "draft " + str(state["tries"])
    return "check"

def check(state):
    if state["tries"] < 3:
        return "write"             # not good enough, go back
    return "end"

boxes = {"write": write, "check": check}
state = {"tries": 0, "text": ""}

box = "write"
while box != "end":
    print("now in:", box)
    box = boxes[box](state)

print("Result:", state["text"])
```

```output
now in: write
now in: check
now in: write
now in: check
now in: write
now in: check
Result: draft 3
```

**What it does:** `state` is the shared memory. `check` sends the work back until the third draft. A simple chain cannot go back; a graph can.

## [example] Worked example: state through one turn

Start: messages = [user "17% of 2,340?"]. Agent node → appends AI message with tool call `calc("0.17*2340")` → condition sees tool call → tools node appends ToolMessage "397.8" → agent node appends AI "17% of 2,340 is 397.8." → no tool calls → END. Checkpoints were written after each node, so the next user message continues the same thread.

## [python] In code

### Build a graph with LangGraph

Install it first with `pip install langgraph`. This example needs no language model, so the flow is easy to see.

```python
from typing import TypedDict
from langgraph.graph import END, START, StateGraph

class State(TypedDict):
    question: str
    answer: str

def refund_team(state):
    return {"answer": "The refund team will contact you."}

def help_desk(state):
    return {"answer": "The help desk will contact you."}

def choose(state):
    return "refund" if "refund" in state["question"].lower() else "help"

graph = StateGraph(State)
graph.add_node("refund", refund_team)
graph.add_node("help", help_desk)
graph.add_conditional_edges(START, choose, ["refund", "help"])
graph.add_edge("refund", END)
graph.add_edge("help", END)
app = graph.compile()

print(app.invoke({"question": "I want a refund"})["answer"])
print(app.invoke({"question": "How do I log in?"})["answer"])
```

Each **node** is a function that updates the state. Each **edge** says where to go next.

## [python_full] How it works inside

Below is a small graph engine in plain Python that works like LangGraph and runs in the browser.

```python
import operator, json, itertools

# A mini LangGraph: typed state with reducers, nodes, conditional edges, a tool node, checkpoints and streaming
_ids = itertools.count(1)
def msg(role, content, **kw):
    return {"id": kw.pop("id", next(_ids)), "role": role, "content": content, **kw}
def add_messages(old, new):                       # append, but replace messages with the same id
    by_id = {m["id"]: i for i, m in enumerate(old)}
    out = list(old)
    for m in new:
        if m["id"] in by_id:
            out[by_id[m["id"]]] = m
        else:
            out.append(m)
    return out
class StateGraph:
    def __init__(self, reducers):
        self.reducers, self.nodes, self.edges = reducers, {}, {}
    def add_node(self, name, fn):
        self.nodes[name] = fn
    def add_edge(self, a, b):
        self.edges[a] = b
    def stream(self, inputs, thread, checkpointer, limit=10):
        state = checkpointer.get(thread, {k: [] for k in self.reducers})
        state = self.merge(state, inputs)
        node = self.edges["START"]
        for _ in range(limit):
            if node == "END":
                break
            update = self.nodes[node](state)
            state = self.merge(state, update)
            checkpointer[thread] = state                              # checkpoint after each node
            yield {node: update}
            nxt = self.edges[node]
            node = nxt(state) if callable(nxt) else nxt
        else:
            raise RecursionError("recursion limit reached")
    def merge(self, state, update):
        out = dict(state)
        for k, v in (update or {}).items():                           # reducer keys merge, others overwrite
            out[k] = self.reducers[k](state.get(k, []), v) if k in self.reducers else v
        return out

TOOLS = {"calc": lambda expr: str(round(eval(expr, {"__builtins__": {}}), 4))}   # demo only: never eval untrusted input in production
def fake_llm(messages):
    """Stand-in for a tool-calling chat model: requests the calculator once, then answers from the tool result."""
    last = messages[-1]
    if last["role"] == "user" and "%" in last["content"]:
        pct, num = last["content"].replace(",", "").split("% of ")
        return msg("ai", "", tool_calls=[{"id": "call_1", "name": "calc", "args": {"expr": f"{float(pct.split()[-1]) / 100}*{float(num.rstrip('?'))}"}}])
    if last["role"] == "tool":
        return msg("ai", f"The answer is {last['content']}.")
    return msg("ai", "How can I help?")
def agent(state):
    return {"messages": [fake_llm(state["messages"])]}
def tool_node(state):
    calls = state["messages"][-1].get("tool_calls", [])
    return {"messages": [msg("tool", TOOLS[c["name"]](**c["args"]), tool_call_id=c["id"]) for c in calls]}
def tools_condition(state):
    return "tools" if state["messages"][-1].get("tool_calls") else "END"

g = StateGraph(reducers={"messages": add_messages})
g.add_node("agent", agent)
g.add_node("tools", tool_node)
g.add_edge("START", "agent")
g.add_edge("agent", tools_condition)
g.add_edge("tools", "agent")
memory = {}
for update in g.stream({"messages": [msg("user", "What is 17% of 2,340?")]}, "user-42", memory):
    node, upd = next(iter(update.items()))
    m = upd["messages"][-1]
    print(f"[{node}] {m['role']}: {m['content'] or json.dumps(m.get('tool_calls'))}")
for update in g.stream({"messages": [msg("user", "thanks!")]}, "user-42", memory):
    print("[second turn]", update["agent"]["messages"][-1]["content"])
print("messages stored for thread user-42:", len(memory["user-42"]["messages"]))

# Reducer behaviour: replacing a message by id (e.g. a human edits the AI draft before sending)
hist = [msg("ai", "Draft: refund 500 USD", id="m7")]
print("after edit:", add_messages(hist, [msg("ai", "Draft: refund 50 USD", id="m7")]))

# Map-reduce with an operator.add reducer (what Send + a list reducer achieve)
docs = ["policy A ...", "policy B ...", "policy C ..."]
summaries = []
for d in docs:
    summaries = operator.add(summaries, [f"summary of {d.split()[1]}"])   # each parallel branch returns [item]
print("reduced:", summaries)
```

## [mistakes] Common mistakes

- **Returning the full state from nodes** instead of partial updates (duplicated messages without reducers).
- **No recursion limit / loop exit** in agent cycles.
- **In-memory checkpointer in production** — use a database-backed saver.
- **Blocking human approval** inside a request instead of interrupt + resume.
- **Huge state objects** (raw documents) checkpointed every step — store references instead.
- **Over-engineering** simple chains into graphs.

## [summary] Key takeaways

- LangGraph models apps as graphs of nodes over typed state, with reducers controlling merges.
- Conditional edges create routing and agent loops (agent ⇄ tools); Send enables map-reduce.
- Checkpointers give per-thread memory, resumability and time travel; interrupts give human-in-the-loop.
- Stream updates to UIs; keep graphs small, typed and testable.

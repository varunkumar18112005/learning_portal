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

### How it works inside

Below is a small graph engine in plain Python that works like LangGraph and runs in the browser.

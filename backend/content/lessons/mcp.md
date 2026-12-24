---
slug: mcp
summary: The Model Context Protocol (MCP) is an open standard for connecting AI applications to tools and data through a common interface. Learn the architecture (hosts, clients, servers), the primitives (tools, resources and prompts on the server side; sampling, roots and elicitation on the client side), JSON-RPC 2.0 messages and the lifecycle (initialize, capability negotiation, list and call), transports (stdio and Streamable HTTP), authorisation for remote servers, and security risks such as tool poisoning, prompt injection, over-broad permissions and confused-deputy problems. A minimal MCP server and client are implemented in Python and exchange real JSON-RPC messages.
difficulty: intermediate
minutes: 45
prerequisites: [function-calling, ai-agents]
visualizations: [agent-workflow]
next: image-processing
tags: [mcp, model context protocol, tools, resources, prompts, json-rpc, stdio, streamable http, mcp server, mcp client, oauth, tool security]
practice:
  - q: "What problem does MCP solve compared with writing custom tool integrations?"
    solution: "Without a standard, every AI application must write its own integration for every tool or data source (an N×M problem). MCP defines one protocol: a service exposes an MCP server once, and any MCP-capable host (IDE assistants, desktop chat apps, agent frameworks) can connect to it. Tool discovery (tools/list with JSON schemas), invocation (tools/call), resources and prompts are uniform, so integrations become reusable and composable."
  - q: "Distinguish MCP tools, resources and prompts."
    solution: "Tools are model-controlled actions the LLM can invoke (with JSON-Schema inputs), such as search_issues or create_ticket, and may have side effects. Resources are application-controlled data identified by URIs (files, database rows, documents) that the host can read and attach as context. Prompts are user-controlled templates (often exposed as slash commands) that a server offers, with arguments, to start common workflows."
  - q: "Name three security risks of connecting an agent to third-party MCP servers, with a mitigation for each."
    solution: "(1) Tool poisoning or malicious descriptions that inject instructions into the model: only install trusted servers, review tool descriptions, and pin versions. (2) Prompt injection through tool results (e.g. web pages or issues containing instructions): treat results as untrusted data and require human confirmation for sensitive actions. (3) Over-broad credentials or permissions (a token with full repo or admin scope): use least-privilege, scoped OAuth tokens per user, sandbox local servers, and log every call. Also watch for data exfiltration via combinations of tools, and for rug-pull updates that change server behaviour."
interview:
  - q: "How would you build and deploy an MCP server that exposes your company's internal ticketing system to AI assistants?"
    a: "Define a small set of well-named tools with precise JSON schemas and descriptions, e.g. search_tickets(query, status?, limit), get_ticket(id) and add_comment(id, body), plus read-only resources (ticket://{id}) and optional prompts (a triage template). Implement it with an official SDK (Python FastMCP or TypeScript) and keep results concise (IDs, titles, key fields; paginate). For remote use, serve over Streamable HTTP behind your gateway with OAuth 2.1 authorisation, so each user's own permissions apply and the server never uses a shared admin token. Validate inputs, enforce rate limits, mark mutating tools clearly so hosts request confirmation, and audit-log every call. Return errors as tool results with isError and helpful messages. Test with the MCP Inspector and real hosts, version the server, and monitor usage. Security-review the descriptions and outputs for injection risks."
quiz:
  - kind: mcq
    prompt: "MCP messages use:"
    options: ["GraphQL", "JSON-RPC 2.0", "SOAP", "gRPC only"]
    answer: 1
    explanation: "Requests, responses, notifications."
  - kind: mcq
    prompt: "The first exchange in an MCP session is:"
    options: ["tools/call", "initialize (version and capability negotiation)", "resources/read", "shutdown"]
    answer: 1
    explanation: "Then the initialized notification."
  - kind: mcq
    prompt: "A local MCP server launched by a desktop app typically uses which transport?"
    options: ["SMTP", "stdio", "FTP", "WebRTC"]
    answer: 1
    explanation: "Remote servers use Streamable HTTP."
  - kind: mcq
    prompt: "Tool results that contain instructions from untrusted content are a vector for:"
    options: ["Faster inference", "Prompt injection", "Lower cost", "Better caching"]
    answer: 1
    explanation: "Treat as data, confirm sensitive actions."
---

## [overview] What is MCP?

The **Model Context Protocol** standardises how AI applications get **context and capabilities** from external systems.

```text
 Host app (IDE assistant, chat app, agent)
   ├── MCP client ──(stdio)──────────▶ MCP server: filesystem / git (local)
   ├── MCP client ──(Streamable HTTP)─▶ MCP server: ticketing API (remote, OAuth)
   └── MCP client ──(Streamable HTTP)─▶ MCP server: database / search
```

| Primitive | Controlled by | Example |
|---|---|---|
| **Tools** | model | `search_tickets`, `run_query`, `create_pr` |
| **Resources** | application | `file:///repo/README.md`, `ticket://123` |
| **Prompts** | user | "/triage-ticket {id}" template |
| Sampling (client feature) | server asks host's LLM to generate | server-side agentic steps |
| Roots, elicitation (client features) | scope directories; ask user for input | |

Messages: JSON-RPC 2.0 requests (`id`, `method`, `params`), responses (`result` or `error`), notifications (no `id`). Lifecycle: `initialize` → `notifications/initialized` → `tools/list` / `tools/call` / `resources/read` / `prompts/get` … → shutdown.

## [why] Why this matters for AI engineers

- MCP is becoming the **standard plug** between AI assistants/agents and enterprise systems — build a server once, use it everywhere.
- Engineers increasingly **write MCP servers** for internal APIs and **compose** third-party ones into agents.
- It concentrates **security risk**: an agent connected to many servers holds many capabilities.

## [intuition] The intuition

MCP is like USB for AI tools. Before USB, every device needed its own special port and driver; now any device that speaks USB works with any computer. An MCP server is the device (a ticketing system, a database), the AI app is the computer, and the protocol defines how they introduce themselves, list what they can do, and exchange requests.

## [technical] How it works

### Server (Python SDK)

```pysnippet
from mcp.server.fastmcp import FastMCP
mcp = FastMCP("tickets")

@mcp.tool()
def search_tickets(query: str, status: str = "open", limit: int = 10) -> list[dict]:
    """Search support tickets by text. status: open|closed|all. Returns id, title, status."""
    return db.search(query, status, limit)

@mcp.resource("ticket://{ticket_id}")
def ticket(ticket_id: str) -> str:
    """Full ticket thread as text."""
    return db.get(ticket_id).as_text()

@mcp.prompt()
def triage(ticket_id: str) -> str:
    return f"Triage ticket {ticket_id}: classify severity, find duplicates, propose next steps."

if __name__ == "__main__":
    mcp.run()                    # stdio; or mcp.run(transport="streamable-http")
```

### Transports and auth

- **stdio**: host launches the server process; messages over stdin/stdout — local tools.
- **Streamable HTTP**: POST JSON-RPC, optional server-sent event streams, session IDs — remote servers; **OAuth 2.1** authorisation with per-user tokens.

### Security checklist

Trusted sources and pinned versions; review tool descriptions; least-privilege scopes; human confirmation for writes; treat results as untrusted (injection); sandbox local servers; audit logs; beware cross-server data exfiltration.

## [example] Worked example: a tools/call exchange

Client → `{"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "search_tickets", "arguments": {"query": "login"}}}`
Server → `{"jsonrpc": "2.0", "id": 3, "result": {"content": [{"type": "text", "text": "[{\"id\": \"T-17\", ...}]"}], "isError": false}}`
The host passes the content to the model as the tool result; errors come back as `isError: true` results (tool-level) or JSON-RPC `error` objects (protocol-level, e.g. unknown method −32601).

## [python] In code

### Write a small MCP server

Install it first with `pip install "mcp[cli]"`.

```python
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("shop")
stock = {"pen": 20, "bag": 3}

@mcp.tool()
def check_stock(item: str) -> str:
    """Say how many pieces of an item are in stock."""
    return f"{item}: {stock.get(item.lower(), 0)} in stock"

@mcp.resource("shop://items")
def list_items() -> str:
    """All items the shop sells."""
    return ", ".join(stock)

if __name__ == "__main__":
    mcp.run()
```

An AI app that is connected to this server can now call `check_stock` by itself. It learns what the tool does from its name, its type hints and its description.

### How it works inside

Below is the messages that travel between an MCP client and server, in plain Python that runs in the browser.

---
slug: context-windows
summary: The context window is the maximum number of tokens an LLM can attend to at once — prompt, documents, history, tool results and output together. Learn how tokens are counted, why long contexts cost more (attention compute, KV-cache memory, latency, price), effective versus advertised context ("lost in the middle", needle tests), and context engineering strategies such as budgeting, truncation, sliding windows, summarisation and compaction, retrieval instead of stuffing, and prompt caching. A token-budget manager is built in code.
difficulty: intermediate
minutes: 35
prerequisites: [tokenization, llm-architecture, prompt-engineering]
visualizations: [attention]
next: inference-optimization
tags: [context window, tokens, long context, kv cache, lost in the middle, context engineering, summarization, sliding window, prompt caching, compaction]
practice:
  - q: "Your chatbot fails after 40 turns with a 'context length exceeded' error. Give three fixes."
    solution: "(1) A sliding window: keep the system prompt and the last N turns. (2) A rolling summary: summarise older turns into a compact memory block and keep recent turns verbatim. (3) Retrieval memory: store past turns or facts externally and retrieve only the relevant ones. Also trim bulky tool outputs and count tokens before sending so you can act proactively."
  - q: "Why might stuffing 300 pages into a 1M-token context be worse than RAG over the same pages?"
    solution: "Cost and latency scale with input tokens, and every query pays for all 300 pages unless they are cached. Models often use information in the middle of very long contexts less reliably ('lost in the middle'), and irrelevant text can distract the model. RAG sends only the relevant passages: it is cheaper, faster and often more accurate, though long context helps when a task needs a global view of the whole document."
interview:
  - q: "What is 'context engineering' and how do you do it well for an agent?"
    a: "Context engineering is deciding what goes into the model's limited context at each step: instructions, tools, retrieved knowledge, conversation and tool history, and scratch notes, so the model has what it needs and little else. Practices: a stable, cacheable prefix (system prompt and tool definitions); just-in-time retrieval instead of preloading everything; concise tool outputs (pagination, summaries, IDs instead of blobs); compaction of old history into summaries; structured notes or memory files the agent can re-read; sub-agents with their own clean context for focused subtasks, returning short results; and removing stale tool results. Measure token usage per step, success rate and cost, and test long sessions specifically."
quiz:
  - kind: mcq
    prompt: "The context window includes:"
    options: ["Only the user message", "All input tokens (system, history, documents, tools) plus generated output", "Only the output", "The training data"]
    answer: 1
    explanation: "Everything the model attends to."
  - kind: mcq
    prompt: "'Lost in the middle' refers to:"
    options: ["Tokenizer errors", "Models using information in the middle of long contexts less reliably than at the start or end", "Missing layers", "Network latency"]
    answer: 1
    explanation: "Position effects in long context."
  - kind: numeric
    prompt: "KV cache (GB, bf16) for 128k tokens with 32 layers, 8 KV heads, head dim 128? (1 decimal)"
    answer: 17.2
    tolerance: 0.1
    explanation: "2×32×8×128×2 bytes × 131072 ≈ 17.2 GB."
---

## [overview] What is a context window?

The **context window** is the maximum number of tokens the model processes in one request — **input + output**. Typical sizes in 2025–26 range from 32k to 1M+ tokens.

| Consumes context | Typical size |
|---|---|
| system prompt + instructions | 200–5,000 tokens |
| tool definitions | 100–500 per tool |
| retrieved documents | 1k–50k |
| conversation history | grows every turn |
| tool results (search, file reads) | can be huge |
| output (and thinking) | reserved `max_tokens` |

Rules of thumb: English ≈ 4 characters or 0.75 words per token; code and non-English text use more tokens per word.

## [why] Why this matters for AI engineers

- Context limits cause **hard failures** (errors) and **soft failures** (forgotten instructions, ignored documents).
- Tokens are the **unit of cost and latency** — input-heavy apps pay for every token on every call.
- Long-running chats and agents need deliberate **context management** to stay accurate and affordable.

## [intuition] The intuition

The context window is the model's desk. Everything it needs to work on must be on the desk at once; the bigger the desk, the more it costs to use, and when it's cluttered the model may overlook the important page in the middle of the pile. Good engineering keeps the desk tidy: the instructions on top, only the relevant files, and old notes summarised.

## [technical] How it works

### Costs of long context

- **Attention compute** grows ~quadratically with sequence length (prefill), linearly per generated token (decode).
- **KV cache** memory = 2 × layers × KV heads × head dim × bytes × tokens — linear in context, per concurrent request.
- **Latency**: time-to-first-token grows with input length.
- **Price**: per input token; **prompt caching** discounts reused prefixes heavily.

### Effective context

Advertised ≠ effective: needle-in-a-haystack tests are easy; multi-hop reasoning over long contexts (RULER, LongBench) degrades earlier. Position matters — put key instructions at the start and/or end, and documents before the question.

### Strategies

| Strategy | When |
|---|---|
| Token budgeting with priorities | always |
| Truncation / sliding window | chat history |
| Rolling summaries / compaction | long sessions |
| Retrieval (RAG, memory stores) | large knowledge or long histories |
| Map-reduce / refine summarisation | documents larger than the window |
| Sub-agents with fresh contexts | complex agent tasks |
| Prompt caching | stable prefixes reused across calls |

```pysnippet
import anthropic
client = anthropic.Anthropic()
count = client.messages.count_tokens(model="claude-sonnet-5-5", system=SYSTEM, messages=messages)
print(count.input_tokens)
# Prompt caching: mark the stable prefix so repeated calls reuse it
system = [{"type": "text", "text": LONG_POLICY_DOC, "cache_control": {"type": "ephemeral"}}]
```

## [simple] A simple program to start with

A model can read only a limited amount of text at once. Old messages must go.

```python
limit = 10          # words
messages = ["hello I am Asha", "I live in Chennai", "I like tea", "what do you suggest"]

kept = []
used = 0
for message in reversed(messages):          # start with the newest
    size = len(message.split())
    if used + size > limit:
        break
    kept.insert(0, message)
    used = used + size

print("Kept:", kept)
```

```output
Kept: ['I like tea', 'what do you suggest']
```

**What it does:** We start with the newest message and go back until there is no space. The first two messages do not fit, so the model has "forgotten" the name Asha.

## [example] Worked example: budgeting a request

Window 32,000 tokens; reserve 2,000 for output → 30,000 for input. System prompt 1,200, tool definitions 1,800, user question 300 → 26,700 left. Allocate retrieved documents up to 12,000 (top chunks by relevance) → 14,700 for history: keep the newest turns that fit, and summarise the rest into ≤ 800 tokens.

## [python_full] Full program (longer)

```python
import numpy as np

def est_tokens(text):
    return max(1, round(len(text) / 4))          # rough rule; use the real tokenizer/API in production

# 1) Costs grow with context length
layers, kv_heads, head_dim, d_model = 32, 8, 128, 4096
print(f"{'context':>8s} {'KV cache (GB)':>14s} {'attention FLOPs (prefill)':>27s}")
for T in [4_000, 32_000, 128_000, 1_000_000]:
    kv = 2 * layers * kv_heads * head_dim * 2 * T / 1e9
    attn = 4 * layers * T * T * d_model                              # QK^T and AV matmuls, ~quadratic
    print(f"{T:8,d} {kv:14.1f} {attn:27.2e}")
print(f"128k tokens = 131,072: KV {2 * layers * kv_heads * head_dim * 2 * 131072 / 1e9:.1f} GB per sequence")

# 2) A context budget manager: fixed parts, ranked documents, newest-first history, summary of the rest
def summarise(turns):                      # placeholder for an LLM summary call: keeps the first clause of each turn (illustration only)
    return "Earlier conversation: " + " | ".join(t.split(";")[0][:60] for t in turns)

def build_context(system, tools, question, docs, history, window=3000, reserve_output=500, doc_share=0.4):
    budget = window - reserve_output
    used = est_tokens(system) + est_tokens(tools) + est_tokens(question)
    available = budget - used
    doc_budget, chosen_docs = int(available * doc_share), []
    for score, doc in sorted(docs, reverse=True):                    # most relevant first
        if est_tokens(doc) <= doc_budget:
            chosen_docs.append(doc)
            doc_budget -= est_tokens(doc)
    summary_budget = 150                                               # tokens set aside for the summary block
    hist_budget = available - sum(est_tokens(d) for d in chosen_docs) - summary_budget
    kept = []
    for turn in reversed(history):                                     # newest turns first
        if est_tokens(turn) <= hist_budget:
            kept.insert(0, turn)
            hist_budget -= est_tokens(turn)
        else:
            break
    dropped = history[:len(history) - len(kept)]
    summary = summarise(dropped)[:summary_budget * 4] if dropped else ""
    parts = [system, tools] + chosen_docs + ([summary] if summary else []) + kept + [question]
    return parts, {"docs kept": f"{len(chosen_docs)}/{len(docs)}", "turns kept": f"{len(kept)}/{len(history)}",
                   "summarised turns": len(dropped), "input tokens": sum(est_tokens(p) for p in parts), "limit": budget}

rng = np.random.default_rng(0)
history = [f"User asked about invoice {100 + i}; the assistant explained the payment status in detail. " * 3 for i in range(40)]
docs = [(float(rng.random()), f"Policy section {j}: " + "refund rules and conditions apply to all orders. " * 12) for j in range(10)]
parts, stats = build_context("You are a billing assistant. " * 10, "tool: get_invoice(id) " * 20, "Can I get a refund on invoice 139?", docs, history)
print("\n", stats)
print("summary block:", [p for p in parts if p.startswith("Earlier")][0][:120], "...")
```

## [mistakes] Common mistakes

- **Not counting tokens** until the API errors.
- **Stuffing everything** "because the window is big" — higher cost, latency and distraction.
- **Dropping the system prompt or key instructions** when truncating.
- **Huge raw tool outputs** (full web pages, logs) left in history.
- **Ignoring output tokens** in the budget (including reasoning/thinking tokens).
- **Breaking prompt caching** by putting dynamic content (timestamps, user IDs) at the start of the prompt.

## [summary] Key takeaways

- The context window bounds all input + output tokens; tokens drive cost and latency.
- Long context costs quadratic attention compute and linear KV-cache memory; effective context is shorter than advertised.
- Engineer context: budget, prioritise, summarise/compact, retrieve just-in-time, use sub-agents.
- Keep stable prefixes for prompt caching and put key instructions where the model attends best.

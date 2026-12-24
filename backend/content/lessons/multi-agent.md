---
slug: multi-agent
summary: Multi-agent systems split work across several LLM agents, such as an orchestrator with specialised workers, parallel researchers, critics and verifiers, or debating peers. Learn when multiple agents beat one (parallel breadth, context isolation, specialisation) and when they don't (tightly coupled tasks, cost, coordination overhead), the communication patterns (orchestrator–worker, pipeline, blackboard, handoffs, debate), aggregation and voting, failure modes and evaluation. An orchestrator–worker system and the statistics of voting with correlated errors are simulated in code.
difficulty: advanced
minutes: 45
prerequisites: [ai-agents]
visualizations: [agent-workflow]
next: agent-orchestration
tags: [multi-agent systems, orchestrator worker, subagents, debate, voting, handoffs, blackboard, crewai, autogen, context isolation, parallel agents]
practice:
  - q: "Give two situations where a multi-agent design helps and one where it hurts."
    solution: "Helps: (1) broad research that splits into independent subtopics, where parallel subagents explore at the same time, each with a clean context, and return condensed findings. (2) Tasks needing distinct expertise or tool sets, e.g. a SQL agent and a charting agent, or a writer and a critic that verifies. Hurts: tightly coupled tasks such as editing one codebase where every change depends on the others. Agents duplicate work, conflict and lose shared context, and the coordination overhead and token cost (often several times a single agent) exceed the benefit."
  - q: "Five independent agents each answer correctly with probability 0.7, and you take a majority vote. Why might the real accuracy be much lower than the binomial estimate of 0.837?"
    solution: "The binomial calculation assumes independent errors. Agents built on the same model, prompt and context make correlated mistakes — they share blind spots and misread the same ambiguous input. Correlated errors don't cancel, so voting gains shrink, sometimes to almost nothing. Diversity of models, prompts, tools or evidence is needed for ensembles to help."
interview:
  - q: "Design a multi-agent research assistant that writes a report from web sources. How do you keep it reliable and affordable?"
    a: "A lead (orchestrator) agent plans the research: it decomposes the question into independent subquestions and sets the scope and output format for each. It spawns parallel worker agents, each with its own context, search and fetch tools, a step and token budget, and an instruction to return concise findings with citations. The lead aggregates, identifies gaps, optionally runs a second round, then a writer drafts the report and a verifier checks each claim against the cited sources. Reliability: clear task boundaries to avoid duplicated work, structured outputs from workers, citation verification, deduplication, and a final human review option. Cost control: limit worker count and depth, use smaller models for workers and the strongest for planning and synthesis, cache fetched pages, and cap total tokens. Observability: trace the tree of agent calls. Evaluate on a benchmark of research questions for factual accuracy, citation precision, coverage, cost and time compared with a single-agent baseline."
quiz:
  - kind: mcq
    prompt: "A main benefit of subagents is:"
    options: ["Lower cost always", "Context isolation and parallel exploration", "Deterministic outputs", "No need for tools"]
    answer: 1
    explanation: "Each works with a clean, focused context."
  - kind: mcq
    prompt: "Majority voting among agents helps most when their errors are:"
    options: ["Highly correlated", "Independent / diverse", "Identical", "Random but always wrong"]
    answer: 1
    explanation: "Correlation kills ensemble gains."
  - kind: mcq
    prompt: "A 'handoff' pattern means:"
    options: ["Agents vote", "One agent transfers the conversation/control to a more suitable specialist agent", "Agents share GPUs", "Agents train each other"]
    answer: 1
    explanation: "e.g. triage → billing agent."
---

## [overview] What are multi-agent systems?

Systems where **several LLM-driven agents** (often the same model with different prompts, tools and contexts) cooperate.

| Pattern | Description | Example |
|---|---|---|
| **Orchestrator–workers** | lead plans, spawns workers, aggregates | research, codebase analysis |
| Pipeline | fixed sequence of specialists | draft → edit → fact-check |
| **Handoffs / routing** | triage agent transfers to specialists | customer support |
| Blackboard | agents read/write shared state | complex planning |
| Debate / critique | agents argue or review each other | reasoning, verification |
| Voting / ensembles | independent answers aggregated | classification, QA |

Frameworks: LangGraph, OpenAI Agents SDK, CrewAI, AutoGen/AG2, Claude Agent SDK subagents, Google ADK.

## [why] Why this matters for AI engineers

- Some tasks exceed one context window or benefit from **parallel exploration** — multi-agent designs handle breadth.
- They're also **over-hyped**: many "multi-agent" systems would be cheaper and more reliable as one agent or a workflow.
- Engineers must judge the trade-off and manage **cost, coordination and failure propagation**.

## [intuition] The intuition

One person researching ten topics reads everything sequentially and their notes become cluttered. A team lead who gives each topic to a different researcher gets answers faster, and each researcher stays focused. But if the job is writing one tightly-woven essay, ten writers editing the same page at once create chaos. Teams help with *breadth*, not with *tightly coupled depth*.

## [technical] How it works

### Design principles

- Give each agent a **clear objective, output format, tools and boundaries** (what not to do).
- **Condense** worker outputs before returning (summaries, structured findings) — the lead's context is precious.
- Make communication **structured** (JSON messages, task IDs) and **traceable**.
- Budget at every level (number of agents, steps, tokens).
- Add **verification** agents or deterministic checks at merge points.

### Failure modes

Duplicate work, conflicting edits, lost context between agents, error propagation (one bad finding contaminates the synthesis), runaway spawning, cost explosion (multi-agent runs often use several times the tokens of single-agent runs), and harder debugging.

### When multi-agent wins

Tasks that are **parallelisable**, **breadth-heavy**, high-value enough to justify cost, or that benefit from **separation of concerns** (e.g. untrusted-input reader vs privileged actor for security).

```pysnippet
# Orchestrator-workers with any LLM SDK (sketch)
plan = llm(f"Split this question into 3-5 independent sub-questions as JSON: {question}")
findings = await asyncio.gather(*[run_worker_agent(sq, tools=[web_search, fetch], max_steps=8) for sq in plan["subquestions"]])
report = llm(f"Synthesise a cited report from these findings:\n{json.dumps(findings)}")
checked = verifier_agent(report, sources=[f["sources"] for f in findings])
```

## [simple] A simple program to start with

Several agents share a job, and each one is good at one thing.

```python
def researcher(topic):
    return [topic + " is healthy", topic + " is cheap"]

def writer(facts):
    return " and ".join(facts) + "."

def checker(text):
    return "ok" if text.endswith(".") else "fix it"

facts = researcher("Rice")
text = writer(facts)
print("Text:", text)
print("Check:", checker(text))
```

```output
Text: Rice is healthy and Rice is cheap.
Check: ok
```

**What it does:** The researcher finds facts, the writer makes a sentence and the checker looks at it. Here they are simple functions; in a real system, each one is a language model with its own instructions.

## [example] Worked example: is parallelism worth it?

Single agent: 5 sub-topics × 6 steps × 20 s = 600 s, ~300k tokens (context grows). Orchestrator + 5 parallel workers: planning 30 s + max worker 120 s + synthesis 40 s = 190 s wall-clock, but ~450k tokens (each worker re-reads instructions, lead reads all findings). 3× faster, 1.5× costlier — worth it for interactive research, not for overnight batch jobs.

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

rng = np.random.default_rng(0)

# 1) Orchestrator-workers on a real (non-LLM) task: each worker reads only its own documents
#    and returns a condensed finding; the orchestrator merges. Extractive summarising stands in for an LLM worker.
corpus = {
    "batteries": ["Solid-state batteries promise higher energy density.", "Lithium iron phosphate cells are cheaper and safer.",
                  "Battery recycling recovers lithium, nickel and cobalt.", "Fast charging increases cell degradation."],
    "solar": ["Perovskite cells reached record efficiencies in labs.", "Solar module prices fell sharply over the decade.",
              "Bifacial panels capture reflected light from the ground.", "Grid storage smooths solar output."],
    "wind": ["Offshore wind farms use larger turbines.", "Floating platforms allow wind farms in deep water.",
             "Wind output is variable and needs balancing.", "Turbine blades are hard to recycle."],
}
question_terms = "cost cheaper recycling recycle efficiency storage variable"
def worker(topic, docs, budget_sentences=2):
    vec = TfidfVectorizer().fit(docs + [question_terms])
    scores = (vec.transform(docs) @ vec.transform([question_terms]).T).toarray().ravel()
    keep = [docs[i] for i in np.argsort(-scores)[:budget_sentences]]
    latency = float(rng.uniform(20, 60))                                  # simulated seconds of tool calls + model time
    return {"topic": topic, "findings": keep, "tokens_read": sum(len(d.split()) for d in docs), "latency": latency}
def orchestrator(corpus):
    results = [worker(topic, docs) for topic, docs in corpus.items()]       # in production these run concurrently
    lead_context = sum(len(" ".join(r["findings"]).split()) for r in results)
    return results, lead_context
results, lead_tokens = orchestrator(corpus)
for r in results:
    print(f"[{r['topic']}] " + " | ".join(r["findings"]))
total_read = sum(r["tokens_read"] for r in results)
lat = [r["latency"] for r in results]
print(f"wall time: parallel {max(lat):.0f}s vs sequential {sum(lat):.0f}s; the lead reads {lead_tokens} words of findings instead of {total_read}")

# 2) Voting among agents: independent vs correlated errors (simulation)
def vote_accuracy(p=0.7, n_agents=5, rho=0.0, trials=20000):
    shared = rng.random(trials) < p                                        # the 'common-mode' outcome
    own = rng.random((trials, n_agents)) < p
    use_shared = rng.random((trials, n_agents)) < rho                      # with prob rho an agent copies the shared outcome
    correct = np.where(use_shared, shared[:, None], own)
    return np.mean(correct.sum(1) > n_agents / 2)
print(f"\n{'error correlation':>18s} {'1 agent':>8s} {'5-agent vote':>13s} {'9-agent vote':>13s}")
for rho in [0.0, 0.3, 0.6, 0.9]:
    print(f"{rho:18.1f} {0.7:8.3f} {vote_accuracy(rho=rho):13.3f} {vote_accuracy(n_agents=9, rho=rho):13.3f}")
print("correlated agents (same model, prompt and context) gain little from voting - diversity matters")

# 3) Time vs tokens trade-off from the worked example
single_t, single_tok = 5 * 6 * 20, 300_000
multi_t, multi_tok = 30 + 120 + 40, 450_000
print(f"\nsingle agent {single_t}s / {single_tok:,} tokens vs multi-agent {multi_t}s / {multi_tok:,} tokens "
      f"-> {single_t / multi_t:.1f}x faster, {multi_tok / single_tok:.1f}x the tokens")
```

## [mistakes] Common mistakes

- **Multi-agent by default** for tasks a single agent or workflow handles.
- **Vague delegation** — workers duplicate effort or wander off-scope.
- **Returning raw, long worker outputs** that flood the orchestrator's context.
- **Assuming ensembles of the same model are independent.**
- **No global budget** → agent count and token use explode.
- **No tracing** across agents, making failures impossible to debug.

## [summary] Key takeaways

- Multi-agent systems (orchestrator–workers, pipelines, handoffs, debate, voting) help with breadth, parallelism and separation of concerns.
- They cost more tokens and add coordination failure modes — use them when the speed or quality gain justifies it.
- Give agents clear scopes, structured condensed outputs, budgets and verification at merge points.
- Voting helps only with diverse, weakly correlated agents; evaluate against a single-agent baseline.

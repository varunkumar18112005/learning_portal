---
slug: rag-evaluation
summary: RAG evaluation measures the retriever and the generator separately and together, so you know what to fix. Learn retrieval metrics (context recall and precision, recall@k, MRR, nDCG), generation metrics (faithfulness or groundedness, answer relevance, correctness, citation accuracy), building a RAG test set (including synthetic question generation and unanswerable questions), LLM-as-judge with RAGAS-style metrics, failure diagnosis, and regression testing in CI. A complete evaluation harness and failure classifier are built in code.
difficulty: intermediate
minutes: 45
prerequisites: [rag, llm-evaluation, reranking]
visualizations: [rag-pipeline]
next: ai-agents
tags: [rag evaluation, faithfulness, groundedness, context recall, context precision, answer relevance, ragas, citation accuracy, synthetic test sets, failure analysis]
practice:
  - q: "A RAG answer is correct but its retrieved chunks don't contain the answer. What's going on, and is it a problem?"
    solution: "The model answered from its parametric (training) knowledge, not the retrieved context, so faithfulness to context is low even though correctness is high. It is a problem for trust and maintainability: the answer can't be cited or verified, may be stale or wrong for your private data, and shows retrieval failed. Fix retrieval (context recall), and decide by policy whether the model may answer beyond the context."
  - q: "Your eval shows context recall 0.95 but faithfulness 0.70. Where do you focus?"
    solution: "Retrieval is finding the evidence, so focus on generation. Tighten instructions (answer only from the context, cite sources, say when the information is missing), reduce distracting context (rerank, fewer chunks, MMR), try a stronger model or lower temperature, use structured citation formats, and add post-hoc claim verification. Re-evaluate on the failures."
interview:
  - q: "How would you build an evaluation pipeline for a RAG system before launch?"
    a: "Create a test set of 200+ questions: real user queries where possible, plus LLM-generated questions per document (filtered by humans), covering single-hop, multi-hop, comparisons, numeric answers, time-sensitive and unanswerable questions, with reference answers and labelled relevant chunks. Evaluate retrieval (context recall@k, precision, MRR or nDCG on labelled chunks) and generation (faithfulness via claim-level checks against retrieved context, answer correctness against references, answer relevance, citation precision and recall, correct abstention on unanswerables) with calibrated LLM judges plus a human-reviewed subset. Classify each failure as retrieval miss, ranking issue, generation error or knowledge-base gap to direct fixes. Track latency and cost per query. Run the suite in CI on every change to prompts, chunking, models or index parameters with thresholds and confidence intervals, and sample production traffic for ongoing evaluation."
quiz:
  - kind: mcq
    prompt: "Faithfulness (groundedness) measures whether:"
    options: ["The answer is long", "Claims in the answer are supported by the retrieved context", "Retrieval was fast", "The question is clear"]
    answer: 1
    explanation: "Supported claims / total claims."
  - kind: mcq
    prompt: "Context recall measures whether:"
    options: ["The answer cites sources", "The retrieved context contains the information needed for the reference answer", "The answer is relevant", "Chunks are short"]
    answer: 1
    explanation: "Retriever coverage."
  - kind: mcq
    prompt: "Including unanswerable questions in the eval set tests:"
    options: ["Latency", "Whether the system correctly abstains instead of hallucinating", "Chunk size", "Embedding dimension"]
    answer: 1
    explanation: "Abstention behaviour."
---

## [overview] What is RAG evaluation?

RAG has two failure points — **retrieval** and **generation** — so measure both:

| Component | Metric | Question it answers |
|---|---|---|
| Retrieval | **context recall** / recall@k | did we fetch the needed evidence? |
| | **context precision** / MRR / nDCG | is the evidence ranked high, with little noise? |
| Generation | **faithfulness / groundedness** | is every claim supported by the context? |
| | **answer relevance** | does it address the question? |
| | **answer correctness** | does it match the reference? |
| | **citation accuracy** | do citations point to supporting chunks? |
| | **abstention** | does it say "not found" for unanswerables? |
| System | latency, cost, tokens | is it viable? |

Tools: RAGAS, TruLens, DeepEval, Phoenix, LangSmith, promptfoo — mostly LLM-as-judge implementations of these metrics.

## [why] Why this matters for AI engineers

- A single "answer quality" score can't tell you **what to fix** — the retriever, the reranker, the prompt, the model or the knowledge base.
- RAG systems have many knobs (chunking, embeddings, k, fusion, reranking, prompts); only evals make tuning systematic.
- Enterprises need evidence of **groundedness** before deploying assistants on internal data.

## [intuition] The intuition

Evaluating RAG is like grading a student's open-book exam answer in two steps: did they open the book to the right pages (retrieval), and did they write an answer that faithfully uses those pages (generation)? A wrong answer from the right pages is a writing problem; a wrong answer from the wrong pages is a research problem.

## [technical] How it works

### Test set construction

- Real queries (logs, support tickets) + reference answers + relevant chunk IDs.
- Synthetic: LLM generates questions from chunks (vary difficulty: single-hop, multi-hop, reasoning), then human filtering.
- Unanswerable and adversarial questions; time-sensitive questions with dates.

### Metric computation (typical LLM-judge approach)

- Faithfulness: extract atomic claims from the answer → judge each as supported by context → supported/total.
- Context recall: split the reference answer into statements → judge if each is attributable to the retrieved context.
- Context precision: are relevant chunks ranked above irrelevant ones (precision@k averaged over relevant positions).
- Answer relevance: generate questions from the answer, compare to the original question (or judge directly).

### Failure taxonomy

1. Knowledge gap (not in corpus) → add content.
2. Retrieval miss (in corpus, not retrieved) → chunking, embeddings, hybrid, query rewriting.
3. Ranking issue (retrieved, but too low to be used) → reranking, k.
4. Generation error (evidence in context, answer wrong/unfaithful) → prompt, model, verification.

```pysnippet
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from datasets import Dataset
ds = Dataset.from_dict({"question": qs, "answer": answers, "contexts": contexts, "ground_truth": refs})
print(evaluate(ds, metrics=[faithfulness, answer_relevancy, context_precision, context_recall]))
```

## [simple] A simple program to start with

Check the two parts of RAG separately: did it find the right text, and is the answer correct?

```python
tests = [
    {"needed": "doc1", "found": ["doc1", "doc3"], "answer_ok": True},
    {"needed": "doc2", "found": ["doc2", "doc5"], "answer_ok": False},
    {"needed": "doc4", "found": ["doc6", "doc7"], "answer_ok": False},
]

found_ok = sum(t["needed"] in t["found"] for t in tests)
answers_ok = sum(t["answer_ok"] for t in tests)

print("Right text found:", found_ok, "of", len(tests))
print("Right answer:", answers_ok, "of", len(tests))
```

```output
Right text found: 2 of 3
Right answer: 1 of 3
```

**What it does:** In test 2, the text was found but the answer was wrong, so the model is the problem. In test 3, the text was not found, so the search is the problem.

## [example] Worked example: context precision

Retrieved top-4 relevance [1, 0, 1, 0]. Precision@1 = 1, precision@3 = 2/3 at the relevant positions → context precision = (1 + 0.667)/2 = 0.833. Ranking [0, 0, 1, 1] gives (1/3 + 2/4)/2 = 0.417 — same chunks, worse order.

## [python_full] Full program (longer)

```python
import numpy as np, re

# A tiny knowledge base and logged RAG outputs (answers written by hand to show typical behaviours)
kb = {"c1": "Annual leave is 25 days per year for full-time employees.",
      "c2": "Up to 5 unused leave days can be carried over to the next year.",
      "c3": "Parental leave is 16 weeks at full pay.",
      "c4": "Remote work is allowed up to 3 days per week with manager approval.",
      "c5": "The office is closed on public holidays."}
cases = [
    {"q": "How many days of annual leave do I get?", "ref": "25 days per year.", "relevant": ["c1"],
     "retrieved": ["c1", "c5", "c2"], "answer": "You get 25 days of annual leave per year [c1]."},
    {"q": "Can I carry over unused leave?", "ref": "Yes, up to 5 days.", "relevant": ["c2"],
     "retrieved": ["c1", "c5", "c4"], "answer": "Yes, you can carry over up to 10 days [c1]."},
    {"q": "How long is parental leave?", "ref": "16 weeks at full pay.", "relevant": ["c3"],
     "retrieved": ["c5", "c4", "c3"], "answer": "I can't find that in the provided documents."},
    {"q": "How many remote days are allowed?", "ref": "Up to 3 days per week with approval.", "relevant": ["c4"],
     "retrieved": ["c4", "c1", "c5"], "answer": "Up to 3 days per week with manager approval [c4]. Fridays are mandatory office days [c4]."},
    {"q": "What is the gym reimbursement?", "ref": None, "relevant": [],
     "retrieved": ["c1", "c4", "c5"], "answer": "I can't find that in the provided documents."},
]
words = lambda s: set(re.findall(r"[a-z0-9]+", s.lower())) - {"the", "a", "is", "to", "of", "for", "per", "you", "can", "up", "with", "i", "in", "that"}
def supported(claim, chunk_ids, thr=0.6):                    # lexical proxy for an NLI / LLM-judge support check
    cw = words(claim)
    return any(len(cw & words(kb[c])) / max(len(cw), 1) >= thr and set(re.findall(r"\d+", claim)) <= set(re.findall(r"\d+", kb[c])) for c in chunk_ids)
def context_precision(retrieved, relevant):
    hits = [r in relevant for r in retrieved]
    precs = [sum(hits[:i + 1]) / (i + 1) for i, h in enumerate(hits) if h]
    return np.mean(precs) if precs else 0.0
ABSTAIN = "can't find"

rows = []
for c in cases:
    claims = [s for s in re.split(r"(?<=\.)\s+", c["answer"]) if s.strip() and ABSTAIN not in s]
    faith = np.mean([supported(re.sub(r"\[c\d\]", "", s), c["retrieved"]) for s in claims]) if claims else np.nan
    recall = np.mean([r in c["retrieved"] for r in c["relevant"]]) if c["relevant"] else np.nan
    abstained = ABSTAIN in c["answer"]
    if c["ref"] is None:
        diagnosis = "correct abstention" if abstained else "hallucinated on unanswerable"
    elif recall < 1:
        diagnosis = "retrieval miss"
    elif abstained:
        diagnosis = "generation error: evidence retrieved but ignored (ranked low?)"
    elif faith < 1:
        diagnosis = "generation error: unfaithful claim"
    else:
        diagnosis = "ok"
    rows.append((c["q"][:34], recall, context_precision(c["retrieved"], c["relevant"]) if c["relevant"] else np.nan, faith, diagnosis))
print(f"{'question':36s} {'ctx recall':>10s} {'ctx prec':>9s} {'faithful':>9s}  diagnosis")
for q, r, p, f, d in rows:
    fmt = lambda v: "   -" if np.isnan(v) else f"{v:.2f}"
    print(f"{q:36s} {fmt(r):>10s} {fmt(p):>9s} {fmt(f):>9s}  {d}")
print(f"\nmean context recall {np.nanmean([r[1] for r in rows]):.2f}, mean faithfulness {np.nanmean([r[3] for r in rows]):.2f}")

# Worked example: context precision depends on order
print(f"context precision [1,0,1,0] = {context_precision(['a', 'x', 'b', 'y'], ['a', 'b']):.3f}; [0,0,1,1] = {context_precision(['x', 'y', 'a', 'b'], ['a', 'b']):.3f}")
```

## [mistakes] Common mistakes

- **Only scoring final answers** — no way to tell retrieval from generation failures.
- **No unanswerable questions** → abstention is never tested.
- **Synthetic questions that copy chunk wording** — unrealistically easy retrieval.
- **Unvalidated LLM judges** for faithfulness; no human-reviewed subset.
- **Tiny eval sets and no confidence intervals**.
- **Not re-running evals** after re-indexing, re-chunking or model upgrades.

## [summary] Key takeaways

- Evaluate retrieval (context recall/precision, recall@k, nDCG) and generation (faithfulness, relevance, correctness, citations) separately.
- Build test sets from real and filtered synthetic questions, including multi-hop and unanswerable ones.
- Diagnose each failure as knowledge gap, retrieval miss, ranking issue or generation error to target fixes.
- Automate evals in CI with calibrated judges and track latency and cost alongside quality.

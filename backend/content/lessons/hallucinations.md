---
slug: hallucinations
summary: Hallucinations are fluent but false or unsupported LLM outputs. Learn why they happen (next-token training rewards plausible guesses, knowledge gaps, long-tail facts, decoding randomness, misleading context), the types (factual versus faithfulness errors, fabricated citations), detection methods (grounding checks, claim verification, self-consistency, uncertainty), and mitigations (RAG with citations, abstention, constrained tasks, tools and verification, evaluation). Claim-level grounding and selective answering are implemented in code.
difficulty: intermediate
minutes: 40
prerequisites: [prompt-engineering, llm-evaluation]
visualizations: []
next: context-windows
tags: [hallucinations, faithfulness, grounding, factuality, citations, abstention, self-consistency, uncertainty, verification, rag]
practice:
  - q: "Distinguish factuality hallucinations from faithfulness hallucinations, with an example of each."
    solution: "Factuality: the output contradicts world knowledge, e.g. 'The Eiffel Tower is in Rome.' Faithfulness: the output isn't supported by the provided source or context, even if it might be true. For example, a summary of a meeting transcript that adds a decision nobody made, or a RAG answer citing a policy clause the retrieved documents don't contain. In RAG apps, faithfulness to retrieved context is the main thing to measure."
  - q: "Why does next-token pretraining encourage guessing rather than saying 'I don't know'?"
    solution: "The training objective rewards assigning probability to whatever text actually came next. Confident, specific continuations are common in training text, and abstentions are rare. Evaluation benchmarks scored on accuracy also reward guessing over abstaining (a guess sometimes scores, and 'I don't know' never does). So models learn to produce plausible specifics even when uncertain. Post-training can teach abstention, but only if it is rewarded."
interview:
  - q: "How would you reduce hallucinations in an enterprise Q&A assistant?"
    a: "Ground answers with RAG over authoritative sources and require citations to retrieved passages. Instruct the model to answer only from the context and to say when the answer isn't there. Improve retrieval (hybrid search, reranking) so the right evidence is present. Use structured outputs for factual fields. Add verification: claim-level grounding checks (NLI or an LLM judge comparing each claim to the cited passage), citation validation (quoted spans must exist), and consistency checks across samples for high-stakes answers. Use tools for exact data (SQL, APIs, calculators). Set temperature low for factual tasks. Measure faithfulness and correctness on an eval set with unanswerable questions, monitor production with sampled reviews and user flags, and design the UX so users can verify (show sources) and escalate. Accept that the rate can be reduced but not eliminated, and gate high-risk actions with humans."
quiz:
  - kind: mcq
    prompt: "A RAG answer includes a claim not found in the retrieved documents. This is a:"
    options: ["Retrieval success", "Faithfulness (grounding) hallucination", "Tokenization error", "Formatting error"]
    answer: 1
    explanation: "Unsupported by context."
  - kind: mcq
    prompt: "Which most directly reduces factual hallucinations about private company policies?"
    options: ["Higher temperature", "Retrieval of the actual policy documents with citations", "Longer answers", "Removing the system prompt"]
    answer: 1
    explanation: "Ground in sources."
  - kind: mcq
    prompt: "Disagreement among multiple sampled answers to the same question often signals:"
    options: ["High confidence", "Uncertainty and possible hallucination", "A tokenizer bug", "Good diversity"]
    answer: 1
    explanation: "SelfCheckGPT idea."
---

## [overview] What are hallucinations?

A **hallucination** is model output that is **fluent and confident but false, fabricated, or unsupported** by the given sources.

| Type | Example |
|---|---|
| Factual error | wrong date, wrong person, invented statistic |
| Faithfulness / grounding error | summary adds a detail not in the document |
| Fabricated references | non-existent papers, URLs, legal cases, API functions |
| Instruction inconsistency | claims to have done something it didn't (e.g. "I ran the tests") |
| Reasoning errors | wrong intermediate steps presented confidently |

Causes: next-token objective rewards plausible guesses; **long-tail facts** seen rarely in training; knowledge cutoff; ambiguous prompts; noisy or misleading retrieved context; decoding randomness; pressure to answer (benchmarks reward guessing); exposure bias in long generations.

## [why] Why this matters for AI engineers

- Hallucinations are the **#1 trust risk** for LLM products — legal briefs with fake cases, wrong medical or financial info, invented API calls.
- They can't be eliminated, so systems must be **designed to detect, reduce and contain** them.
- Measuring faithfulness is a core part of **RAG and LLM evaluation**.

## [intuition] The intuition

An LLM is like a very well-read person answering from memory at speed, who has been rewarded all their life for always having an answer. For common facts they're right. For obscure ones, they fill gaps with something that *sounds* right. Giving them the reference book (RAG), asking them to quote page numbers (citations), and making "I don't know" an acceptable answer changes the behaviour.

## [technical] How it works

### Detection

- **Grounding/NLI checks**: split the answer into atomic claims; test each against sources with an entailment model or LLM judge (supported / contradicted / not found).
- **Citation verification**: cited passages exist and contain quoted spans.
- **Self-consistency (SelfCheckGPT)**: sample several answers; claims not reproduced across samples are suspect.
- **Uncertainty**: token log-probabilities, semantic entropy over sampled answers, verbalised confidence (needs calibration).
- **Tool verification**: recompute numbers, run code, query databases.

### Mitigation

| Layer | Technique |
|---|---|
| Data/knowledge | RAG over trusted sources, fresh indexes, tools/APIs |
| Prompt | "answer only from context", allow "not found", require citations, low temperature |
| Output | structured fields, claim verification, post-hoc correction |
| Model | fine-tuning/RL that rewards abstention and calibration |
| Product | show sources, confidence indicators, human review for high stakes |

```pysnippet
GROUNDED_PROMPT = """Answer the question using ONLY the documents below.
Cite the supporting document ID after each sentence, like [doc2].
If the documents do not contain the answer, reply exactly: "I can't find that in the provided documents."
<documents>{docs}</documents>
<question>{question}</question>"""
```

## [simple] A simple program to start with

A hallucination is an answer that sounds right but is made up. Check it against the source.

```python
source = "The shop opens at 9 and closes at 18."
answers = ["The shop opens at 9", "The shop opens at 7"]

for answer in answers:
    numbers = [word for word in answer.split() if word.isdigit()]
    ok = all(number in source for number in numbers)
    print(answer, "->", "found in the source" if ok else "NOT in the source!")
```

```output
The shop opens at 9 -> found in the source
The shop opens at 7 -> NOT in the source!
```

**What it does:** The number 7 is not in the source, so the second answer was made up. Real systems check more than numbers, but the idea is the same: compare with the source.

## [example] Worked example: selective answering

A system answers 1,000 questions with 85% accuracy. If you abstain on the 20% with lowest confidence and those contain 60% of the errors, then you answer 800 questions with 150 × 0.4 = 60 errors → 92.5% accuracy on answered questions, at 80% coverage. The right threshold depends on the cost of a wrong answer vs an abstention.

## [python_full] Full program (longer)

```python
import numpy as np, re
from sklearn.feature_extraction.text import TfidfVectorizer

rng = np.random.default_rng(0)

# 1) Claim-level grounding check against source documents (a lexical proxy for an NLI/LLM verifier)
sources = {
    "doc1": "Employees receive 25 days of paid annual leave per year. Unused leave of up to 5 days can be carried over.",
    "doc2": "Remote work is allowed up to 3 days per week with manager approval. Equipment is provided by IT.",
}
answer = ("Employees get 25 days of paid annual leave each year [doc1]. Up to 10 unused days can be carried over [doc1]. "
          "Remote work is allowed 3 days per week with manager approval [doc2]. Employees also receive a yearly wellness bonus [doc2].")
def numbers(s):
    return set(re.findall(r"\d+", s))
src_sentences = [(d, s.strip()) for d, text in sources.items() for s in re.split(r"(?<=\.)\s", text) if s.strip()]
vec = TfidfVectorizer(stop_words="english").fit([s for _, s in src_sentences] + [answer])
for claim in re.split(r"(?<=\]\.)\s", answer):
    cited = re.findall(r"\[(doc\d)\]", claim)
    text = re.sub(r"\s*\[doc\d\]", "", claim).strip()
    cands = [s for d, s in src_sentences if d in cited]
    sims = (vec.transform([text]) @ vec.transform(cands).T).toarray()[0] if cands else np.array([0.0])
    best = cands[int(np.argmax(sims))] if cands else ""
    if sims.max() < 0.25:
        verdict = "NOT SUPPORTED"
    elif not numbers(text) <= numbers(best):
        verdict = f"CONTRADICTED (numbers {sorted(numbers(text))} vs {sorted(numbers(best))})"
    else:
        verdict = "supported"
    print(f"{verdict:38s} sim {sims.max():.2f} | {text}")

# 2) Self-consistency as a hallucination signal (sampled answers simulated for two kinds of question)
def sample_answers(known, n=8):
    if known:
        return [str(x) for x in rng.choice(["1889", "1889", "1889", "1887"], n)]            # stable answer
    return [str(x) for x in rng.choice(["1912", "1931", "1878", "1904", "1921"], n)]                 # model is guessing
for label, known in [("well-known fact", True), ("obscure fact", False)]:
    ans = sample_answers(known)
    top = max(set(ans), key=ans.count)
    print(f"\n{label:16s}: samples {ans} -> agreement {ans.count(top) / len(ans):.0%} for {top!r}")

# 3) Selective answering: abstain when confidence is low (simulated confidences that are informative but imperfect)
n = 1000
correct = rng.random(n) < 0.85
confidence = np.clip(np.where(correct, rng.normal(0.75, 0.15, n), rng.normal(0.5, 0.15, n)), 0, 1)
print(f"\n{'coverage':>9s} {'accuracy on answered':>21s} {'errors shown to users':>22s}")
for coverage in [1.0, 0.9, 0.8, 0.6]:
    keep = confidence >= np.quantile(confidence, 1 - coverage)
    print(f"{coverage:9.0%} {correct[keep].mean():21.3f} {np.sum(~correct & keep):22d}")
```

## [mistakes] Common mistakes

- **Assuming RAG eliminates hallucinations** — models still add unsupported details or misread context.
- **Asking for citations without verifying them.**
- **Rewarding always-answer behaviour** in evals (no unanswerable questions, no credit for abstention).
- **High temperature for factual tasks.**
- **Treating verbal confidence ("I'm 95% sure") as calibrated.**
- **No UX for verification** — users can't see sources or report errors.

## [summary] Key takeaways

- Hallucinations are fluent, unsupported outputs caused by the training objective, knowledge gaps and context issues.
- Distinguish factuality from faithfulness; in RAG, measure faithfulness to retrieved context.
- Detect with claim-level grounding, citation checks, self-consistency and uncertainty.
- Mitigate with grounding, abstention, tools, verification and product design — reduce and contain, not eliminate.

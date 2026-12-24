---
slug: llm-evaluation
summary: LLM evaluation decides whether a model, prompt or pipeline is good enough to ship, and whether a change made it better. Learn to build eval sets, reference-based metrics (exact match, token F1, ROUGE, pass@k), LLM-as-judge with rubrics and its biases, human evaluation and agreement (Cohen's kappa), pairwise win rates, statistical significance with bootstrap and paired tests, benchmarks and contamination, and online evaluation — all computed in code.
difficulty: intermediate
minutes: 50
prerequisites: [prompt-engineering, classification-metrics]
visualizations: [confidence-intervals]
next: hallucinations
tags: [llm evaluation, evals, llm as judge, exact match, f1, rouge, pass@k, human evaluation, cohen kappa, bootstrap, win rate, benchmarks, mmlu, contamination]
practice:
  - q: "Prompt B scores 82% and prompt A 79% on a 100-question eval. Should you ship B?"
    solution: "Not on that alone. With n = 100, the standard error of each accuracy is about √(0.8·0.2/100) ≈ 4%, so a 3-point gap is well within noise. Use a paired analysis on the same questions (count questions where only A or only B is right; McNemar or a paired bootstrap), enlarge the eval set, and inspect the disagreements. Also check cost, latency and failure severity."
  - q: "Compute pass@1 and pass@5 when a model generates n = 10 programs for a problem and c = 3 pass the tests."
    solution: "pass@k = 1 − C(n−c, k)/C(n, k). pass@1 = 1 − C(7,1)/C(10,1) = 1 − 7/10 = 0.30. pass@5 = 1 − C(7,5)/C(10,5) = 1 − 21/252 = 0.917."
  - q: "Name three biases of LLM-as-judge and a mitigation for each."
    solution: "(1) Position bias (prefers the first or second answer): evaluate both orders and average, or count only consistent verdicts. (2) Verbosity bias (prefers longer answers): use rubrics that penalise padding, or length-controlled win rates. (3) Self-preference (favours its own model family's outputs): use a different judge model or a panel. Also calibrate against human labels and measure agreement."
interview:
  - q: "How would you set up evaluation for a customer-support RAG assistant?"
    a: "Build a versioned eval set of 200–1,000 real, anonymised questions covering categories, difficulty, edge cases (unanswerable, multi-hop, policy-sensitive, adversarial or injection), with reference answers and source documents. Evaluate components separately: retrieval (recall@k, MRR on labelled relevant chunks) and generation (faithfulness to retrieved context, answer correctness against references, citation accuracy, tone and policy compliance) using rubric-based LLM-as-judge calibrated on a human-labelled subset (report agreement). Track latency, cost and refusal rate. Compare variants with paired statistics and confidence intervals, and inspect failures qualitatively. Gate deployments in CI on key metrics, then monitor online with user feedback, escalation and resolution rates, sampled human review and drift dashboards, feeding new failures back into the eval set."
quiz:
  - kind: numeric
    prompt: "pass@1 when n = 20 samples and c = 5 pass?"
    answer: 0.25
    tolerance: 0.001
    explanation: "c/n for k = 1."
  - kind: mcq
    prompt: "Cohen's kappa measures:"
    options: ["Accuracy", "Agreement between raters beyond chance", "Latency", "Perplexity"]
    answer: 1
    explanation: "κ = (p_o − p_e)/(1 − p_e)."
  - kind: mcq
    prompt: "Benchmark contamination inflates scores because:"
    options: ["Benchmarks are too easy", "Test items appeared in training data", "Judges are biased", "Temperature is high"]
    answer: 1
    explanation: "Use private, fresh eval sets."
  - kind: mcq
    prompt: "To reduce position bias in pairwise LLM judging:"
    options: ["Always put your model first", "Judge both orderings and aggregate", "Use longer answers", "Skip ties"]
    answer: 1
    explanation: "Swap and average."
---

## [overview] What is LLM evaluation?

**Evals** measure the quality of LLM outputs for your task — the equivalent of a test suite for non-deterministic systems.

| Method | Good for | Watch out for |
|---|---|---|
| **Exact match / accuracy** | classification, extraction, short answers | normalisation (case, punctuation) |
| **Token F1, ROUGE, BLEU** | overlap with references | rewards wording, not meaning |
| **Execution-based** (pass@k, unit tests) | code, SQL, maths | test quality |
| **Semantic similarity** | paraphrase tolerance | thresholds |
| **LLM-as-judge** (rubric, pairwise) | open-ended quality, faithfulness, tone | biases; calibrate with humans |
| **Human evaluation** | gold standard, nuanced quality | cost, agreement |
| **Public benchmarks** (MMLU-Pro, GPQA, SWE-bench, LiveCodeBench, Arena) | model selection | contamination, mismatch with your task |
| **Online metrics** | real impact (resolution, thumbs, retention) | confounders |

## [why] Why this matters for AI engineers

- Without evals, prompt and model changes are **guesswork** — you can't tell improvements from noise or catch regressions.
- Evals decide **model choice, cost/quality trade-offs and launch readiness**.
- Eval-driven development (write evals first, iterate against them) is the core loop of LLM engineering.

## [intuition] The intuition

Evaluating an LLM is like grading exam essays. Multiple-choice questions are easy to grade automatically; essays need a rubric and a careful grader — who might be tired, biased toward long essays, or favour the first essay they read. Good evaluation uses the right grading method for each question type, checks graders against each other, and uses enough questions that luck doesn't decide the result.

## [technical] How it works

### Building an eval set

Sample real inputs (logs, user research), cover categories and edge cases, write references or rubrics, keep it versioned and **private** (avoid contamination), and grow it from production failures. Start with ~50–100 cases; grow to hundreds or thousands for fine distinctions.

### Metrics

- **pass@k** (unbiased): $1 - \binom{n-c}{k}/\binom{n}{k}$.
- **Win rate** in pairwise comparisons, with ties; Elo/Bradley–Terry for many systems.
- **Cohen's kappa**: $\kappa = (p_o - p_e)/(1 - p_e)$ for judge–human agreement.

### Statistics

Paired comparisons on the same items, bootstrap confidence intervals, McNemar's test for paired binary outcomes; report n and CIs, not just point estimates.

### LLM-as-judge practice

Clear rubric with scale anchors, ask for reasoning before the score, reference answers when available, swap positions, use a strong judge (different from the evaluated model), and validate on 50–200 human labels.

```pysnippet
JUDGE_PROMPT = """You are grading an answer to a customer question using the reference and rubric.
Rubric: 5 = fully correct and complete; 3 = partly correct or missing key details; 1 = wrong or unsupported.
<question>{q}</question><reference>{ref}</reference><answer>{ans}</answer>
First explain your reasoning briefly, then output: SCORE: <1-5>"""
# Frameworks: OpenAI Evals, promptfoo, DeepEval, RAGAS, Inspect, LangSmith, Braintrust
```

## [simple] A simple program to start with

Test a model with questions when you already know the answers.

```python
tests = [
    ("Capital of France?", "Paris"),
    ("2 + 2?", "4"),
    ("Largest planet?", "Jupiter"),
]
model_answers = ["It is Paris.", "4", "Saturn"]

correct = 0
for (question, right), answer in zip(tests, model_answers):
    ok = right in answer
    correct = correct + ok
    print(question, answer, "->", "correct" if ok else "wrong")

print("Score:", correct, "of", len(tests))
```

```output
Capital of France? It is Paris. -> correct
2 + 2? 4 -> correct
Largest planet? Saturn -> wrong
Score: 2 of 3
```

**What it does:** Each answer is checked in the same way every time. After you change the prompt or the model, run the same test again and compare the scores.

## [example] Worked example: is B really better?

100 questions; A correct on 79, B on 82. Paired breakdown: both right 74, only A 5, only B 8, both wrong 13. McNemar compares 5 vs 8: χ² = (|5 − 8| − 1)²/(5 + 8) = 4/13 = 0.31 → p ≈ 0.58 — no evidence of a real difference. You'd need many more items (or a bigger effect).

## [python_full] Full program (longer)

```python
import numpy as np, re
from math import comb
from collections import Counter

rng = np.random.default_rng(0)

# 1) Reference-based metrics
def normalise(s):
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).split()
def exact_match(pred, ref):
    return float(normalise(pred) == normalise(ref))
def token_f1(pred, ref):
    p, r = normalise(pred), normalise(ref)
    common = sum((Counter(p) & Counter(r)).values())
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(r)
    return 2 * prec * rec / (prec + rec)
for pred, ref in [("Paris", "paris."), ("The capital is Paris", "Paris"), ("Lyon", "Paris")]:
    print(f"pred {pred!r:24s} ref {ref!r:9s} EM {exact_match(pred, ref):.0f}  F1 {token_f1(pred, ref):.2f}")

# 2) pass@k (unbiased estimator from the Codex paper)
def pass_at_k(n, c, k):
    return 1.0 if n - c < k else 1 - comb(n - c, k) / comb(n, k)
print(f"\nn=10, c=3: pass@1 {pass_at_k(10, 3, 1):.3f}, pass@5 {pass_at_k(10, 3, 5):.3f}")

# 3) Is prompt B better than A? Paired bootstrap + McNemar on simulated per-question results
both, only_a, only_b, neither = 74, 5, 8, 13
a = np.array([1] * both + [1] * only_a + [0] * only_b + [0] * neither)
b = np.array([1] * both + [0] * only_a + [1] * only_b + [0] * neither)
diffs = [np.mean(b[i] - a[i]) for i in (rng.integers(0, 100, 100) for _ in range(10_000))]
lo, hi = np.percentile(diffs, [2.5, 97.5])
chi2 = (abs(only_a - only_b) - 1) ** 2 / (only_a + only_b)
from math import erf, sqrt
p_value = 1 - erf(sqrt(chi2 / 2))                          # chi-square(1 df) survival function
print(f"\nA {a.mean():.2f} vs B {b.mean():.2f}: 95% CI for B-A = [{lo:+.3f}, {hi:+.3f}], McNemar chi2 {chi2:.2f}, p = {p_value:.2f}")
print("the interval includes 0 -> not a significant improvement with 100 items")
for n in [100, 400, 1600]:
    print(f"  with {n:4d} items, the standard error of an ~80% accuracy is ±{np.sqrt(0.8 * 0.2 / n):.3f}")

# 4) LLM-as-judge vs human labels: agreement and position bias (simulated judge behaviour)
human = rng.integers(0, 2, 300)                                    # 1 = answer acceptable
judge = np.where(rng.random(300) < 0.85, human, 1 - human)         # judge agrees 85% of the time
def cohen_kappa(x, y):
    po = np.mean(x == y)
    pe = np.mean(x) * np.mean(y) + (1 - np.mean(x)) * (1 - np.mean(y))
    return (po - pe) / (1 - pe)
print(f"\njudge-human agreement {np.mean(judge == human):.2f}, Cohen's kappa {cohen_kappa(judge, human):.2f}")
true_pref_b = rng.random(500) < 0.5                                 # B truly better half of the time
first_bias = 0.15                                                    # judge favours whichever answer is shown first
p_b_when_a_first = np.where(true_pref_b, 0.9, 0.1) - first_bias
p_b_when_b_first = np.where(true_pref_b, 0.9, 0.1) + first_bias
v1, v2 = rng.random(500) < p_b_when_a_first, rng.random(500) < p_b_when_b_first
print(f"B win rate shown second: {v1.mean():.2f}, shown first: {v2.mean():.2f}, averaged over both orders: {(v1.mean() + v2.mean()) / 2:.2f}")
print(f"verdicts consistent across orderings: {np.mean(v1 == v2):.0%} (inconsistent ones are better treated as ties)")
```

## [mistakes] Common mistakes

- **"Vibe checks"** on a few examples instead of a real eval set.
- **Relying on public benchmarks** that don't reflect your task (or are contaminated).
- **Unvalidated LLM judges** — always measure agreement with human labels.
- **Ignoring variance**: small eval sets, no confidence intervals, single runs at temperature > 0.
- **Optimising to the eval** until it no longer represents production (overfitting prompts to the test set — keep a held-out split).
- **Not tracking cost and latency** alongside quality.

## [summary] Key takeaways

- Build a private, versioned eval set from real inputs and failures; pick metrics per task type.
- Use exact match/F1/execution where possible, rubric LLM-judges for open-ended quality — calibrated against humans.
- Compare systems with paired statistics and confidence intervals; mitigate judge biases (position, verbosity, self-preference).
- Combine offline evals with online monitoring and feed failures back into the set.

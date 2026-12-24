---
slug: instruction-tuning
summary: Instruction tuning turns a base language model, which merely continues text, into an assistant that follows instructions. It fine-tunes on many diverse tasks phrased as instructions with responses. Learn the base and instruct difference, landmark datasets (FLAN, T0, Self-Instruct, Alpaca, Dolly, OpenAssistant, Tulu), why task diversity drives zero-shot generalisation, synthetic data generation and filtering, chat formats, and where instruction tuning sits before preference tuning.
difficulty: advanced
minutes: 40
prerequisites: [llm-fine-tuning, pretraining]
visualizations: []
next: rlhf
tags: [instruction tuning, flan, self-instruct, alpaca, synthetic data, chat models, base vs instruct, task diversity, zero-shot generalization, data curation]
practice:
  - q: "You prompt a base model with 'Write a haiku about autumn.' and it replies 'Write a haiku about winter. Write a haiku about spring.' Why, and what fixes it?"
    solution: "A base model only continues text in the style of its pretraining data. Lists of prompts are common on the web, so continuing the list is plausible. Instruction tuning trains on (instruction → response) pairs so the model learns that an instruction should be followed by a helpful answer. Without tuning, you can use few-shot prompts that show the instruction–answer pattern."
  - q: "Self-Instruct generated 82,000 instructions with a model. Why does it filter out new instructions whose ROUGE-L similarity to existing ones is above 0.7?"
    solution: "To keep the dataset diverse. Without filtering, the generator produces many near-duplicates of the seed tasks, wasting training data and narrowing the task distribution. Diversity of tasks, not raw volume, drives generalisation to unseen instructions. Filters also remove instructions the model can't handle (e.g. about images) and invalid or overly short or long outputs."
interview:
  - q: "How do you create a high-quality instruction-tuning dataset?"
    a: "Define the target capabilities and the distribution of real user requests (task types, domains, languages, lengths, difficulty). Combine sources: human-written expert examples, curated public datasets (licence-checked), real anonymised user prompts with high-quality responses, and synthetic data from a stronger model (Self-Instruct or Evol-Instruct style), seeded with diverse topics and personas. Filter aggressively: dedup (exact and near, e.g. MinHash or embeddings), remove refusals or low-quality answers with heuristics and LLM-judge scoring, verify correctness where possible (run code, check maths), balance categories, add multi-turn and safety examples, and decontaminate against benchmarks. Keep a held-out evaluation set reflecting real use. Measure the effect of mixtures with small ablations; quality and diversity beat size (e.g. LIMA showed 1,000 curated examples go a long way)."
quiz:
  - kind: mcq
    prompt: "The main effect of instruction tuning is to make the model:"
    options: ["Learn new facts", "Follow instructions and respond helpfully in a chat format", "Run faster", "Use less memory"]
    answer: 1
    explanation: "It changes behaviour and format, not knowledge."
  - kind: mcq
    prompt: "FLAN showed that zero-shot performance on unseen tasks improves with:"
    options: ["Fewer tasks", "More diverse instruction tasks in training", "Smaller models", "Removing templates"]
    answer: 1
    explanation: "Task diversity drives generalisation."
  - kind: mcq
    prompt: "Self-Instruct generates training data by:"
    options: ["Crawling forums", "Prompting an LLM with seed tasks to write new instructions and answers, then filtering", "Human labelling only", "Translation"]
    answer: 1
    explanation: "Bootstrapped synthetic data."
---

## [overview] What is instruction tuning?

**Instruction tuning** is supervised fine-tuning on a broad mixture of tasks phrased as natural-language **instructions** with desired **responses**, which produces an **instruct/chat model** from a **base model**.

| | Base model | Instruct model |
|---|---|---|
| trained on | next-token prediction over raw text | + instruction → response pairs (+ preference tuning) |
| behaviour | continues text | answers, follows formats, holds conversations |
| uses | further fine-tuning, research, completion | assistants, apps, agents |

Landmark datasets and models:

| Work | Idea |
|---|---|
| FLAN / T0 | many NLP datasets rephrased with templates → zero-shot gains on unseen tasks |
| InstructGPT | human-written demos → SFT, then RLHF |
| Self-Instruct / Alpaca | LLM-generated instructions from seed tasks |
| Dolly, OpenAssistant | human-crowdsourced open datasets |
| LIMA | 1,000 carefully curated examples ⇒ strong alignment ("superficial alignment" hypothesis) |
| Tulu, OpenHermes, UltraChat | large curated mixtures, synthetic multi-turn chat |

## [why] Why this matters for AI engineers

- Choosing between **base and instruct** checkpoints is a daily decision when fine-tuning or deploying open models.
- Building **domain assistants** often means instruction-tuning on your own task mixture.
- **Synthetic data generation** with a strong model is now a core skill — and a source of subtle quality and licensing problems.

## [intuition] The intuition

A base model is like someone who has read every book but never had a job: ask a question and they might just recite similar questions. Instruction tuning is job training on thousands of different assignments — summarise this, translate that, write code, explain a concept. After enough *variety*, they understand the general rule "when asked to do something, do it well", and handle new kinds of requests they never practised.

## [technical] How it works

### Data recipe

1. **Task coverage**: QA, summarisation, rewriting, extraction, classification, coding, maths, reasoning, brainstorming, creative writing, multi-turn chat, refusals for unsafe requests.
2. **Templates/phrasings**: multiple instruction wordings per task; include zero-shot and few-shot forms; include chain-of-thought answers for reasoning.
3. **Synthetic generation**: Self-Instruct (seed → generate instructions → classify → generate outputs → filter), Evol-Instruct (make instructions harder/more complex), persona-driven generation, distillation from a stronger teacher.
4. **Filtering**: dedup (ROUGE-L, MinHash, embeddings), quality scoring (LLM-judge), correctness verification (unit tests, maths checkers), length and language filters, decontamination.
5. **Formatting**: chat template, system prompts, loss on assistant turns.

### Training

Standard SFT (see LLM fine-tuning): 2–3 epochs, LR ~1e-5–2e-5 (full) or LoRA; packing; mix categories deliberately. Then preference tuning (RLHF/DPO) refines helpfulness, harmlessness and style.

```pysnippet
from datasets import load_dataset
ds = load_dataset("allenai/tulu-3-sft-mixture", split="train[:1%]")
print(ds[0]["messages"])                    # [{'role': 'user', 'content': ...}, {'role': 'assistant', 'content': ...}]
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
print(tok.apply_chat_template(ds[0]["messages"], tokenize=False))   # the exact training/inference format
```

## [simple] A simple program to start with

A base model only continues text. Instruction tuning teaches it to do what you ask.

```python
request = "Name a fruit."

base_model = {request: "Name a vegetable. Name an animal."}
tuned_model = {request: "Apple"}

print("Request:", request)
print("Before:", base_model[request])
print("After:", tuned_model[request])
```

```output
Request: Name a fruit.
Before: Name a vegetable. Name an animal.
After: Apple
```

**What it does:** Before, the model thinks it is reading a list of tasks and writes more of them. After seeing many pairs of request and answer, it answers. (These answers are written by hand to show the difference.)

## [example] Worked example: Self-Instruct filtering

Existing pool: "Write a poem about the sea." New candidate: "Write a short poem about the ocean."
ROUGE-L uses the longest common subsequence (LCS) of words: "write a poem about the" = 5 words. Precision 5/7, recall 5/6 → F = 2PR/(P+R) = 0.769 > 0.7 → **rejected** as a near-duplicate. "Summarise this contract in three bullet points." shares almost nothing → kept.

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(0)

# 1) ROUGE-L based diversity filter (as in Self-Instruct)
def lcs(a, b):
    dp = np.zeros((len(a) + 1, len(b) + 1), int)
    for i in range(len(a)):
        for j in range(len(b)):
            dp[i + 1, j + 1] = dp[i, j] + 1 if a[i] == b[j] else max(dp[i, j + 1], dp[i + 1, j])
    return dp[-1, -1]
def rouge_l(x, y):
    a, b = x.lower().strip(".").split(), y.lower().strip(".").split()
    l = lcs(a, b)
    if l == 0:
        return 0.0
    p, r = l / len(b), l / len(a)
    return 2 * p * r / (p + r)
pool = ["Write a poem about the sea."]
candidates = ["Write a short poem about the ocean.", "Summarise this contract in three bullet points.",
              "Write a poem about the sea at night.", "Convert this table of prices to JSON.", "Explain recursion to a child."]
for c in candidates:
    score = max(rouge_l(p, c) for p in pool)
    verdict = "reject (near-duplicate)" if score > 0.7 else "keep"
    if verdict == "keep":
        pool.append(c)
    print(f"{c:50s} max ROUGE-L {score:.3f} -> {verdict}")

# 2) Why task DIVERSITY matters: zero-shot generalisation to unseen tasks
# Each task is described by an 'instruction embedding' t; the correct answer is y = sign(x . M t).
# A model sees (instruction, input) and must learn the shared rule M - then is tested on NEW instructions.
d_x, d_t = 12, 10
M = rng.normal(size=(d_x, d_t))
def make(tasks, n):
    t = tasks[rng.integers(0, len(tasks), n)]
    x = rng.normal(size=(n, d_x))
    y = (np.einsum("ni,ij,nj->n", x, M, t) > 0).astype(int)
    return np.einsum("ni,nj->nij", x, t).reshape(n, -1), y          # features: instruction x input interactions
unseen_tasks = rng.normal(size=(200, d_t))
X_test, y_test = make(unseen_tasks, 4000)
print("\nsame total budget (4,000 examples), different numbers of distinct training tasks:")
for n_tasks in [1, 3, 10, 30, 300]:
    tasks = rng.normal(size=(n_tasks, d_t))
    X, y = make(tasks, 4000)
    acc = LogisticRegression(C=10, max_iter=3000).fit(X, y).score(X_test, y_test)
    print(f"  {n_tasks:3d} training tasks -> accuracy on 200 never-seen tasks: {acc:.3f}")
print("with few tasks the model memorises them; with many diverse tasks it learns the general rule (cf. FLAN)")
```

## [mistakes] Common mistakes

- **Fine-tuning a base model with the wrong chat template** or mixing templates.
- **Low diversity**: thousands of near-identical synthetic examples.
- **Unverified synthetic data** — wrong maths, broken code, hallucinated facts get learned.
- **Ignoring licences/terms** of datasets and teacher models used for synthetic data.
- **Skipping multi-turn, refusal and safety examples**, producing a brittle assistant.
- **No held-out evaluation** reflecting real user requests.

## [summary] Key takeaways

- Instruction tuning = SFT on diverse instruction → response tasks, turning base models into assistants.
- Task diversity (not volume) drives generalisation to unseen instructions.
- Synthetic data (Self-Instruct, Evol-Instruct, distillation) is powerful but needs heavy filtering and verification.
- It's followed by preference tuning (RLHF/DPO) to refine helpfulness and safety.

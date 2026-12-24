---
slug: genai-fundamentals
summary: Generative AI models learn the distribution of their training data and sample new text, images, audio, code and video from it. Learn how generative models differ from discriminative ones, the main families (autoregressive LLMs, diffusion, VAEs, GANs), foundation models and the pretrain–adapt paradigm, capabilities and limits (hallucination, knowledge cutoff, cost), the GenAI application stack, and how to decide when GenAI is the right tool.
difficulty: beginner
minutes: 35
prerequisites: [what-is-ml, probability-distributions]
visualizations: []
next: llm-architecture
tags: [generative ai, foundation models, llm, diffusion models, generative vs discriminative, genai stack, hallucination, use cases]
practice:
  - q: "Classify each as generative or discriminative: (a) a spam classifier, (b) a model that writes product descriptions, (c) a model that produces images from text, (d) a credit-risk score."
    solution: "(a) discriminative — models p(label | email). (b) generative — models p(text | prompt) and samples from it. (c) generative — text-to-image diffusion. (d) discriminative — predicts a risk probability. Note that LLMs can also do (a) and (d)-style tasks by generating a label, but a dedicated discriminative model is often cheaper and more reliable."
  - q: "A company wants an assistant that answers questions about its 2026 HR policies. List three limits of a raw LLM for this, and the standard fixes."
    solution: "(1) Knowledge cutoff and no private data: the model never saw the policies — fix with retrieval-augmented generation over the policy documents. (2) Hallucination: it may invent plausible policies — fix with grounding, citations, instructions to say 'I don't know', and evaluation. (3) Access control and privacy: answers must respect who may see what — fix with permission-aware retrieval and logging. Also: consistency, via prompt templates, temperature 0 and tests."
interview:
  - q: "How do you decide whether a problem should use GenAI or traditional ML?"
    a: "Use traditional ML or rules when the output is a fixed label or number, data is structured or tabular, there are plenty of labels, and you need low latency, low cost, determinism and easy auditing (fraud scores, demand forecasts). Use GenAI when the input or output is unstructured language, code or images, the task is open-ended (drafting, summarising, extracting from messy documents, conversational interfaces), labels are scarce, or requirements change often. Hybrids are common: an LLM extracts structured fields that feed a classical model, or a small fine-tuned classifier routes requests before an LLM. Decide with a quick prototype and an evaluation set, comparing quality, latency, cost and risk."
quiz:
  - kind: mcq
    prompt: "A generative model learns:"
    options: ["Only decision boundaries", "The data distribution, so it can sample new examples", "Only cluster centres", "Rules written by experts"]
    answer: 1
    explanation: "p(x) or p(x | condition)."
  - kind: mcq
    prompt: "Which family generates images by gradually removing noise?"
    options: ["GANs", "Diffusion models", "Autoregressive LLMs", "k-means"]
    answer: 1
    explanation: "Stable Diffusion, DALL·E 3, Imagen."
  - kind: mcq
    prompt: "A foundation model is:"
    options: ["A small task-specific model", "A large model pretrained on broad data and adapted to many tasks", "A database", "A rule engine"]
    answer: 1
    explanation: "Adapted by prompting, RAG or fine-tuning."
---

## [overview] What is generative AI?

**Generative AI** builds models that **create new content** — text, code, images, audio, video, molecules — by learning the probability distribution of training data and **sampling** from it.

| | Discriminative | Generative |
|---|---|---|
| learns | $p(y \mid x)$ — boundaries | $p(x)$ or $p(x \mid \text{prompt})$ — the data itself |
| output | label, score | new content |
| examples | logistic regression, classifiers | LLMs, diffusion, VAEs, GANs |

Main model families:

| Family | How it generates | Examples |
|---|---|---|
| **Autoregressive transformers** | predict the next token repeatedly | GPT, Claude, Gemini, LLaMA, code models |
| **Diffusion models** | start from noise, denoise step by step | Stable Diffusion, Imagen, video models |
| **VAEs** | decode samples from a learned latent space | latent spaces for diffusion |
| **GANs** | generator vs discriminator | StyleGAN, super-resolution |
| **Multimodal** | text + images/audio/video in and out | vision-language and speech models |

**Foundation models** are large models pretrained on broad data, then adapted by **prompting, retrieval (RAG), tool use or fine-tuning**.

## [why] Why this matters for AI engineers

- Most new AI products are **built on foundation models** rather than trained from scratch; the engineering is in adapting, grounding, evaluating and deploying them.
- Knowing the **capabilities and limits** (hallucination, knowledge cutoff, context limits, cost, latency, non-determinism, prompt injection) prevents expensive failures.
- Choosing **GenAI vs classical ML** wisely is a core design skill.

## [intuition] The intuition

A discriminative model is an art critic: it can tell a Monet from a Van Gogh. A generative model is an artist who studied thousands of paintings and can paint a new one "in the style of". LLMs are artists of text: having read a vast library, they continue any text in a plausible way — which, with the right training, means answering questions, writing code or following instructions.

## [technical] How it works

### The GenAI application stack

1. **Model layer**: hosted APIs or open-weight models (size, modality, context length, price).
2. **Adaptation**: prompt engineering, system prompts, few-shot examples, fine-tuning (LoRA), preference tuning.
3. **Grounding**: RAG over your documents, tools/function calling, databases, web search.
4. **Orchestration**: chains, agents, workflows, memory, guardrails.
5. **Evaluation and observability**: test sets, LLM-as-judge, human review, tracing, cost tracking.
6. **Deployment and governance**: latency, scaling, caching, privacy, security (prompt injection), compliance.

### Capabilities

Drafting and rewriting, summarisation, extraction to structured data, classification without training data, Q&A over documents, code generation, translation, reasoning over multi-step problems, tool use, image/audio understanding and generation.

### Limitations

| Limitation | Mitigation |
|---|---|
| Hallucination | RAG, citations, verification, "I don't know" |
| Knowledge cutoff | retrieval, tools |
| Context limits | chunking, retrieval, summarisation |
| Non-determinism | temperature 0, structured output, tests |
| Cost and latency | smaller models, caching, batching, routing |
| Prompt injection, data leakage | input/output filtering, least-privilege tools |
| Bias, safety | evaluation, policies, human oversight |

### Sampling controls

Temperature (randomness), top-p/top-k, max tokens, stop sequences — the same model can be creative or precise.

## [simple] A simple program to start with

Generative AI makes something new. It chooses the next word by chance, and "temperature" sets how adventurous it is.

```python
import random
random.seed(2)

words = ["sunny", "rainy", "purple"]
chances = [0.7, 0.29, 0.01]

print("Always the most likely:", words[chances.index(max(chances))])

for i in range(4):
    print("The weather is", random.choices(words, chances)[0])
```

```output
Always the most likely: sunny
The weather is rainy
The weather is rainy
The weather is sunny
The weather is sunny
```

**What it does:** If the model always takes the most likely word, it says the same thing every time. Choosing by chance gives different answers, while strange words such as "purple" stay rare.

## [example] Worked example: choosing an approach

A logistics company has three requests:

1. **Predict late deliveries** from tabular shipment data → classical ML (gradient boosting): structured inputs, a label to predict, needs calibration and speed.
2. **Summarise customer complaint emails** for agents → GenAI (LLM summarisation), evaluated on a sample with human ratings.
3. **Extract invoice fields** from PDFs into the ERP → hybrid: OCR + an LLM producing JSON against a schema, with validation rules and human review for low-confidence fields.

## [python_full] Full program (longer)

```python
import numpy as np
from collections import Counter, defaultdict

rng = np.random.default_rng(0)
corpus = ("the model writes text . the model writes code . the user asks questions . the model answers questions . "
          "the user writes prompts . the model reads prompts . the user reads answers .").split()

# Discriminative vs generative on the same data: a classifier vs a sampler
# Generative: estimate p(next word | current word) from counts, then SAMPLE new sentences
transitions = defaultdict(Counter)
for a, b in zip(corpus, corpus[1:]):
    transitions[a][b] += 1
def generate(start="the", max_len=8, temperature=1.0):
    words = [start]
    while words[-1] != "." and len(words) < max_len:
        options = transitions[words[-1]]
        toks = list(options)
        counts = np.array([options[t] for t in toks], float)
        logits = np.log(counts) / temperature
        p = np.exp(logits - logits.max())
        p /= p.sum()
        words.append(toks[rng.choice(len(toks), p=p)])
    return " ".join(words)
seen = {" ".join(corpus[i:j + 1]) for i in range(len(corpus)) for j in range(i, len(corpus)) if corpus[j] == "." and (i == 0 or corpus[i - 1] == ".")}
print("generated sentences (new ones are marked *):")
for _ in range(6):
    s = generate()
    print(f"  {'*' if s not in seen else ' '} {s}")

# Temperature: precise vs creative sampling from the same model
counts = transitions["the"]
toks = list(counts)
c = np.array([counts[t] for t in toks], float)
for T in [0.2, 1.0, 3.0]:
    logits = np.log(c) / T
    p = np.exp(logits - logits.max())
    p /= p.sum()
    print(f"temperature {T}: p(next word | 'the') = " + ", ".join(f"{t} {q:.2f}" for t, q in zip(toks, p)))
print("low temperature sharpens toward the most likely word; high temperature flattens the choices")

# Discriminative: a classifier only maps inputs to labels (here: is the subject 'model' or 'user'?)
def classify(sentence):
    return "model" if "model" in sentence.split() else "user"
print("\nclassifier output:", classify("the model reads prompts ."), "- it labels data but cannot create new sentences")

# Hallucination in miniature: the sampler produces sentences that never appeared in the data
unseen = [s for s in (generate() for _ in range(500)) if s not in seen and s.endswith(".")]
print(f"{len(unseen)} of 500 samples were new sentences not in the training data, e.g. {unseen[:2]}")
print("some are plausible ('the user reads prompts'), some are wrong - the model only knows what is likely, not what is true")
print("(useful for creativity, dangerous when presented as facts - hence grounding and verification)")
```

## [mistakes] Common mistakes

- **Using an LLM where a simple model or rule is cheaper and more reliable.**
- **Treating fluent output as correct** without grounding or verification.
- **No evaluation set** — judging quality from a handful of demos.
- **Ignoring cost and latency** at production scale.
- **Sending sensitive data** to external APIs without review of data policies.
- **Underestimating prompt injection** when models read untrusted content or call tools.

## [summary] Key takeaways

- Generative models learn data distributions and sample new content; discriminative models predict labels.
- Main families: autoregressive LLMs, diffusion, VAEs, GANs; foundation models are adapted via prompting, RAG, tools and fine-tuning.
- GenAI excels at unstructured, open-ended tasks but hallucinates, has cutoffs and costs more.
- Build with a full stack — grounding, orchestration, evaluation, guardrails — and choose GenAI only where it beats simpler tools.

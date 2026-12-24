---
slug: rlhf
summary: Reinforcement learning from human feedback aligns an LLM with human preferences. Learn the full pipeline (supervised fine-tuning, a Bradley–Terry reward model trained on pairwise comparisons, and PPO with a KL penalty to the reference model) and the simpler alternatives (DPO and its variants, RLAIF and Constitutional AI, and RL with verifiable rewards such as GRPO for reasoning). It also covers reward hacking and Goodhart's law, each demonstrated in code.
difficulty: advanced
minutes: 55
prerequisites: [instruction-tuning, logistic-regression, cross-entropy]
visualizations: []
next: lora
tags: [rlhf, reward model, bradley-terry, ppo, kl penalty, dpo, rlaif, constitutional ai, grpo, rlvr, reward hacking, alignment, preference tuning]
practice:
  - q: "Why do RLHF objectives include a KL-divergence penalty to the reference (SFT) model?"
    solution: "The reward model is an imperfect proxy trained on a limited distribution. Unconstrained optimisation finds outputs that score highly on the proxy but are bad, such as excessive length, flattery or odd token patterns (reward hacking). The KL penalty keeps the policy close to the SFT model, where the reward model is reliable, preserves fluency and diversity, and stabilises training. The coefficient β trades reward against staying close."
  - q: "What is the key insight behind DPO?"
    solution: "The KL-regularised RL objective has a closed-form optimal policy π*(y|x) ∝ π_ref(y|x)·exp(r(x,y)/β). Inverting this expresses the reward through the policy: r = β log(π/π_ref) + const. Substituting into the Bradley–Terry preference likelihood gives a loss on the policy directly: −log σ(β[log π(y_w)/π_ref(y_w) − log π(y_l)/π_ref(y_l)]). No separate reward model, no sampling, no PPO — just a classification-style loss on preference pairs."
  - q: "A reward model gives 0.9 to response A and 0.2 to response B. Under Bradley–Terry, what's the probability humans prefer A?"
    solution: "σ(0.9 − 0.2) = σ(0.7) = 1/(1 + e^−0.7) = 0.668."
interview:
  - q: "Compare PPO-based RLHF, DPO and GRPO."
    a: "PPO-RLHF: train a reward model on human comparisons, then optimise the policy with PPO (clipped policy gradients, a value/critic model, KL penalty to the reference). It's flexible and online (it learns from its own samples) but complex: four models in memory (policy, reference, reward, value), and sensitive to hyperparameters. DPO: optimises the policy directly on offline preference pairs with a logistic loss derived from the KL-regularised objective. It's simple, stable and cheap, but offline (no exploration) and can over-optimise, with variants such as IPO, KTO, ORPO and SimPO addressing issues. GRPO (group relative policy optimisation): samples a group of responses per prompt, uses group-normalised rewards as advantages (no critic model), and is often paired with verifiable rewards (unit tests, maths answers) — RLVR — to train reasoning models. Choice: DPO for preference/style alignment with existing pairs; PPO or GRPO when you have a reliable reward signal and need online improvement."
quiz:
  - kind: mcq
    prompt: "The reward model in RLHF is trained on:"
    options: ["Next-token prediction", "Pairwise human preference comparisons", "Image labels", "Unit tests only"]
    answer: 1
    explanation: "Bradley–Terry loss."
  - kind: mcq
    prompt: "Reward hacking is when the policy:"
    options: ["Crashes", "Exploits flaws in the reward model to get high reward without real quality", "Learns too slowly", "Forgets tokens"]
    answer: 1
    explanation: "Goodhart's law."
  - kind: mcq
    prompt: "DPO removes the need for:"
    options: ["Preference data", "A separately trained reward model and RL sampling loop", "A reference model", "Tokenization"]
    answer: 1
    explanation: "Still uses a reference model."
  - kind: numeric
    prompt: "Bradley–Terry P(A preferred) when r_A − r_B = 0? "
    answer: 0.5
    tolerance: 0.001
    explanation: "σ(0)."
---

## [overview] What is RLHF?

**RLHF** fine-tunes an LLM to produce outputs humans prefer — helpful, honest, harmless, well-formatted — when "correct" can't be written down as a label.

Classic pipeline (InstructGPT, 2022):

1. **SFT**: fine-tune on human demonstrations → $\pi_{SFT}$ (also the reference $\pi_{ref}$).
2. **Reward model (RM)**: humans compare pairs of responses; train $r_\phi(x, y)$ so preferred responses score higher.
3. **RL (PPO)**: maximise $\mathbb{E}[r_\phi(x, y)] - \beta \, \text{KL}(\pi_\theta \| \pi_{ref})$.

Modern landscape:

| Method | Signal | Notes |
|---|---|---|
| PPO-RLHF | learned RM | online; complex |
| **DPO** (+ IPO, KTO, ORPO, SimPO) | preference pairs directly | offline, simple — very popular |
| RLAIF / Constitutional AI | AI-generated preferences guided by principles | scales feedback |
| **RLVR / GRPO** | verifiable rewards (tests pass, maths answer correct) | trains reasoning models |
| Best-of-N / rejection sampling | RM picks best samples for SFT | simple, strong baseline |

## [why] Why this matters for AI engineers

- Preference tuning creates the "personality" and safety behaviour of every chat model you use.
- **DPO on your own preference data** (e.g., thumbs-up/down, edited responses) is a practical way to improve a product model.
- Understanding **reward hacking** explains failure modes like verbosity, sycophancy and over-refusal — and applies to any system optimised against an automated metric, including LLM-as-judge evals.

## [intuition] The intuition

It's easier for people to say "this answer is better than that one" than to write the perfect answer. RLHF collects many such judgements, trains a "taste model" (the reward model) to predict them, then lets the LLM practise writing answers the taste model likes. A leash (the KL penalty) stops it from wandering into weird answers that fool the taste model — like a student who learns that long essays get good grades and starts padding.

## [technical] How it works

### Reward model (Bradley–Terry)

$$P(y_w \succ y_l \mid x) = \sigma\big(r(x, y_w) - r(x, y_l)\big), \quad \mathcal{L}_{RM} = -\log \sigma(r_w - r_l)$$

Usually an LLM with a scalar head, initialised from the SFT model.

### PPO objective

Per-token reward $= r_\phi$ at the end $- \beta \log \frac{\pi_\theta(y_t)}{\pi_{ref}(y_t)}$; PPO's clipped surrogate with advantages from a value model (GAE).

### Closed form and DPO

The optimum of $\max_\pi \mathbb{E}[r] - \beta \text{KL}(\pi \| \pi_{ref})$ is $\pi^*(y|x) = \frac{1}{Z(x)} \pi_{ref}(y|x) e^{r(x,y)/\beta}$. DPO loss:

$$\mathcal{L}_{DPO} = -\log \sigma\Big(\beta \log \frac{\pi_\theta(y_w|x)}{\pi_{ref}(y_w|x)} - \beta \log \frac{\pi_\theta(y_l|x)}{\pi_{ref}(y_l|x)}\Big)$$

### GRPO (group relative)

For each prompt sample G responses, compute rewards $r_i$, advantages $A_i = (r_i - \bar r)/\text{std}(r)$, apply a PPO-style clipped update with a KL term — no critic needed.

```pysnippet
from trl import DPOTrainer, DPOConfig
from datasets import load_dataset
pairs = load_dataset("json", data_files="prefs.jsonl")["train"]      # {"prompt": ..., "chosen": ..., "rejected": ...}
trainer = DPOTrainer(model="my-org/sft-model", args=DPOConfig(output_dir="dpo", beta=0.1, learning_rate=5e-7,
                     num_train_epochs=1, per_device_train_batch_size=4, gradient_accumulation_steps=16, bf16=True),
                     train_dataset=pairs, processing_class=tokenizer)
trainer.train()
```

## [simple] A simple program to start with

People choose the better of two answers, and the model learns what they like.

```python
scores = {"polite": 0, "rude": 0}
choices = ["polite", "polite", "rude", "polite"]      # what people chose

for chosen in choices:
    other = "rude" if chosen == "polite" else "polite"
    scores[chosen] = scores[chosen] + 1
    scores[other] = scores[other] - 1

print(scores)
print("The model should be:", max(scores, key=scores.get))
```

```output
{'polite': 2, 'rude': -2}
The model should be: polite
```

**What it does:** Each choice gives a point to one style and takes a point from the other. The model is then trained to give answers with a high score.

## [example] Worked example: one DPO term

β = 0.1. For the chosen response, log π_θ − log π_ref = +2.0; for the rejected, −1.0.
Margin = 0.1 × (2.0 − (−1.0)) = 0.3 → loss = −log σ(0.3) = −log 0.574 = 0.554. Before training (both ratios 0) the loss is −log σ(0) = 0.693; the loss falls as the policy raises the chosen response relative to the rejected one, compared with the reference.

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(0)
sigmoid = lambda z: 1 / (1 + np.exp(-z))

# A pool of 300 candidate responses, each with a hidden quality and a length (1-15 sentences).
n = 300
quality, length = rng.normal(size=n), rng.integers(1, 16, size=n).astype(float)
true_utility = quality + 0.5 * np.minimum(length, 5) - 0.6 * np.maximum(length - 6, 0)   # long is good... up to a point

# 1) Human preference pairs, but annotators only ever saw responses of up to 6 sentences
short = np.where(length <= 6)[0]
a, b = rng.choice(short, 3000), rng.choice(short, 3000)
prefer_a = rng.random(3000) < sigmoid(true_utility[a] - true_utility[b])        # Bradley-Terry with noise
features = np.column_stack([quality, length])
rm = LogisticRegression(fit_intercept=False).fit(features[a] - features[b], prefer_a)
reward = features @ rm.coef_[0]
print(f"reward model weights: quality {rm.coef_[0][0]:.2f}, length {rm.coef_[0][1]:.2f}  (it learned 'longer is better')")
print(f"P(prefer A) when r_A - r_B = 0.7: {sigmoid(0.7):.3f}")

# 2) KL-regularised optimum pi* ∝ pi_ref * exp(r / beta): stronger optimisation = smaller beta
ref_logits = 0.3 * quality - 0.5 * length            # the SFT model prefers short answers
pi_ref = np.exp(ref_logits - ref_logits.max())
pi_ref /= pi_ref.sum()
print(f"\n{'beta':>6s} {'RM reward':>10s} {'TRUE utility':>13s} {'KL to ref':>10s} {'avg length':>11s}")
for beta in [100, 10, 3, 1.5, 1, 0.3, 0.03]:
    logits = np.log(pi_ref) + reward / beta
    pi = np.exp(logits - logits.max())
    pi /= pi.sum()
    kl = float(np.sum(pi * np.log(pi / pi_ref)))
    print(f"{beta:6.2f} {pi @ reward:10.2f} {pi @ true_utility:13.2f} {kl:10.2f} {pi @ length:11.1f}")
print("as beta shrinks the proxy reward keeps rising, but TRUE utility peaks then falls: reward hacking (padding)")

# 3) DPO directly on preference pairs (policy = logits over the candidate pool)
def dpo_train(beta=0.5, lr=0.5, epochs=30):
    theta = np.log(pi_ref).copy()
    ref = np.log(pi_ref)
    w = np.where(prefer_a, a, b)
    l = np.where(prefer_a, b, a)
    for _ in range(epochs):
        margin = beta * ((theta[w] - ref[w]) - (theta[l] - ref[l]))       # log Z cancels in the difference
        g = -(1 - sigmoid(margin)) * beta / len(w)
        grad = np.zeros(n)
        np.add.at(grad, w, g)
        np.add.at(grad, l, -g)
        theta -= lr * grad * 100
    pi = np.exp(theta - theta.max())
    return pi / pi.sum(), float(np.mean(-np.log(sigmoid(margin))))
pi_dpo, loss = dpo_train()
print(f"\nDPO: final loss {loss:.3f} (start {np.log(2):.3f}); true utility {pi_ref @ true_utility:.2f} (reference) -> {pi_dpo @ true_utility:.2f} (DPO)")
print(f"probability on long responses no annotator judged: reference {pi_ref[length > 6].sum():.2f}, DPO {pi_dpo[length > 6].sum():.2f}")
print("DPO only reshapes probability among responses that appear in preference pairs, so it cannot exploit the")
print("reward model's length extrapolation. (In this toy every short candidate appears in many pairs; real LLMs must generalise.)")

# Worked example
print(f"\nDPO term with margin 0.1*(2.0-(-1.0)): loss {-np.log(sigmoid(0.3)):.3f} vs {-np.log(sigmoid(0.0)):.3f} at start")
```

## [mistakes] Common mistakes

- **Over-optimising** (β too small, too many steps) → verbosity, sycophancy, reward hacking.
- **Noisy or biased preference data** (annotators favouring length or confident tone).
- **Evaluating with the same reward model/judge you optimised against.**
- **Skipping SFT** before preference tuning — DPO/PPO assume a reasonable starting policy.
- **Too high a learning rate for DPO** (typical 1e-7 to 5e-6 for full fine-tuning).
- **Ignoring over-refusal** when tuning for harmlessness.

## [summary] Key takeaways

- RLHF: SFT → reward model from pairwise preferences (Bradley–Terry) → PPO with a KL penalty.
- DPO optimises preferences directly with a logistic loss derived from the KL-regularised optimum.
- RLAIF/Constitutional AI scale feedback; GRPO with verifiable rewards trains reasoning models.
- Reward models are proxies — guard against reward hacking with KL, held-out evals and human review.

---
slug: learning-rates
summary: The learning rate is the single most important training hyperparameter. Learn how to pick it with a range test, and how warmup, step, cosine and one-cycle schedules change it during training to get fast, stable convergence.
difficulty: intermediate
minutes: 35
prerequisites: [optimizers]
visualizations: [gradient-descent, optimizers]
next: regularization
tags: [optimization, learning rate, schedules, warmup, cosine decay, lr finder]
practice:
  - q: "For f(w) = 5w², gradient descent uses w ← w − η·10w. For which learning rates does it converge? Which gives the fastest convergence?"
    solution: "w ← (1 − 10η)w converges when |1 − 10η| < 1, i.e. 0 < η < 0.2. η = 0.1 makes the factor 0: convergence in one step. Above 0.2 it diverges; between 0.1 and 0.2 it oscillates but converges."
  - q: "A cosine schedule decays from 3e-4 to 0 over 10,000 steps. What is the learning rate at step 5,000?"
    solution: "lr = 0.5·3e-4·(1 + cos(π·0.5)) = 0.5·3e-4·1 = 1.5e-4."
  - q: "Your loss is NaN after 200 steps of fine-tuning. List three learning-rate-related fixes."
    solution: "Lower the peak learning rate; add or lengthen warmup; add gradient clipping (e.g. max norm 1.0). Also check for fp16 overflow and bad data."
interview:
  - q: "Why do transformers need learning-rate warmup?"
    a: "At initialisation, Adam's second-moment estimates are based on very few gradients and are unreliable, and the network's activations and gradients can be large and unstable. Taking full-size steps immediately can push the model into a bad region or cause divergence. Linearly increasing the learning rate over the first few hundred to few thousand steps lets the statistics settle and the network reach a stable regime before large updates."
  - q: "How do you choose a learning rate for a new problem?"
    a: "Start from known defaults for the model family (e.g. 1e-3 Adam for small nets, 1e-4–3e-4 for transformer pre-training, 1e-5–5e-5 for full fine-tuning, 1e-4–1e-3 for LoRA). Run an LR range test: increase the LR exponentially over a few hundred steps and pick a value about 10× below where the loss starts to blow up. Then do a small log-scale sweep (e.g. 3 values per decade) on a short run and pick by validation loss."
quiz:
  - kind: mcq
    prompt: "If the training loss explodes to NaN early, the learning rate is most likely:"
    options: ["Too small", "Too large", "Perfect", "Irrelevant"]
    answer: 1
    explanation: "Steps overshoot and diverge."
  - kind: mcq
    prompt: "A loss that decreases extremely slowly and steadily suggests the learning rate is:"
    options: ["Too large", "Too small", "Exactly right", "Negative"]
    answer: 1
    explanation: "Tiny steps."
  - kind: numeric
    prompt: "Linear warmup to 1e-3 over 1000 steps: what is the LR at step 250? (scientific, e.g. 0.00025)"
    answer: 0.00025
    tolerance: 0.000001
    explanation: "1e-3 × 250/1000."
  - kind: mcq
    prompt: "Why decay the learning rate late in training?"
    options: ["To speed up early progress", "To shrink SGD's noise ball and settle into a minimum", "To increase regularisation", "To save memory"]
    answer: 1
    explanation: "Smaller steps reduce the bouncing around the minimum."
---

## [overview] What is the learning rate?

The **learning rate** $\eta$ scales every update:

$$\theta \leftarrow \theta - \eta\cdot\text{update}$$

- **Too small**: training crawls, and may stall on plateaus.
- **Too large**: the loss oscillates, gets worse, or explodes to NaN.
- **Just right**: fast, steady decrease.

A **learning-rate schedule** changes $\eta$ during training, typically: warm up from near 0, hold or peak, then decay toward 0.

## [why] Why this matters for AI engineers

- It's the hyperparameter with the largest effect on results; when in doubt, tune it first.
- Fine-tuning LLMs, training LoRA adapters and training from scratch all use different LR ranges; using the wrong range is a classic cause of failed runs.
- Schedules (warmup + cosine) are standard in every modern training recipe; you'll configure them in Hugging Face, PyTorch Lightning and similar tools.
- Reading loss curves to diagnose LR problems is a core debugging skill.

## [intuition] The intuition

Walking down a foggy mountain: the learning rate is your stride length. Tiny strides are safe but take forever. Giant strides overshoot the valley and land on the opposite slope, possibly higher than where you started.

A schedule is how a sensible hiker moves: careful steps at the start while getting your bearings (warmup), confident long strides in the middle, and small careful steps at the end to settle into the lowest point (decay).

::viz[gradient-descent]

Push the learning rate in the simulation from small to large and watch the path go from slow, to fast, to oscillating, to diverging.

## [technical] How it works

### Stability limit

On a quadratic with curvature (second derivative) $L$, gradient descent converges only if $\eta < 2/L$; the optimum is $\eta = 1/L$. For neural networks, the largest Hessian eigenvalue plays the role of $L$, which is why normalisation and good initialisation (smoother landscapes) allow larger learning rates.

### Common schedules

| Schedule | Formula / shape | Used in |
|---|---|---|
| Constant | $\eta$ | quick experiments |
| Step decay | multiply by 0.1 every k epochs | classic CNN training |
| Exponential | $\eta_0\gamma^t$ | older setups |
| **Cosine** | $\eta_{\min} + \frac12(\eta_0 - \eta_{\min})(1 + \cos(\pi t/T))$ | transformers, most modern training |
| Linear decay | straight line to 0 | BERT, many fine-tuning scripts |
| **One-cycle** | up then down within one run | fast training (fastai) |
| Reduce-on-plateau | cut when validation stalls | when total steps unknown |
| WSD (warmup–stable–decay) | flat then quick decay at the end | LLM pre-training with checkpoints |

### Warmup

Linear increase from ~0 to $\eta_{\max}$ over the first 1–10% of steps (or a fixed few hundred/thousand). Essential for transformers with Adam.

### The LR range test

Train briefly while increasing $\eta$ exponentially from $10^{-7}$ to $1$; plot loss vs $\eta$. The loss falls, flattens, then explodes. Choose a peak LR about one order of magnitude below the explosion point.

### Interactions

- **Batch size**: larger batch → larger LR (linear or sqrt scaling).
- **Optimiser**: Adam typically uses LRs 10–100× smaller than SGD + momentum.
- **Gradient clipping** (cap the gradient norm) prevents a single bad batch from causing a huge step.
- **Layer-wise LRs**: when fine-tuning, a smaller LR for pre-trained layers than for a new head (discriminative fine-tuning).

### Typical ranges

| Setting | Learning rate |
|---|---|
| Adam, small MLP/CNN | 1e-3 |
| SGD + momentum, ResNet | 0.1 (batch 256) |
| Transformer pre-training (AdamW) | 1e-4 – 6e-4 |
| Full fine-tuning (BERT/LLM) | 1e-5 – 5e-5 |
| LoRA fine-tuning | 1e-4 – 3e-4 |

## [simple] A simple program to start with

The learning rate is the size of each step.

```python
def train(learning_rate):
    x = 0
    for step in range(20):
        slope = 2 * (x - 5)
        x = x - learning_rate * slope
    return round(x, 2)

print("Too small:", train(0.001))
print("Good:", train(0.1))
print("Too big:", train(1.1))
```

```output
Too small: 0.2
Good: 4.94
Too big: -186.69
```

**What it does:** The best answer is 5. Tiny steps have hardly moved. Good steps arrive. Steps that are too big jump over the answer and get further away each time.

## [example] Worked example

$f(w) = 5w^2$, $w_0 = 1$, gradient $10w$, so $w_{t+1} = (1 - 10\eta)w_t$.

| $\eta$ | factor | behaviour |
|---|---|---|
| 0.01 | 0.9 | slow: $w_{20}\approx0.12$ |
| 0.1 | 0 | converges in one step |
| 0.15 | −0.5 | oscillates, converges |
| 0.25 | −1.5 | diverges: $w_{10}\approx57.7$ |

The stability limit is $2/L = 2/10 = 0.2$. Real networks have many curvatures at once: the LR must respect the sharpest direction while making progress in the flattest, which is why adaptive optimisers and normalisation help.

## [python_full] Full program (longer)

```python
import numpy as np

# Stability on f(w) = 5 w^2
for lr in (0.01, 0.1, 0.15, 0.25):
    w = 1.0
    for _ in range(20):
        w -= lr * 10 * w
    print(f"lr={lr:5}: w after 20 steps = {w:.4g}")

def warmup_cosine(step, total=10_000, warmup=500, peak=3e-4, floor=0.0):
    if step < warmup:
        return peak * step / warmup
    progress = (step - warmup) / (total - warmup)
    return floor + 0.5 * (peak - floor) * (1 + np.cos(np.pi * progress))

for s in (0, 250, 500, 2500, 5250, 9000, 10_000):
    print(f"step {s:6d}: lr = {warmup_cosine(s):.2e}")

# LR range test on a small logistic regression problem
rng = np.random.default_rng(0)
X = rng.normal(size=(2000, 20))
w_true = rng.normal(size=20)
y = (X @ w_true > 0).astype(float)
w = np.zeros(20)
lrs = np.geomspace(1e-4, 100, 120)
losses = []
for lr in lrs:
    idx = rng.integers(0, 2000, 64)
    p = 1 / (1 + np.exp(-np.clip(X[idx] @ w, -30, 30)))
    w -= lr * X[idx].T @ (p - y[idx]) / 64
    pa = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
    losses.append(-np.mean(y * np.log(pa + 1e-12) + (1 - y) * np.log(1 - pa + 1e-12)))
best = lrs[int(np.argmin(losses))]
print(f"loss lowest near lr = {best:.3g}; pick roughly {best / 10:.3g} for training")
```

## [mistakes] Common mistakes

- **Tuning everything except the learning rate.**
- **Copying an LR from a different optimiser, batch size or model size.**
- **No warmup for transformers**, leading to early divergence.
- **Schedules tied to the wrong step count** (e.g. computed for 10 epochs but training for 3, so the LR never decays).
- **Comparing runs at different LRs after a fixed small number of steps** — a lower LR may win long-term.

## [summary] Key takeaways

- The learning rate sets the step size; too high diverges, too low crawls.
- Stability requires $\eta < 2/L$ for curvature $L$.
- Standard recipe: linear warmup, then cosine or linear decay.
- Find a good peak LR with a range test and a short log-scale sweep; adjust when batch size or optimiser changes.

---
slug: kl-divergence
summary: KL divergence measures how much one probability distribution differs from another. It appears in VAEs, RLHF and PPO penalties, knowledge distillation, variational inference and drift monitoring — and its asymmetry matters.
difficulty: advanced
minutes: 40
prerequisites: [cross-entropy]
visualizations: [entropy, distributions]
next: mutual-information
tags: [information theory, kl divergence, vae, rlhf, distillation, drift, jensen-shannon]
practice:
  - q: "p = (0.5, 0.5), q = (0.9, 0.1). Compute KL(p‖q) and KL(q‖p) in nats."
    solution: "KL(p‖q) = 0.5 ln(0.5/0.9) + 0.5 ln(0.5/0.1) = 0.5(−0.588) + 0.5(1.609) ≈ 0.511. KL(q‖p) = 0.9 ln(1.8) + 0.1 ln(0.2) = 0.529 − 0.161 ≈ 0.368. They differ: KL is not symmetric."
  - q: "Why does KL(p‖q) become infinite if q(x) = 0 somewhere p(x) > 0?"
    solution: "The term p(x) log(p(x)/q(x)) contains log(p/0) = ∞. Intuitively, q says an event is impossible but it happens under p: infinitely surprising. That's why smoothing / epsilon is needed when estimating KL from histograms."
  - q: "In RLHF, the objective is reward − β·KL(π‖π_ref). What happens if β is too small? Too large?"
    solution: "Too small: the policy drifts far from the reference model and exploits flaws in the reward model (reward hacking), producing degenerate text. Too large: the policy barely changes, so it doesn't improve on the reference."
interview:
  - q: "What is KL divergence, and is it a distance?"
    a: "KL(p‖q) = Σ p(x) log(p(x)/q(x)) = cross-entropy H(p, q) − entropy H(p): the extra bits needed to encode samples from p using a code optimised for q. It's ≥ 0 and = 0 iff p = q, but it's not a metric: it's asymmetric and doesn't satisfy the triangle inequality. Jensen–Shannon divergence is a symmetric, bounded alternative."
  - q: "Explain forward vs reverse KL and when each is used."
    a: "Forward KL(p‖q), minimised over q, is 'mean-seeking'/mass-covering: q must put mass wherever p does, so it spreads out to cover all modes (maximum likelihood minimises this). Reverse KL(q‖p) is 'mode-seeking': q is penalised for putting mass where p has little, so it locks onto one mode. Variational inference (and VAEs) minimise reverse KL to the posterior; RLHF's penalty KL(π‖π_ref) is also reverse-direction from the policy's view."
quiz:
  - kind: mcq
    prompt: "KL(p‖q) = 0 exactly when:"
    options: ["p and q have the same mean", "p = q", "q is uniform", "p is uniform"]
    answer: 1
    explanation: "Gibbs' inequality."
  - kind: mcq
    prompt: "Is KL divergence symmetric?"
    options: ["Yes, always", "No, in general KL(p‖q) ≠ KL(q‖p)", "Only for discrete distributions", "Only in bits"]
    answer: 1
    explanation: "Direction matters."
  - kind: mcq
    prompt: "In a VAE, the KL term pushes the encoder's distribution toward:"
    options: ["The data distribution", "The prior, typically N(0, I)", "A uniform distribution", "The decoder output"]
    answer: 1
    explanation: "It regularises the latent space."
  - kind: mcq
    prompt: "Minimising cross-entropy H(p, q) over q is equivalent to minimising:"
    options: ["KL(q‖p)", "KL(p‖q)", "H(q)", "Mutual information"]
    answer: 1
    explanation: "H(p, q) = H(p) + KL(p‖q), and H(p) is constant."
---

## [overview] What is KL divergence?

The **Kullback–Leibler divergence** measures how different a distribution $q$ is from a reference distribution $p$:

$$\text{KL}(p\,\|\,q) = \sum_x p(x)\log\frac{p(x)}{q(x)} = \underbrace{H(p, q)}_{\text{cross-entropy}} - \underbrace{H(p)}_{\text{entropy}}$$

- It's always $\ge 0$, and $= 0$ only when $p = q$.
- It's **not symmetric**: $\text{KL}(p\|q)\ne\text{KL}(q\|p)$ in general, so it isn't a true distance.
- It's infinite if $q(x) = 0$ anywhere $p(x) > 0$.

For continuous distributions the sum becomes an integral.

## [why] Why this matters for AI engineers

- **Training**: minimising cross-entropy is minimising KL from the data to the model.
- **VAEs**: the loss includes $\text{KL}(q(\mathbf{z}\mid\mathbf{x})\,\|\,\mathcal{N}(0, \mathbf{I}))$.
- **RLHF / PPO / DPO**: a KL penalty keeps the fine-tuned LLM close to the reference model and prevents reward hacking.
- **Knowledge distillation**: the student minimises KL to the teacher's softened outputs.
- **Variational inference** fits approximate posteriors by minimising KL.
- **Monitoring**: KL (or the symmetric PSI / JS divergence) between training and live feature distributions detects **data drift**.

## [intuition] The intuition

You've built a compression code tuned for English text ($q$), and you use it to compress French text ($p$). It still works, but it's wasteful: common French letter patterns get long codes. KL divergence is **how many extra bits per symbol** you waste by using the wrong code.

The asymmetry is natural: using an English code on French wastes a different amount than using a French code on English.

::viz[entropy]

## [technical] How it works

### Key properties

- **Gibbs' inequality**: $\text{KL}(p\|q)\ge0$.
- **Not a metric**: asymmetric, no triangle inequality.
- **Additive** for independent components: KL of product distributions = sum of KLs.
- **Invariant** to reparameterising the variable (for continuous distributions).

### Closed form for Gaussians

For univariate normals:

$$\text{KL}\big(\mathcal{N}(\mu_1, \sigma_1^2)\,\|\,\mathcal{N}(\mu_2, \sigma_2^2)\big) = \log\frac{\sigma_2}{\sigma_1} + \frac{\sigma_1^2 + (\mu_1 - \mu_2)^2}{2\sigma_2^2} - \frac12$$

The VAE KL term with $q = \mathcal{N}(\mu, \sigma^2)$ and prior $\mathcal{N}(0, 1)$ is $\frac12(\mu^2 + \sigma^2 - 1 - \log\sigma^2)$ per latent dimension.

### Forward vs reverse KL

Fitting a single Gaussian $q$ to a two-peaked $p$:

| Minimise | Behaviour | Result |
|---|---|---|
| $\text{KL}(p\,\|\,q)$ (forward) | mass-covering, mean-seeking | wide $q$ covering both peaks |
| $\text{KL}(q\,\|\,p)$ (reverse) | mode-seeking, zero-forcing | narrow $q$ on one peak |

### KL in RLHF

$$\max_\pi\ \mathbb{E}_{y\sim\pi}[r(x, y)] - \beta\,\text{KL}\big(\pi(\cdot\mid x)\,\|\,\pi_{\text{ref}}(\cdot\mid x)\big)$$

Estimated per token as $\log\pi(y_t) - \log\pi_{\text{ref}}(y_t)$ on sampled text. DPO is derived from this same objective.

### Related divergences

- **Jensen–Shannon**: $\text{JS} = \frac12\text{KL}(p\|m) + \frac12\text{KL}(q\|m)$ with $m = \frac{p+q}{2}$. Symmetric, bounded by $\log2$; used in the original GAN analysis.
- **PSI (population stability index)**: $\sum(p - q)\log(p/q)$, the symmetric KL used in credit-risk and drift monitoring.
- **Wasserstein distance**: a true metric that behaves well even when supports don't overlap.

## [simple] A simple program to start with

KL divergence tells you how different a guess is from the truth.

```python
import math

def kl(truth, guess):
    total = 0
    for t, g in zip(truth, guess):
        total = total + t * math.log(t / g)
    return round(total, 3)

truth = [0.7, 0.3]           # 70% tea, 30% coffee
print("Same guess:", kl(truth, [0.7, 0.3]))
print("Close guess:", kl(truth, [0.6, 0.4]))
print("Bad guess:", kl(truth, [0.1, 0.9]))
```

```output
Same guess: 0.0
Close guess: 0.022
Bad guess: 1.033
```

**What it does:** 0 means that the two are the same. The worse the guess, the bigger the number.

## [example] Worked example: drift in a categorical feature

Device type in training data $p$ = (mobile 0.6, desktop 0.3, tablet 0.1). Last week in production $q$ = (0.75, 0.2, 0.05).

$$\text{KL}(p\|q) = 0.6\ln\frac{0.6}{0.75} + 0.3\ln\frac{0.3}{0.2} + 0.1\ln\frac{0.1}{0.05}$$
$$= 0.6(-0.223) + 0.3(0.405) + 0.1(0.693) = -0.134 + 0.122 + 0.069 = 0.057\text{ nats}$$

PSI $= \text{KL}(p\|q) + \text{KL}(q\|p) \approx 0.057 + 0.052 = 0.109$. A common rule of thumb: PSI < 0.1 stable, 0.1–0.25 moderate shift (investigate), > 0.25 significant shift.

## [python_full] Full program (longer)

```python
import numpy as np

def kl(p, q, eps=1e-12):
    p, q = np.asarray(p, float), np.asarray(q, float)
    mask = p > 0
    return float(np.sum(p[mask] * np.log(p[mask] / (q[mask] + eps))))

p, q = [0.5, 0.5], [0.9, 0.1]
print("KL(p||q) =", round(kl(p, q), 3), " KL(q||p) =", round(kl(q, p), 3))

# Drift check between training and production distributions
train = np.array([0.6, 0.3, 0.1])
prod = np.array([0.75, 0.2, 0.05])
psi = kl(train, prod) + kl(prod, train)
m = (train + prod) / 2
js = 0.5 * kl(train, m) + 0.5 * kl(prod, m)
print(f"KL={kl(train, prod):.4f}  PSI={psi:.4f}  JS={js:.4f}")

# Closed-form Gaussian KL vs a Monte Carlo estimate
def kl_gauss(m1, s1, m2, s2):
    return np.log(s2 / s1) + (s1**2 + (m1 - m2) ** 2) / (2 * s2**2) - 0.5
rng = np.random.default_rng(0)
x = rng.normal(1.0, 0.5, 200_000)
logp = -0.5 * ((x - 1.0) / 0.5) ** 2 - np.log(0.5)
logq = -0.5 * x**2
print("closed form:", round(kl_gauss(1.0, 0.5, 0.0, 1.0), 4), " Monte Carlo:", round(np.mean(logp - logq), 4))

# VAE KL term per latent dimension
mu, logvar = np.array([0.0, 1.0, -0.5]), np.array([0.0, -1.0, 0.5])
print("VAE KL terms:", (0.5 * (mu**2 + np.exp(logvar) - 1 - logvar)).round(4))

# Distillation: student matches teacher's softened distribution
def softmax(z, T=1.0):
    e = np.exp((z - z.max()) / T)
    return e / e.sum()
teacher, student = np.array([4.0, 2.0, 0.5]), np.array([3.0, 2.5, 0.0])
for T in (1, 4):
    print(f"T={T}: teacher {softmax(teacher, T).round(3)}  KL(teacher||student) = {kl(softmax(teacher, T), softmax(student, T)):.4f}")
```

## [mistakes] Common mistakes

- **Treating KL as symmetric** or as a distance metric.
- **Estimating KL from histograms with empty bins**, producing infinity; smooth or use JS/PSI.
- **Mixing up which argument is the reference** in library functions (SciPy's `entropy(p, q)` computes KL(p‖q)).
- **Setting the RLHF KL coefficient without monitoring**: the KL value per step is a key health metric.

## [summary] Key takeaways

- $\text{KL}(p\|q) = H(p, q) - H(p)$: extra bits from using $q$ in place of $p$.
- Non-negative, zero iff equal, asymmetric, can be infinite.
- Forward KL covers all modes; reverse KL seeks one mode.
- Used in VAEs, RLHF/PPO/DPO, distillation, variational inference and drift monitoring (with PSI and JS as symmetric cousins).

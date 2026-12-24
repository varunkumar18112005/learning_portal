---
slug: federated-learning
summary: Federated learning (FL) trains a shared model across many devices or organisations without centralising their raw data. Each client trains locally and only model updates are aggregated. Learn cross-device vs cross-silo FL, the FedAvg algorithm (local epochs, client sampling, weighted averaging), challenges (non-IID data, client drift, stragglers, communication cost, system heterogeneity), algorithmic fixes (FedProx, SCAFFOLD, personalisation), and privacy and security (secure aggregation, differential privacy, poisoning and Byzantine-robust aggregation). Frameworks such as Flower and TensorFlow Federated are also covered. FedAvg is implemented from scratch and compared with centralised training on IID and non-IID clients, with FedProx, robust aggregation against a malicious client, and communication cost.
difficulty: advanced
minutes: 45
prerequisites: [distributed-ml, privacy-preserving-ml]
visualizations: [gradient-descent]
next: ai-system-design
tags: [federated learning, fedavg, fedprox, non-iid, client drift, secure aggregation, differential privacy, byzantine robustness, cross-device, cross-silo, flower, personalization]
practice:
  - q: "Describe one round of FedAvg."
    solution: "The server samples a subset of clients and sends them the current global weights w. Each client runs E local epochs of SGD on its own data starting from w, producing w_k. Clients send w_k (or the update w_k − w). The server computes the new global model as the average of client models weighted by their number of examples, w ← Σ (n_k/n) w_k. Repeat for many rounds."
  - q: "Why does non-IID client data hurt FedAvg, and name two mitigations."
    solution: "When clients' data distributions differ (each phone's user types different words; each hospital has different patients), local training pulls each model towards its own optimum (client drift). Averaging these divergent updates slows convergence and lowers accuracy. Mitigations: fewer local steps or a smaller learning rate; FedProx (a proximal term μ/2‖w − w_global‖² keeps local models near the global one); SCAFFOLD (control variates correct drift); server-side momentum or adaptive optimisers (FedAdam); personalisation (fine-tuned local heads, or clustering clients)."
interview:
  - q: "Design next-word prediction for a mobile keyboard with federated learning."
    a: "Cross-device FL: millions of phones, each holding typing data that must not leave the device. Model: a small on-device LM, quantised for latency. Training rounds run only when devices are idle, charging and on Wi-Fi. The server samples about a thousand eligible devices per round, each training a few local epochs and sending updates protected by secure aggregation (so the server only sees the sum), with user-level differential privacy (clip each update, add noise at the server, track ε). Tolerate dropouts and stragglers by over-sampling and deadline-based aggregation. Handle non-IID data with tuned local steps and server optimisers, and personalise with local fine-tuning or adapters. Evaluate federatedly on held-out devices (aggregate metrics only) plus proxy public data, with staged rollout and A/B tests on keystroke savings. Defend against poisoning with norm bounding and robust aggregation, and monitor update statistics."
quiz:
  - kind: mcq
    prompt: "In federated learning, what leaves the client device?"
    options: ["Raw training data", "Model updates (weights/gradients), ideally protected by secure aggregation and DP", "Nothing ever", "The user's password"]
    answer: 1
    explanation: "Data stays local."
  - kind: mcq
    prompt: "FedAvg weights each client's model by:"
    options: ["Random numbers", "Its number of training examples", "Its battery level", "Alphabetical order"]
    answer: 1
    explanation: "n_k / n."
  - kind: mcq
    prompt: "A coordinate-wise median or trimmed mean aggregator helps against:"
    options: ["Slow networks", "Malicious (Byzantine) clients sending poisoned updates", "Small models", "Overfitting only"]
    answer: 1
    explanation: "Robust aggregation."
---

## [overview] What is federated learning?

```text
          server: global model w_t
        /        |          \
   client 1   client 2 ... client K      (data never leaves clients)
   local SGD  local SGD     local SGD
        \        |          /
   secure aggregation of updates  →  w_{t+1} = Σ (n_k/n) w_k
```

| Setting | Clients | Examples |
|---|---|---|
| **Cross-device** | millions of phones/browsers, unreliable, small data each | keyboards, voice wake words, on-device ranking |
| **Cross-silo** | 2–100 organisations, reliable, large data each | hospitals, banks, factories |

Challenges: non-IID data, client drift, communication cost, stragglers/dropouts, heterogeneous hardware, privacy leakage via updates, poisoning.

Frameworks: **Flower**, TensorFlow Federated, NVIDIA FLARE, FedML, PySyft.

## [why] Why this matters for AI engineers

- Unlocks data that cannot be centralised (privacy laws, competition, bandwidth).
- Used in production (mobile keyboards, healthcare consortia, fraud detection across banks).
- Raises distinctive engineering problems: orchestration, heterogeneity, privacy accounting.

## [intuition] The intuition

Instead of bringing everyone's diaries to one library to learn writing patterns, a tutor visits each home, learns a little from each diary, and brings back only the lesson notes (not the diaries). The tutor merges notes from many homes into a better curriculum and visits again. If homes have very different diaries, their notes conflict — merging needs care.

## [technical] How it works

- **FedAvg**: client sampling fraction C, local epochs E, batch B; weighted averaging.
- **FedProx**: local objective $F_k(w) + \frac{\mu}{2}\|w - w^t\|^2$.
- **SCAFFOLD**: control variates c, c_k correct local gradients by (c − c_k).
- **Server optimisers**: FedAdam/FedYogi treat the averaged update as a pseudo-gradient.
- **Privacy**: secure aggregation (cryptographic masking so the server sees only sums); DP (clip updates to norm S, add N(0, σ²S²) to the sum).
- **Robustness**: norm bounding, coordinate-wise median, trimmed mean, Krum.
- **Communication**: fewer rounds via more local work, update compression (quantisation, sparsification).

```pysnippet
import flwr as fl
class Client(fl.client.NumPyClient):
    def get_parameters(self, config):
        return get_weights(model)
    def fit(self, parameters, config):
        set_weights(model, parameters)
        train(model, local_loader, epochs=config["local_epochs"])
        return get_weights(model), len(local_loader.dataset), {}
    def evaluate(self, parameters, config):
        set_weights(model, parameters)
        loss, acc = test(model, val_loader)
        return loss, len(val_loader.dataset), {"acc": acc}
strategy = fl.server.strategy.FedAvg(fraction_fit=0.1, min_available_clients=50)    # or FedProx, FedAdam, DP wrappers
```

## [simple] A simple program to start with

Phones learn on their own data. Only the result is sent, never the data.

```python
phones = {
    "phone A": [10, 12, 14],
    "phone B": [20, 22],
}

def learn(private_data):
    return sum(private_data) / len(private_data), len(private_data)

total = 0
people = 0
for name, data in phones.items():
    result, size = learn(data)
    print(name, "sends only", result)
    total = total + result * size
    people = people + size

print("Shared model:", total / people)
```

```output
phone A sends only 12.0
phone B sends only 21.0
Shared model: 15.6
```

**What it does:** The server sees 12.0 and 21.0, but not the private numbers. A phone with more data counts more in the final average.

## [example] Worked example: weighted averaging

Client A (800 examples) has weight 0.4; client B (200 examples) has weight 0.9 for the same parameter. FedAvg → (800·0.4 + 200·0.9)/1000 = (320 + 180)/1000 = **0.50**.

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.datasets import load_digits

rng = np.random.default_rng(0)
X, y = load_digits(return_X_y=True)
X = np.c_[X / 16, np.ones(len(X))]
idx = rng.permutation(len(y))
te = idx[:400]
pool = idx[400:]
def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)
def local_train(W, Xk, yk, epochs=3, lr=0.5, mu=0.0, W_global=None):
    W = W.copy()
    Y = np.eye(10)[yk]
    for _ in range(epochs):
        for b in np.array_split(rng.permutation(len(yk)), max(1, len(yk) // 32)):
            G = Xk[b].T @ (softmax(Xk[b] @ W) - Y[b]) / len(b)
            if mu:
                G += mu * (W - W_global)                              # FedProx proximal term
            W -= lr * G
    return W
acc = lambda W: float(np.mean((X[te] @ W).argmax(1) == y[te]))

def make_clients(non_iid, k=20):
    if not non_iid:
        return np.array_split(rng.permutation(pool), k)
    by_class = {c: list(rng.permutation(pool[y[pool] == c])) for c in range(10)}
    clients = []
    for i in range(k):                                                   # each client holds mostly 2 digit classes
        cs = [(2 * i) % 10, (2 * i + 1) % 10]
        take = []
        for c in cs:
            take += by_class[c][:int(len(by_class[c]) / 4)]
            by_class[c] = by_class[c][int(len(by_class[c]) / 4):]
        clients.append(np.array(take))
    return [c for c in clients if len(c)]

def fedavg(clients, rounds=30, frac=0.5, mu=0.0, attackers=0, aggregator="mean"):
    W = np.zeros((65, 10))
    for _ in range(rounds):
        chosen = rng.choice(len(clients), max(1, int(frac * len(clients))), replace=False)
        updates, sizes = [], []
        for j, k in enumerate(chosen):
            Wk = local_train(W, X[clients[k]], y[clients[k]], mu=mu, W_global=W)
            if j < attackers:
                Wk = W - 10 * (Wk - W)                     # malicious client sends a scaled, flipped update
            updates.append(Wk)
            sizes.append(len(clients[k]))
        U = np.array(updates)
        W = (np.tensordot(np.array(sizes) / sum(sizes), U, 1) if aggregator == "mean" else np.median(U, axis=0))
    return W

# Centralised baseline: same total compute on pooled data
W_central = local_train(np.zeros((65, 10)), X[pool], y[pool], epochs=10)
print(f"centralised training accuracy: {acc(W_central):.3f}")
iid, non = make_clients(False), make_clients(True)
print(f"FedAvg, IID clients            : {acc(fedavg(iid)):.3f}")
print(f"FedAvg, non-IID (2 classes each): {acc(fedavg(non)):.3f}")
print(f"FedProx mu=0.1, non-IID         : {acc(fedavg(non, mu=0.1)):.3f}")
print("non-IID clients cost ~5 points. FedProx did not help at this setting - its gains show with many local steps and")
print("heterogeneous clients, so mu must be tuned like any hyperparameter")
print(f"FedAvg with 1 malicious client per round (mean)  : {acc(fedavg(iid, attackers=1)):.3f}")
print(f"same attack, coordinate-wise median aggregation  : {acc(fedavg(iid, attackers=1, aggregator='median')):.3f}")

# Communication cost
params = 65 * 10
bytes_per_round = params * 4 * 10                       # 10 clients upload float32 weights
print(f"\ncommunication: {bytes_per_round:,} bytes uplink per round; a 100M-param model with 1000 clients: "
      f"{100e6 * 4 * 1000 / 1e12:.1f} TB per round (-> compression, fewer rounds)")
print(f"worked example: {(800 * 0.4 + 200 * 0.9) / 1000:.2f}")
```

## [mistakes] Common mistakes

- **Assuming FL is private by itself** — updates can leak data without secure aggregation/DP.
- **Ignoring non-IID effects** when tuning local epochs and learning rates.
- **Plain averaging with untrusted clients** (poisoning, backdoors).
- **Evaluating only on centralised proxy data**, not on client distributions.
- **Underestimating systems work**: device eligibility, dropouts, versioning, monitoring.

## [summary] Key takeaways

- FL trains a shared model by aggregating locally trained updates; raw data stays on clients.
- FedAvg works well on IID data; non-IID data causes client drift (mitigate with FedProx, SCAFFOLD, server optimisers, personalisation).
- Combine with secure aggregation, differential privacy and robust aggregation.
- Communication, heterogeneity and orchestration are first-class engineering concerns.

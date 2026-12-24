---
slug: reinforcement-learning
summary: Reinforcement learning trains an agent to choose actions that maximise long-term reward through trial and error. Learn the agent–environment loop, MDPs, returns and discounting, value functions and the Bellman equation, Q-learning, policy gradients, exploration, bandits — and how RL from human feedback aligns LLMs.
difficulty: intermediate
minutes: 50
prerequisites: [ml-types, expectation-variance]
visualizations: [agent-workflow]
next: train-val-test
tags: [reinforcement learning, mdp, q-learning, policy gradient, bellman equation, exploration, multi-armed bandit, rlhf, ppo]
practice:
  - q: "With discount γ = 0.9, compute the return for rewards 0, 0, 10 received at steps 1, 2, 3."
    solution: "G = 0 + 0.9·0 + 0.9²·10 = 0.81·10 = 8.1."
  - q: "Perform one Q-learning update: Q(s,a) = 2, reward r = 1, max_a' Q(s',a') = 5, α = 0.5, γ = 0.9."
    solution: "Target = r + γ·max Q(s',·) = 1 + 0.9·5 = 5.5. TD error = 5.5 − 2 = 3.5. New Q = 2 + 0.5·3.5 = 3.75."
  - q: "Why does an epsilon-greedy agent need exploration, and what happens with ε = 0 from the start?"
    solution: "Without exploration, the agent always picks the action that currently looks best; early, noisy estimates may make a suboptimal action look best and the agent never tries the others enough to discover their true value (it gets stuck). Exploration (random actions with probability ε, optimism, UCB, Thompson sampling) gathers information. Typically ε decays over time."
interview:
  - q: "How does RL differ from supervised learning?"
    a: "Supervised learning gets the correct answer for each input; RL gets only a scalar reward, often delayed, for actions it chose. The agent's actions affect which data it sees next (non-i.i.d., feedback loops), so it must balance exploration and exploitation and solve credit assignment — which earlier actions caused later rewards. The objective is long-term cumulative reward, not per-example accuracy."
  - q: "Explain RLHF for language models."
    a: "After supervised fine-tuning, humans compare pairs of model responses to the same prompt and choose the better one. A reward model is trained on these preferences (Bradley–Terry style) to score responses. The language model (policy) is then optimised with RL, typically PPO, to maximise the reward model's score while a KL penalty keeps it close to the reference model so it doesn't exploit reward-model flaws or drift into gibberish. Variants: DPO optimises the policy directly from preferences without an explicit RL loop; RLAIF uses AI-generated feedback; RL with verifiable rewards uses checkers (unit tests, math answers) for reasoning training."
quiz:
  - kind: mcq
    prompt: "In RL, a policy is:"
    options: ["The reward function", "A mapping from states to actions (or action probabilities)", "The environment", "The discount factor"]
    answer: 1
    explanation: "π(a|s)."
  - kind: numeric
    prompt: "Rewards 1, 1, 1 at steps 1–3 with γ = 0.5. What is the return from step 1?"
    answer: 1.75
    tolerance: 0.001
    explanation: "1 + 0.5 + 0.25."
  - kind: mcq
    prompt: "The discount factor γ close to 0 makes the agent:"
    options: ["Far-sighted", "Short-sighted, valuing immediate rewards", "Explore more", "Ignore rewards"]
    answer: 1
    explanation: "Future rewards are multiplied by γ^k."
  - kind: mcq
    prompt: "Q-learning is called off-policy because:"
    options: ["It needs no policy", "It learns the value of the greedy policy while following an exploratory policy", "It only works offline", "It uses policy gradients"]
    answer: 1
    explanation: "The update uses max over next actions, not the action actually taken."
  - kind: mcq
    prompt: "Multi-armed bandits are RL problems where:"
    options: ["Actions don't affect future states (single-step decisions)", "There are no rewards", "States are images", "Learning is supervised"]
    answer: 0
    explanation: "Common for A/B-style optimisation and recommendations."
---

## [overview] What is reinforcement learning?

**Reinforcement learning (RL)** trains an **agent** to make sequences of decisions by interacting with an **environment**: at each step it observes a **state**, takes an **action**, and receives a **reward** and the next state. The goal is a **policy** that maximises cumulative reward over time.

```text
        action a_t
 Agent ───────────► Environment
   ▲                    │
   └── state s_{t+1}, reward r_{t+1}
```

Applications: games (Atari, Go, StarCraft), robotics and control, recommendation and ad allocation (bandits), resource management (data-centre cooling), trading research, chip placement, and **aligning LLMs** (RLHF, RL from verifiable rewards for reasoning).

## [why] Why this matters for AI engineers

- **LLM post-training** relies on RL ideas: reward models, PPO, DPO, KL penalties, reward hacking.
- **Bandits** are a practical, widely used RL tool for personalisation, A/B optimisation and prompt/model routing.
- **Agents** that plan and act with tools are framed in RL terms (states, actions, rewards, trajectories), and evaluated with similar thinking.
- Understanding exploration, delayed credit and feedback loops helps design any system whose outputs influence its future data (recommenders).

## [intuition] The intuition

Training a dog: you can't explain the rules, but you reward good behaviour. The dog tries things, notices what earns treats, and gradually prefers those actions. Two difficulties: the treat may come long after the important action (credit assignment), and if the dog always repeats its current favourite trick it never discovers better ones (exploration vs exploitation).

## [technical] How it works

### Markov decision process (MDP)

An MDP is $(\mathcal{S}, \mathcal{A}, P, R, \gamma)$: states, actions, transition probabilities $P(s'|s,a)$, rewards $R(s,a)$, and discount $\gamma \in [0, 1)$. The Markov property: the future depends only on the current state and action.

### Return and value functions

**Return** from time $t$: $G_t = r_{t+1} + \gamma r_{t+2} + \gamma^2 r_{t+3} + \dots$

- **State value**: $V^\pi(s) = \mathbb{E}_\pi[G_t \mid s_t = s]$.
- **Action value**: $Q^\pi(s, a) = \mathbb{E}_\pi[G_t \mid s_t = s, a_t = a]$.

**Bellman optimality equation**:

$$Q^*(s, a) = \mathbb{E}\big[r + \gamma \max_{a'} Q^*(s', a')\big]$$

The optimal policy acts greedily: $\pi^*(s) = \arg\max_a Q^*(s, a)$.

### Families of methods

| Family | Idea | Examples |
|---|---|---|
| Dynamic programming | known model: iterate Bellman equations | value iteration, policy iteration |
| Value-based (model-free) | learn $Q$ from experience | Q-learning, SARSA, DQN |
| Policy-based | directly optimise policy parameters $\theta$ | REINFORCE, PPO |
| Actor–critic | policy (actor) + value estimate (critic) | A2C, SAC, PPO |
| Model-based | learn the environment model, plan | MuZero, Dreamer |

### Q-learning (tabular)

$$Q(s,a) \leftarrow Q(s,a) + \alpha\big[r + \gamma \max_{a'} Q(s',a') - Q(s,a)\big]$$

The bracket is the **temporal-difference (TD) error**. With deep networks approximating $Q$ (DQN), add experience replay and target networks for stability.

### Policy gradients

Maximise $J(\theta) = \mathbb{E}_{\pi_\theta}[G]$ using

$$\nabla_\theta J = \mathbb{E}\big[\nabla_\theta \log \pi_\theta(a|s)\, A(s,a)\big]$$

where the advantage $A$ measures how much better an action was than average. **PPO** clips policy updates so each step stays close to the previous policy — stable and widely used, including for LLMs.

### Exploration vs exploitation

ε-greedy (random action with probability ε), softmax/Boltzmann, optimism, UCB (upper confidence bounds), Thompson sampling (sample from posterior beliefs).

### Multi-armed bandits

Single-step RL: choose among arms, observe rewards, no state transitions. Contextual bandits use features (user, context). Used for recommendations, ad selection, dynamic pricing, choosing prompts or models.

### RL for language models

- **RLHF**: preference data → reward model → PPO fine-tuning with a KL penalty to the reference model.
- **DPO** and related methods: optimise directly on preference pairs, no separate RL loop.
- **RL with verifiable rewards**: reward = tests pass / answer correct; used to train reasoning.
- Failure mode: **reward hacking** — the policy exploits flaws in the reward (verbosity, sycophancy).

### Practical challenges

Sample inefficiency, reward design (and hacking), instability, sim-to-real gaps, safety during exploration, offline RL from logged data with distribution shift, evaluation via simulation or careful online experiments.

## [simple] A simple program to start with

Reinforcement learning means trying things, getting rewards, and choosing what worked best.

```python
import random
random.seed(1)

chance_to_win = {"red": 0.2, "blue": 0.8}     # the player does not know this
wins = {"red": 0, "blue": 0}
tries = {"red": 0, "blue": 0}

for game in range(200):
    button = random.choice(["red", "blue"])
    tries[button] += 1
    if random.random() < chance_to_win[button]:
        wins[button] += 1

for button in wins:
    print(button, "wins", round(wins[button] / tries[button] * 100), "% of the time")
print("Best button:", max(wins, key=lambda b: wins[b] / tries[b]))
```

```output
red wins 24 % of the time
blue wins 83 % of the time
Best button: blue
```

**What it does:** Nobody told the player which button is good. It tried both, counted the rewards and learned that blue is better.

## [example] Worked example: Q-learning on a corridor

A 5-cell corridor; the agent starts in cell 0; actions: left/right; reaching cell 4 gives reward +10 and ends the episode; each step costs −1. With γ = 0.9, α = 0.5:

- Early episodes wander randomly (exploration); when the agent first reaches cell 4 from cell 3, $Q(3, \text{right}) \leftarrow 0 + 0.5(10 - 0) = 5$.
- In later episodes, the value propagates backwards: $Q(2, \text{right}) \leftarrow 0 + 0.5(-1 + 0.9 \cdot 5 - 0) = 1.75$, and so on.
- Converged values: $Q(3,\text{right}) = 10$, $Q(2,\text{right}) = -1 + 0.9 \cdot 10 = 8$, $Q(1,\text{right}) = 6.2$, $Q(0,\text{right}) = 4.58$. The greedy policy goes right in every cell.

## [python_full] Full program (longer)

```python
import numpy as np

rng = np.random.default_rng(0)

# Return with discounting
def discounted_return(rewards, gamma):
    return sum(r * gamma ** k for k, r in enumerate(rewards))
print("return [0,0,10], γ=0.9:", round(discounted_return([0, 0, 10], 0.9), 3))

# Tabular Q-learning on a corridor: cells 0..4, goal at 4 (+10), each step -1
N, GOAL, ACTIONS = 5, 4, [-1, +1]          # left, right
def step(s, a):
    s2 = min(max(s + ACTIONS[a], 0), N - 1)
    return (s2, 10.0, True) if s2 == GOAL else (s2, -1.0, False)

Q = np.zeros((N, 2))
alpha, gamma = 0.5, 0.9
for episode in range(300):
    eps = max(0.05, 1.0 - episode / 150)   # decaying exploration
    s, done = 0, False
    while not done:
        a = rng.integers(2) if rng.random() < eps else int(np.argmax(Q[s]))
        s2, r, done = step(s, a)
        target = r if done else r + gamma * np.max(Q[s2])
        Q[s, a] += alpha * (target - Q[s, a])                    # TD update
        s = s2
print("\nQ-values (left, right) per cell:\n", Q.round(2))
print("greedy policy:", ["→" if np.argmax(Q[s]) == 1 else "←" for s in range(N - 1)])
print("theory Q(s, right) for cells 0-3: [4.58, 6.2, 8.0, 10.0]")

# Value iteration with the known model gives the same answer
V = np.zeros(N)
for _ in range(100):
    V_new = V.copy()
    for s in range(N - 1):
        V_new[s] = max((r if d else r + gamma * V[s2]) for s2, r, d in (step(s, a) for a in range(2)))
    V = V_new
print("value iteration V:", V.round(2))

# Multi-armed bandit: epsilon-greedy vs Thompson sampling
true_p = np.array([0.04, 0.05, 0.07, 0.065])
def run(strategy, T=20_000):
    wins, pulls, reward = np.ones(4), np.ones(4), 0       # Beta(1,1) priors / counts
    for t in range(T):
        if strategy == "eps":
            a = rng.integers(4) if rng.random() < 0.1 else int(np.argmax(wins / pulls))
        else:
            a = int(np.argmax(rng.beta(wins, pulls - wins + 1)))
        r = rng.random() < true_p[a]
        wins[a] += r
        pulls[a] += 1
        reward += r
    return reward / T, (pulls - 1).astype(int)
for name in ["eps", "thompson"]:
    rate, pulls = run(name)
    print(f"{name:9s} reward rate {rate:.4f} (best arm {true_p.max()}) pulls per arm {pulls}")

# RLHF in miniature: a reward model from preferences (Bradley-Terry) then a KL-regularised policy
features = np.array([[0.9, 0.1], [0.4, 0.2], [0.8, 0.9], [0.2, 0.1]])   # [helpfulness, verbosity] per response
prefs = [(0, 1), (0, 3), (2, 1), (0, 2)]                                  # (winner, loser) human comparisons
w = np.zeros(2)
for _ in range(2000):
    grad = sum((1 - 1 / (1 + np.exp(-(features[i] - features[j]) @ w))) * (features[i] - features[j]) for i, j in prefs)
    w += 0.1 * grad
reward = features @ w
ref = np.full(4, 0.25)                                  # reference policy: uniform over 4 responses
for beta in [0.1, 1.0, 10.0]:
    policy = ref * np.exp(reward / beta)
    policy /= policy.sum()        # optimum of E[r] - beta*KL(pi||ref)
    print(f"beta={beta:5}: policy {policy.round(3)}")
print("reward model weights [helpfulness, verbosity]:", w.round(2))
```

## [mistakes] Common mistakes

- **Using RL when supervised learning or a bandit is enough.**
- **Poorly designed rewards** that agents exploit (reward hacking) — e.g. maximising clicks with clickbait.
- **No exploration**, or exploration that's unsafe in production.
- **Evaluating on the training environment only**; policies may fail under small changes.
- **Ignoring feedback loops** in recommenders: the policy changes future training data.
- **Too-large policy updates** destabilising training (PPO clipping exists for this reason).

## [summary] Key takeaways

- RL learns policies from rewards through interaction; the goal is maximum discounted cumulative return.
- MDPs, value functions and the Bellman equation underpin value-based methods like Q-learning; policy gradients and PPO optimise policies directly.
- Exploration vs exploitation and credit assignment are the central challenges; bandits are the practical single-step case.
- RLHF (reward models + PPO with KL penalty) and preference optimisation (DPO) align modern LLMs.

---
slug: open-source-llms
summary: Open-weight LLMs (Llama, Qwen, Mistral, Gemma, DeepSeek, Phi, OLMo and others) can be downloaded, inspected, fine-tuned and self-hosted. Learn the difference between open weights and open source, licences and acceptable-use terms, model families and sizes, how to read model cards, choosing base versus instruct, formats (safetensors, GGUF), hardware sizing, and the economics of self-hosting versus APIs. A model shortlister and a cost break-even calculator are built in code.
difficulty: intermediate
minutes: 40
prerequisites: [genai-fundamentals, quantization]
visualizations: []
next: hugging-face
tags: [open source llms, open weights, llama, qwen, mistral, gemma, deepseek, licenses, model cards, self-hosting, gguf, model selection]
practice:
  - q: "What's the difference between 'open weights' and 'open source' for LLMs?"
    solution: "Open weights means the trained parameters are downloadable, often under a custom licence with use restrictions (user-count thresholds, acceptable-use policies, naming requirements). Fully open source, in the OSI sense, also releases training code, data or a detailed data recipe, and allows unrestricted use. OLMo and Pythia are examples. Many popular models are open-weight but not fully open source, so always read the licence."
  - q: "Your company must keep all data on-premises and handles 2 million requests per day. Why might an open-weight model be preferred, and what would you check before choosing one?"
    solution: "It can be self-hosted, so data never leaves your infrastructure, and at high, steady volume self-hosting can be cheaper. You also get control over versions and fine-tuning. Check: licence terms for commercial use and scale; quality on your own eval set; size and context length versus your hardware; language and domain coverage; safety behaviour; support in serving engines (vLLM, TGI); quantised variants; and the maintenance burden (updates, security, MLOps staff)."
interview:
  - q: "When would you choose an open-weight model over a frontier API model?"
    a: "Choose open weights when data residency, privacy or air-gapped deployment rules out external APIs; when high, steady volume makes self-hosting cheaper per token; when you need deep customisation (full fine-tuning, distillation, custom decoding, logit access); when latency or edge constraints require on-device models; or when you want version stability and independence from a vendor. Choose APIs when you need the highest capability (frontier reasoning, long context, multimodality), have spiky or low volume, want minimal ops burden, or need fast iteration. Many teams use a hybrid: route easy or high-volume tasks to a fine-tuned small open model and hard ones to a frontier API, evaluated on the same eval set."
quiz:
  - kind: mcq
    prompt: "GGUF is a model format mainly for:"
    options: ["Training on TPUs", "llama.cpp / CPU and Apple Silicon local inference", "Image models only", "Datasets"]
    answer: 1
    explanation: "Quantised single-file models."
  - kind: mcq
    prompt: "Before deploying an open-weight model commercially you must check:"
    options: ["Only its benchmark score", "Its licence and acceptable-use terms", "Its file name", "Nothing"]
    answer: 1
    explanation: "Licences vary widely."
  - kind: mcq
    prompt: "An 'instruct' checkpoint differs from a 'base' checkpoint by:"
    options: ["Having more parameters", "Being post-trained to follow instructions/chat", "Being quantised", "Having no tokenizer"]
    answer: 1
    explanation: "SFT + preference tuning."
---

## [overview] What are open-source / open-weight LLMs?

Models whose weights you can download and run yourself.

| Family (examples) | Notes |
|---|---|
| Llama (Meta) | widely supported; custom community licence |
| Qwen (Alibaba) | many sizes, strong multilingual and coding; mostly Apache-2.0 |
| Mistral / Mixtral | efficient dense and MoE models; mix of Apache-2.0 and research licences |
| Gemma (Google) | small/medium models, Gemma terms |
| DeepSeek | large MoE and reasoning models, permissive licences |
| Phi (Microsoft) | small models, MIT |
| OLMo, Pythia (AI2, EleutherAI) | fully open: data, code, checkpoints |
| Embedding/reranker models | BGE, E5, GTE, Nomic, Jina |

Variants: **base** vs **instruct/chat** vs **reasoning**; sizes from ~0.5B (on-device) to hundreds of billions (MoE); quantised releases (AWQ, GPTQ, GGUF).

## [why] Why this matters for AI engineers

- Open models enable **privacy, on-prem deployment, customisation, cost control and vendor independence**.
- The ecosystem moves fast; engineers must **evaluate and select** models quickly and safely.
- Small fine-tuned open models often **match large APIs on narrow tasks** at a fraction of the cost.

## [intuition] The intuition

API models are like renting a fully serviced car: powerful and convenient, but you can't open the hood or keep it in your garage. Open-weight models are cars you own: you can modify them, park them anywhere and drive as much as you like — but you pay for fuel, insurance and maintenance yourself.

## [technical] How it works

### Reading a model card

Architecture and size, context length, training data summary and cutoff, intended use, chat template, benchmark results (and how measured), safety evaluations, licence, known limitations, recommended sampling settings, hardware requirements.

### Formats and runtimes

- **safetensors** (Hugging Face standard, safe to load), sharded checkpoints.
- **GGUF** for llama.cpp/Ollama/LM Studio — quantised single files.
- **AWQ/GPTQ/FP8** checkpoints for vLLM/TGI/SGLang.

### Selection process

1. Hard constraints: licence, languages, context, hardware/latency budget, modality.
2. Shortlist 3–5 candidates (leaderboards are only a starting point).
3. Evaluate on **your** eval set (quality, safety, format adherence).
4. Measure throughput/latency on target hardware with realistic traffic.
5. Compute total cost of ownership vs API.

```pysnippet
# Run locally
#   ollama run qwen2.5:7b
#   llama-cli -m Qwen2.5-7B-Instruct-Q4_K_M.gguf -p "Explain RAG in two sentences"
from transformers import pipeline
chat = pipeline("text-generation", model="Qwen/Qwen2.5-1.5B-Instruct", device_map="auto")
print(chat([{"role": "user", "content": "Explain RAG in two sentences."}], max_new_tokens=100)[0]["generated_text"][-1])
```

## [simple] A simple program to start with

Should you pay for each request, or run your own model? Calculate it.

```python
api_price = 0.002            # for one request
own_server = 500             # for one month

for requests in [50000, 1000000]:
    api_cost = requests * api_price
    cheaper = "the API" if api_cost < own_server else "your own server"
    print(requests, "requests: API costs", api_cost, "-> cheaper:", cheaper)
```

```output
50000 requests: API costs 100.0 -> cheaper: the API
1000000 requests: API costs 2000.0 -> cheaper: your own server
```

**What it does:** With few requests, the API is cheaper. With very many requests, your own server wins. (These prices are examples; check the real ones.)

## [example] Worked example: API vs self-hosting break-even

Traffic: 2M requests/day × 1,500 tokens = 3B tokens/day. API at an illustrative blended $0.50 per million tokens → $1,500/day. Self-hosting a small model: 4 GPUs at $2.50/hour = $240/day + ops overhead $300/day = $540/day, if those GPUs can serve 3B tokens/day (≈ 35k tokens/s total — plausible for a small model with good batching). Self-hosting wins at this volume; at 50M tokens/day the API costs $25/day and self-hosting can't compete.

## [python_full] Full program (longer)

```python
import pandas as pd

# 1) Shortlisting candidates against hard constraints (illustrative catalogue, not official numbers)
catalogue = pd.DataFrame([
    {"model": "small-instruct-3B",  "params_b": 3,   "context_k": 32,  "licence": "apache-2.0", "languages": 29, "my_eval": 0.71},
    {"model": "mid-instruct-8B",    "params_b": 8,   "context_k": 128, "licence": "custom",     "languages": 8,  "my_eval": 0.79},
    {"model": "mid-instruct-14B",   "params_b": 14,  "context_k": 128, "licence": "apache-2.0", "languages": 29, "my_eval": 0.83},
    {"model": "moe-instruct-47B",   "params_b": 47,  "context_k": 32,  "licence": "apache-2.0", "languages": 5,  "my_eval": 0.84},
    {"model": "large-instruct-70B", "params_b": 70,  "context_k": 128, "licence": "custom",     "languages": 8,  "my_eval": 0.88},
])
gpu_memory_gb, bits = 48, 4
catalogue["weights_gb"] = catalogue.params_b * bits / 8 * 1.1                       # +10% for scales/overhead
catalogue["fits"] = catalogue.weights_gb < gpu_memory_gb * 0.7                      # leave 30% for KV cache
allowed = catalogue[(catalogue.licence == "apache-2.0") & catalogue.fits & (catalogue.context_k >= 32) & (catalogue.languages >= 10)]
print(catalogue[["model", "weights_gb", "fits", "licence", "my_eval"]].round({"weights_gb": 1}).to_string(index=False))
print("\nshortlist (Apache-2.0, fits one 48 GB GPU in 4-bit, >=10 languages):")
print(allowed.sort_values("my_eval", ascending=False)[["model", "my_eval"]].to_string(index=False))

# 2) API vs self-hosting break-even
def daily_costs(tokens_per_day, api_per_million=0.50, gpus=4, gpu_hour=2.50, ops_per_day=300, gpu_tokens_per_s=9000):
    api = tokens_per_day / 1e6 * api_per_million
    needed_gpus = max(gpus, int(-(-tokens_per_day // (gpu_tokens_per_s * 86400))))
    self_host = needed_gpus * gpu_hour * 24 + ops_per_day
    return api, self_host, needed_gpus
print(f"\n{'tokens/day':>14s} {'API $/day':>10s} {'self-host $/day':>16s} {'GPUs':>5s}  cheaper")
for tpd in [50e6, 500e6, 1e9, 3e9, 10e9]:
    api, sh, g = daily_costs(tpd)
    print(f"{tpd:14,.0f} {api:10,.0f} {sh:16,.0f} {g:5d}  {'self-host' if sh < api else 'API'}")
```

## [mistakes] Common mistakes

- **Ignoring licences** (user thresholds, field-of-use restrictions, attribution).
- **Choosing by leaderboard rank** instead of your own evals and hardware tests.
- **Using a base model for chat** or the wrong chat template.
- **Underestimating ops costs** of self-hosting (on-call, upgrades, security patches, GPU availability).
- **Loading untrusted pickle checkpoints** — prefer safetensors from trusted publishers.
- **Comparing quantised local models to full-precision API models** without noting the difference.

## [summary] Key takeaways

- Open-weight models give control, privacy and cost advantages; "open source" in the full sense is rarer.
- Read model cards and licences; choose base vs instruct appropriately; use safe formats.
- Select with hard constraints → shortlist → your evals → hardware benchmarks → TCO.
- Self-hosting pays off at high, steady volume or strict data requirements; hybrids are common.

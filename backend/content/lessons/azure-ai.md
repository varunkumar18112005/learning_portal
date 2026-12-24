---
slug: azure-ai
summary: A practical map of Microsoft Azure for AI engineers. It covers Azure AI Foundry (the model catalogue and deployments, including Azure OpenAI and other providers' models, agents, evaluation and content safety), Azure AI Search for retrieval and RAG, Azure Machine Learning (workspaces, compute, jobs, pipelines, registries, managed online and batch endpoints), Azure AI services (Document Intelligence, Speech, Vision, Language), compute options (AKS, Container Apps, Functions, ND/NC GPU VMs), and enterprise controls (Entra ID and managed identities, private endpoints, Key Vault, quotas measured in tokens per minute). Token-quota capacity planning and a hybrid-search score fusion like AI Search's are implemented.
difficulty: intermediate
minutes: 40
prerequisites: [cloud-deployment]
visualizations: []
next: gcp-ai
tags: [azure, azure ai foundry, azure openai, azure ai search, azure machine learning, managed online endpoints, document intelligence, managed identity, private endpoints, content safety, tpm quota]
practice:
  - q: "Why do enterprises often prefer managed identities over API keys for calling Azure OpenAI or Azure AI Search?"
    solution: "A managed identity gives the app (App Service, Container Apps, AKS workload identity, Functions) an Entra ID identity whose tokens are issued and rotated automatically, so no keys sit in config or code. Access is granted with RBAC roles (e.g. 'Cognitive Services OpenAI User', 'Search Index Data Reader'), scoped per resource, auditable, and revocable centrally. Keys can be disabled entirely (local auth off)."
  - q: "Your deployment has a quota of 300K tokens per minute. Each request uses ~2,500 tokens (prompt + completion). What is the theoretical max requests per minute, and why might you hit 429s earlier?"
    solution: "300,000 / 2,500 = 120 requests/min. You can hit 429 (rate-limited) earlier because limits are also enforced on requests per minute and evaluated over short windows (bursts within a minute), max_tokens reservations count against the quota even if not fully used, and traffic is uneven. Mitigate with retries with backoff, smoothing or queueing, provisioned throughput, or spreading load across deployments and regions."
interview:
  - q: "Design an enterprise document Q&A solution on Azure."
    a: "Ingest documents from SharePoint or Blob Storage, using Document Intelligence's layout model for PDFs, scans and tables. Chunk by structure and embed with an Azure OpenAI embedding deployment. Index into Azure AI Search with vector and keyword fields, a semantic ranker, and security-trimming fields (group IDs from Entra ID) so users only retrieve what they're allowed to see. The app runs on Container Apps or App Service with a managed identity, calls AI Search (hybrid search + semantic reranking) and a chat model deployment in Foundry with grounded prompts and citations, and applies Azure AI Content Safety and prompt shields. Network: private endpoints for OpenAI, Search and Storage inside a VNet; Key Vault for any secrets; Entra ID auth for users. Observability with Application Insights and Foundry tracing, plus offline evaluations (groundedness and relevance) in Foundry. Manage quota (TPM) per deployment, using provisioned throughput for steady load and multiple regions for resilience. Deploy with Bicep or Terraform and CI/CD from GitHub Actions or Azure DevOps."
quiz:
  - kind: mcq
    prompt: "Azure AI Search is mainly used for:"
    options: ["Training models", "Indexing and retrieving content with keyword, vector, hybrid and semantic ranking", "Hosting containers", "Speech synthesis"]
    answer: 1
    explanation: "Retrieval layer for RAG."
  - kind: mcq
    prompt: "Azure OpenAI rate limits are commonly expressed as:"
    options: ["GB per day", "Tokens per minute (TPM) and requests per minute (RPM) per deployment", "CPU cores", "Number of users"]
    answer: 1
    explanation: "Plan capacity in tokens."
  - kind: mcq
    prompt: "Azure ML managed online endpoints provide:"
    options: ["Only batch scoring", "Managed real-time model serving with autoscaling, blue/green traffic splits and monitoring", "Data labelling", "A database"]
    answer: 1
    explanation: "Deployments under an endpoint with traffic %."
---

## [overview] Azure for AI engineers

| Need | Services |
|---|---|
| Foundation models & agents | **Azure AI Foundry**: model catalogue (Azure OpenAI models, plus models from other providers), deployments (standard, global, provisioned throughput), Agent Service, prompt flow, evaluations, tracing |
| Safety | Azure AI Content Safety (harm categories, prompt shields, groundedness detection) |
| Retrieval | **Azure AI Search** (vector, hybrid BM25 + vector with RRF, semantic ranker, integrated vectorisation, security trimming) |
| Custom ML | **Azure Machine Learning**: workspaces, compute clusters, jobs, pipelines, MLflow tracking, registries, managed online & batch endpoints, responsible AI dashboard |
| Prebuilt AI | Document Intelligence (OCR, layout, invoices), Speech, Vision, Language, Translator |
| Compute | AKS, Container Apps, App Service, Functions, ND/NC GPU VMs |
| Data | Blob/ADLS Gen2, Fabric/OneLake, Cosmos DB (vector search), PostgreSQL pgvector |
| Security & ops | Entra ID, managed identities, RBAC, private endpoints, Key Vault, Azure Monitor/Application Insights, Bicep/Terraform |

## [why] Why this matters for AI engineers

- Many enterprises (Microsoft 365 shops) standardise on Azure, with Azure OpenAI as their primary LLM access.
- Quotas, identity and networking requirements shape architectures more than model choice does.
- AI Search + Foundry is a common enterprise RAG stack.

## [intuition] The intuition

Azure AI is like a corporate campus: Foundry is the lab where you pick and test models, AI Search is the library with a very good librarian, Azure ML is the workshop for building your own models, and Entra ID is the badge system — nothing opens without the right badge.

## [technical] How it works

```pysnippet
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from openai import AzureOpenAI
token_provider = get_bearer_token_provider(DefaultAzureCredential(), "https://cognitiveservices.azure.com/.default")
client = AzureOpenAI(azure_endpoint="https://my-resource.openai.azure.com", azure_ad_token_provider=token_provider,
                     api_version="2024-10-21")                       # keyless: managed identity / developer login
resp = client.chat.completions.create(model="my-gpt-deployment", messages=[{"role": "user", "content": "Hello"}])

from azure.search.documents import SearchClient
from azure.search.documents.models import VectorizedQuery
search = SearchClient("https://my-search.search.windows.net", "policies", DefaultAzureCredential())
results = search.search(search_text="parental leave", vector_queries=[VectorizedQuery(vector=qvec, k_nearest_neighbors=50, fields="contentVector")],
                        query_type="semantic", semantic_configuration_name="default", filter="group_ids/any(g: search.in(g, 'hr,all'))", top=5)

# Azure ML managed online endpoint with blue/green traffic
# az ml online-endpoint create -f endpoint.yml ; az ml online-deployment create -f blue.yml --all-traffic
# az ml online-endpoint update -n churn --traffic "blue=90 green=10"
```

## [simple] A simple program to start with

On Azure, a workspace holds your data, your models and your endpoints. Here is the idea without an account.

```python
workspace = {"data": {}, "models": {}, "endpoints": {}}

workspace["data"]["prices"] = [100, 200, 300]
workspace["models"]["average:1"] = sum(workspace["data"]["prices"]) / 3
workspace["endpoints"]["price-api"] = "average:1"

model_name = workspace["endpoints"]["price-api"]
print("The endpoint uses:", model_name)
print("Answer:", workspace["models"][model_name])
```

```output
The endpoint uses: average:1
Answer: 200.0
```

**What it does:** `average:1` is a name with a version number. The endpoint points to one version, so you can change to a new one later. This program only imitates Azure.

## [example] Worked example: TPM planning

Peak 40 requests/min × (2,000 prompt + 500 completion tokens) = 100K TPM needed; request `max_tokens` 1,000 reserves more against quota → budget ~120K TPM; choose a 150K TPM deployment (or provisioned throughput if steady) and implement retry-after handling.

## [python_full] Full program (longer)

```python
import numpy as np

rng = np.random.default_rng(0)

# 1) Token-per-minute quota simulation: bursts within a minute cause 429s even when the average fits
def simulate_tpm(quota_tpm, rpm_avg, tokens_per_req, minutes=60, burstiness=0.0, max_wait_min=0):
    """Each minute has a token budget. Requests that don't fit get a 429; with retries they wait for later minutes."""
    ok, failed, queue = 0, 0, []                                    # queue holds (tokens, minutes waited)
    for m in range(minutes):
        n = rng.poisson(rpm_avg * (4 if rng.random() < 0.2 * burstiness else 1))
        queue += [(t, 0) for t in rng.normal(tokens_per_req, tokens_per_req * 0.3, n).clip(200)]
        budget, nxt = quota_tpm, []
        for t, waited in queue:
            if t <= budget:
                budget -= t
                ok += 1
            elif waited < max_wait_min:
                nxt.append((t, waited + 1))       # retry-after: try again next minute
            else:
                failed += 1                                             # user sees an error
        queue = nxt
    return ok, failed
print(f"{'scenario':42s} {'served':>7s} {'failed':>7s}")
for name, kw in [("steady 100 rpm x 2.5k tokens, 300K TPM", dict(rpm_avg=100)),
                 ("bursty: 20% of minutes at 4x", dict(rpm_avg=70, burstiness=1.0)),
                 ("bursty + retry-after (wait up to 3 min)", dict(rpm_avg=70, burstiness=1.0, max_wait_min=3))]:
    ok, thr = simulate_tpm(300_000, tokens_per_req=2500, **kw)
    print(f"{name:42s} {ok:7d} {thr:7d}")
print(f"theoretical max at 2,500 tokens/request: {300_000 // 2500} requests/minute")
print("the bursty case averages ~112 rpm - under the 120 max - yet fails requests; retries smooth bursts into quiet minutes")

# 2) Hybrid retrieval as in AI Search: BM25 list + vector list fused with Reciprocal Rank Fusion (k=60)
bm25_rank = ["doc7", "doc2", "doc9", "doc4", "doc1"]
vector_rank = ["doc2", "doc5", "doc7", "doc3", "doc9"]
def rrf(*rankings, k=60):
    scores = {}
    for r in rankings:
        for pos, d in enumerate(r, 1):
            scores[d] = scores.get(d, 0) + 1 / (k + pos)
    return sorted(scores.items(), key=lambda x: -x[1])
print("\nRRF fused ranking:", [(d, round(s, 4)) for d, s in rrf(bm25_rank, vector_rank)[:5]])

# 3) Security trimming: filter results by the user's groups (what a filter on group_ids does)
docs = {"doc2": {"groups": ["all"]}, "doc7": {"groups": ["hr"]}, "doc5": {"groups": ["finance"]}, "doc9": {"groups": ["all"]}}
user_groups = {"all", "engineering"}
visible = [d for d, _ in rrf(bm25_rank, vector_rank) if d in docs and set(docs[d]["groups"]) & user_groups]
print("visible to an engineer:", visible, "(hr and finance documents trimmed BEFORE they reach the LLM)")

# Worked example
need = 40 * (2000 + 500)
print(f"\nworked example: {need:,} TPM needed at peak")
```

## [mistakes] Common mistakes

- **API keys in app settings** instead of managed identity + RBAC.
- **Ignoring TPM/RPM quotas** and `max_tokens` reservations → 429s under load.
- **Public network access** left on for OpenAI/Search/Storage in regulated environments.
- **No security trimming** in retrieval → data leaks across permission boundaries.
- **Mixing model versions** across regions/deployments without tracking.
- **Skipping content safety/evaluation** before launch.

## [summary] Key takeaways

- Foundry hosts models, agents and evaluations; AI Search powers retrieval; Azure ML handles custom models and endpoints.
- Use Entra ID managed identities, RBAC, private endpoints and Key Vault by default.
- Plan capacity in tokens per minute; handle 429s with backoff, smoothing or provisioned throughput.
- Enforce document permissions in retrieval (security trimming) and add content safety.

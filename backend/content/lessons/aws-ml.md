---
slug: aws-ml
summary: A practical map of AWS for AI engineers. It covers Amazon Bedrock (hosted foundation models including Claude, Knowledge Bases for RAG, Agents, Guardrails), SageMaker AI (training jobs, managed endpoints in real-time, serverless, async and batch modes, pipelines, model registry, monitoring), the core building blocks (S3, ECR, ECS/Fargate, EKS, Lambda, Step Functions), GPU and accelerator instances (P/G families, Trainium and Inferentia), and security (IAM roles, VPC endpoints, KMS) and cost controls. Service-selection logic and an endpoint-type cost comparison are implemented, with SDK usage shown as reference snippets.
difficulty: intermediate
minutes: 40
prerequisites: [cloud-deployment]
visualizations: []
next: azure-ai
tags: [aws, amazon bedrock, sagemaker, sagemaker endpoints, s3, lambda, ecs, eks, inferentia, trainium, iam, knowledge bases, guardrails]
practice:
  - q: "Which SageMaker inference option fits each case: (a) 5-minute document analysis jobs on large PDFs, (b) unpredictable low traffic with tolerance for cold starts, (c) nightly scoring of 50M rows, (d) a steady 200 rps fraud API?"
    solution: "(a) Asynchronous inference: it queues requests, handles large payloads and long processing, and can scale to zero. (b) Serverless inference: pay per use, with cold starts. (c) Batch transform (or a processing job): offline, no persistent endpoint. (d) A real-time endpoint with autoscaling on a provisioned instance fleet."
  - q: "Why use IAM roles instead of access keys for an application running on ECS or Lambda?"
    solution: "Roles provide short-lived credentials that are rotated automatically and injected by the platform, so no long-lived secrets sit in code, env files or images. Permissions can be scoped to least privilege per service (e.g. only bedrock:InvokeModel on specific models and s3:GetObject on one bucket), and every call is attributable in CloudTrail."
interview:
  - q: "Design a RAG assistant over company documents on AWS."
    a: "Store documents in S3 (encrypted with KMS, with versioning). Either use Bedrock Knowledge Bases (managed ingestion, chunking, embeddings, and a vector store such as OpenSearch Serverless or Aurora pgvector) or build ingestion yourself with Lambda/Step Functions, an embedding model on Bedrock, and OpenSearch or pgvector. Serve the API on ECS Fargate or Lambda behind API Gateway or an ALB, with Cognito or corporate SSO for auth. Retrieval applies per-user document permissions via metadata filters. Generate with a Claude model on Bedrock (invoked through VPC interface endpoints so traffic stays private), with Bedrock Guardrails for PII and topic filters plus your own output validation. Log traces and metrics to CloudWatch or X-Ray, and evaluate with offline datasets and Bedrock model evaluation. IAM roles are least-privilege per component. Control costs with model choice per task, prompt caching, and caching frequent answers. Infrastructure is in CDK or Terraform, with CI/CD via CodePipeline or GitHub Actions using OIDC."
quiz:
  - kind: mcq
    prompt: "Amazon Bedrock primarily provides:"
    options: ["Object storage", "Managed access to foundation models plus RAG, agents and guardrails", "Kubernetes clusters", "Data labelling only"]
    answer: 1
    explanation: "Serverless FM APIs."
  - kind: mcq
    prompt: "AWS Inferentia chips are designed for:"
    options: ["Training only", "Cost-efficient inference", "Storage", "Networking"]
    answer: 1
    explanation: "Trainium targets training."
  - kind: mcq
    prompt: "A SageMaker asynchronous endpoint is suited to:"
    options: ["Sub-10 ms requests", "Long-running, large-payload requests with queueing and scale-to-zero", "Static websites", "DNS"]
    answer: 1
    explanation: "Results written to S3, notifications via SNS."
---

## [overview] AWS for AI engineers

| Need | Services |
|---|---|
| Foundation models / GenAI | **Amazon Bedrock** (Claude, Llama, Mistral, Titan/Nova…), Knowledge Bases, Agents, Guardrails, model evaluation, prompt management |
| Custom ML platform | **SageMaker AI**: Studio, training jobs (spot, distributed), HPO, Pipelines, Model Registry, Feature Store, Clarify, Model Monitor |
| Inference | SageMaker endpoints: real-time, serverless, asynchronous, batch transform; multi-model endpoints; inference components |
| Containers & compute | ECR, ECS/Fargate, EKS, EC2 (P5/P4 GPU, G5/G6, Inf2, Trn1/2), Lambda, AWS Batch |
| Data | S3, Glue, Athena, Redshift, EMR, Kinesis, OpenSearch (vectors), Aurora pgvector |
| Orchestration | Step Functions, EventBridge, MWAA (Airflow) |
| Security & ops | IAM roles, VPC endpoints (PrivateLink), KMS, Secrets Manager, CloudWatch, X-Ray, CloudTrail |
| IaC | CloudFormation, CDK, Terraform |

## [why] Why this matters for AI engineers

- AWS is the largest cloud; many employers' data and workloads live there.
- Bedrock lets you ship LLM features with enterprise controls (VPC, IAM, no data used for training by default).
- SageMaker covers the full classical ML lifecycle when you need custom models.

## [intuition] The intuition

Think of AWS as a hardware store with every part: S3 is the warehouse, Bedrock is a counter where you rent pre-trained brains, SageMaker is the workshop for building and serving your own, and IAM is the key system deciding who can open which door.

## [technical] How it works

```pysnippet
import boto3, json
bedrock = boto3.client("bedrock-runtime", region_name="us-east-1")
resp = bedrock.converse(modelId="anthropic.claude-...",            # use a model/inference-profile ID enabled in your account
                        messages=[{"role": "user", "content": [{"text": "Summarise this ticket: ..."}]}],
                        inferenceConfig={"maxTokens": 300, "temperature": 0.2})
print(resp["output"]["message"]["content"][0]["text"], resp["usage"])

# SageMaker: deploy a trained model to a real-time endpoint (SageMaker Python SDK)
from sagemaker.sklearn import SKLearnModel
model = SKLearnModel(model_data="s3://bucket/models/churn/model.tar.gz", role=ROLE_ARN,
                     entry_point="inference.py", framework_version="1.2-1")
predictor = model.deploy(initial_instance_count=2, instance_type="ml.c6i.large", endpoint_name="churn-v13")
# serverless: model.deploy(serverless_inference_config=ServerlessInferenceConfig(memory_size_in_mb=2048, max_concurrency=10))
```

IAM policy for a Bedrock app (least privilege): allow `bedrock:InvokeModel` / `bedrock:Converse` on specific model ARNs only; S3 read on one prefix; KMS decrypt on one key.

## [simple] A simple program to start with

On AWS, a common flow is: store the data in S3, train with SageMaker, then open an endpoint. Here is the same flow without an account.

```python
s3 = {}                                              # storage
s3["data/sales.csv"] = [10, 20, 30]

def training_job(path):                              # training
    data = s3[path]
    s3["model/average"] = sum(data) / len(data)

def endpoint():                                      # answers requests
    return s3["model/average"]

training_job("data/sales.csv")
print("Prediction:", endpoint())
```

```output
Prediction: 20.0
```

**What it does:** Data goes in, a training job writes a model, and the endpoint uses that model to answer. This program only imitates AWS, so that you can see the parts.

## [example] Worked example: endpoint choice

Traffic: 300k requests/month, 1 s each on a 2-vCPU instance, bursts in business hours. Real-time endpoint with 2 instances (HA) ≈ 2 × 730 h × ~$0.12 ≈ $175/month. Serverless: 300k × 1 s × 2 GB ≈ 600k GB-s ≈ $12 — far cheaper, if cold starts are acceptable.

## [python_full] Full program (longer)

```python
import numpy as np

# Service-selection logic for common AI workloads on AWS (encodes the decision tables above)
def choose_aws(workload):
    w = workload
    if w["kind"] == "llm":
        if w.get("custom_weights"):
            return "SageMaker endpoint (vLLM/TGI container on GPU) or EKS with GPU nodes"
        return "Amazon Bedrock" + (" + Knowledge Bases" if w.get("rag") else "") + (" + Agents" if w.get("tools") else "") + " + Guardrails"
    if w["kind"] == "batch":
        return "SageMaker batch transform / processing job (spot)" if w["rows"] > 1e6 else "Lambda or a Fargate task on a schedule"
    if w.get("payload_mb", 0) > 6 or w.get("seconds_per_request", 0) > 60:
        return "SageMaker asynchronous inference"
    rps = w["requests_per_month"] / (30 * 24 * 3600)
    if rps < 0.5 and w.get("cold_start_ok", True):
        return "SageMaker serverless inference (or Lambda container)"
    return "SageMaker real-time endpoint with autoscaling" if w.get("managed_ml", True) else "ECS Fargate / EKS service"

cases = {
    "support-ticket summariser": {"kind": "llm", "rag": False},
    "policy Q&A over documents": {"kind": "llm", "rag": True, "tools": False},
    "fine-tuned open model": {"kind": "llm", "custom_weights": True},
    "nightly churn scoring (50M rows)": {"kind": "batch", "rows": 5e7},
    "PDF analysis (40 MB, 3 min)": {"kind": "realtime", "payload_mb": 40, "seconds_per_request": 180, "requests_per_month": 2e4},
    "internal pricing model": {"kind": "realtime", "requests_per_month": 3e5},
    "fraud API (200 rps)": {"kind": "realtime", "requests_per_month": 200 * 3600 * 24 * 30},
}
for name, w in cases.items():
    print(f"{name:34s} -> {choose_aws(w)}")

# Endpoint cost comparison (illustrative prices; check the current price list for your region)
price = {"rt_instance_hour": 0.12, "serverless_gb_s": 0.00002, "async_instance_hour": 0.12}
def monthly(requests, secs, mem_gb=2, util=0.7):
    busy_instance_hours = requests * secs / 3600
    n_rt = max(2, int(np.ceil(busy_instance_hours / 730 / util)))                   # >= 2 for HA, sized for 70% utilisation
    rt = n_rt * 730 * price["rt_instance_hour"]
    sl = requests * secs * mem_gb * price["serverless_gb_s"]
    asy = max(busy_instance_hours / util, 1) * price["async_instance_hour"]            # scale-to-zero, busy only when queued
    return n_rt, rt, sl, asy
print(f"\n{'requests/month':>15s} {'real-time fleet':>16s} {'serverless':>11s} {'async (scale to 0)':>19s}")
for req in (3e4, 3e5, 3e6, 3e7):
    n, rt, sl, asy = monthly(req, 1.0)
    print(f"{req:15,.0f} {rt:10.0f}$ ({n:2d}) {sl:10.0f}$ {asy:18.0f}$")
breakeven = price["rt_instance_hour"] / (3600 * 2 * price["serverless_gb_s"])
print(f"per unit of work, a provisioned instance beats serverless only above ~{breakeven:.0%} utilisation (at these prices);")
print("real-time fleets are chosen for steady low latency (no cold starts, no concurrency caps), not because they're cheaper")
```

## [mistakes] Common mistakes

- **Long-lived IAM user keys** in apps/CI instead of roles and OIDC.
- **Public S3 buckets** or endpoints without auth; no VPC endpoints for sensitive traffic.
- **Always-on GPU endpoints** for sporadic traffic.
- **Ignoring Bedrock quotas** (tokens/requests per minute) and regional model availability.
- **No cost allocation tags or budgets.**
- **Hard-coding model IDs/regions** instead of configuration.

## [summary] Key takeaways

- Bedrock for hosted foundation models (with RAG, agents, guardrails); SageMaker for custom ML lifecycle and endpoints.
- Pick inference modes by traffic and payload: real-time, serverless, async, batch.
- Build on S3, ECR, ECS/EKS, Lambda, Step Functions with IAM roles, VPC endpoints and KMS.
- Control cost with right-sizing, scale-to-zero, spot training, Inferentia/Trainium and budgets.

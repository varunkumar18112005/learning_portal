---
slug: cloud-deployment
summary: Deploying ML in the cloud means choosing the right compute and serving pattern. The options are serverless functions, serverless containers, managed Kubernetes, managed ML endpoints, batch jobs and GPU instances, plus hosted model APIs. Learn real-time versus batch versus streaming versus edge inference, autoscaling and cold starts, networking and security (VPCs, IAM, secrets, private endpoints), infrastructure as code, multi-region availability, and cost modelling (on-demand vs spot vs reserved, utilisation, scale to zero). A cost and latency calculator compares deployment options for different traffic patterns, and a cold-start simulation shows the effect of minimum instances.
difficulty: intermediate
minutes: 45
prerequisites: [docker, kubernetes]
visualizations: []
next: aws-ml
tags: [cloud deployment, serverless, cloud run, lambda, managed endpoints, batch inference, autoscaling, cold start, spot instances, infrastructure as code, terraform, cost optimization]
practice:
  - q: "A model is used by an internal dashboard 50 times a day, needs <2 s latency and runs on CPU. Which deployment option fits, and why?"
    solution: "A serverless container (Cloud Run, Azure Container Apps, AWS Lambda with a container image or App Runner) with scale-to-zero. The traffic is tiny and bursty, so paying for an always-on instance or cluster wastes money. Cold starts of a few seconds may occasionally breach 2 s; mitigate with a small image, lazy imports, or min instances = 1 during business hours if needed. Kubernetes or a dedicated endpoint would be over-engineered."
  - q: "When is batch inference preferable to a real-time API?"
    solution: "When predictions aren't needed instantly and can be precomputed: nightly churn scores, weekly recommendations, document backfills, embedding a corpus. Batch is cheaper (spot instances, high utilisation, no idle capacity), simpler to scale, and easier to validate before use. Real-time is required when inputs only exist at request time (a user's current session, a transaction to score) or freshness matters."
interview:
  - q: "Your GPU inference endpoint costs $40k/month at 15% average utilisation. How do you cut cost?"
    a: "Measure first: traffic patterns (daily peaks), latency SLOs, batch sizes and GPU memory use. Options: (1) Increase utilisation with dynamic batching or continuous batching for LLMs, a higher concurrency per GPU, and multi-model serving or GPU sharing (MIG or time-slicing) for small models. (2) Right-size the hardware: a smaller GPU type (L4 instead of A100) where it meets latency, or CPU for light models after optimisation. (3) Optimise models: quantisation (INT8/FP8/INT4), distillation, ONNX/TensorRT compilation and caching of frequent requests. (4) Autoscale on queue depth with scale-down to a minimum during off-peak, schedule capacity for known peaks, and use spot instances for fault-tolerant or batch workloads. (5) Commit with savings plans or reservations for the steady base load. (6) Move non-urgent work to batch. Track cost per 1k predictions as a KPI and validate latency and quality after each change."
quiz:
  - kind: mcq
    prompt: "Scale-to-zero serverless deployments trade lower idle cost for:"
    options: ["Higher accuracy", "Cold-start latency on the first request after idle", "More GPUs", "Less security"]
    answer: 1
    explanation: "Mitigate with min instances or warmers."
  - kind: mcq
    prompt: "Spot/preemptible instances are best for:"
    options: ["Latency-critical single-instance APIs", "Fault-tolerant batch jobs and training with checkpoints", "Databases", "Secrets storage"]
    answer: 1
    explanation: "Big discounts, can be reclaimed."
  - kind: mcq
    prompt: "Infrastructure as code (Terraform, Bicep, CloudFormation, Pulumi) provides:"
    options: ["Faster GPUs", "Reproducible, reviewable, versioned infrastructure", "Model training", "Data labelling"]
    answer: 1
    explanation: "Same benefits as code review/CI for infra."
---

## [overview] Deployment options

| Pattern | Examples | Best for | Watch out |
|---|---|---|---|
| Hosted model APIs | Claude, OpenAI, Gemini, Bedrock, Azure OpenAI, Vertex | LLM features without hosting | data policies, cost per token, rate limits |
| Serverless functions | AWS Lambda, Azure Functions, Cloud Functions | light, spiky, event-driven | size/time limits, cold starts, no GPU (mostly) |
| Serverless containers | **Cloud Run**, Azure Container Apps, App Runner, Fargate | containerised APIs, scale to zero | cold starts, GPU availability varies |
| Managed ML endpoints | SageMaker, Vertex AI, Azure ML online endpoints | managed autoscaling, monitoring, registries | cost premium, platform lock-in |
| Kubernetes | EKS, GKE, AKS | many services, GPUs, custom control | operational complexity |
| VMs / GPU instances | EC2, Compute Engine, Azure VMs | full control, long-running GPU servers | you manage everything |
| Batch | AWS Batch, Vertex batch prediction, Spark, Dataflow | offline scoring, embeddings backfills | freshness |
| Streaming | Kafka/Kinesis + consumers | event-time scoring | ordering, exactly-once |
| Edge | phones, browsers, IoT (ONNX, Core ML, TFLite) | latency, privacy, offline | model size, updates |

Cross-cutting: IAM least privilege, private networking, secrets managers, IaC, CI/CD, observability, multi-zone/region for HA, cost tags/budgets.

## [why] Why this matters for AI engineers

- The same model can cost 10× more or less depending on deployment choice.
- Latency, availability and compliance (data residency) requirements are met (or broken) at this layer.
- AI engineers are increasingly expected to own deployment end to end.

## [intuition] The intuition

Choosing a deployment is like choosing transport: a taxi (serverless — pay per ride, wait for pickup), a leased car (dedicated instance — always ready, pay even when parked), a bus fleet (Kubernetes — efficient at scale, needs a depot and staff), or a freight train (batch — cheap per item, runs on schedule).

## [technical] How it works

- **Autoscaling**: on concurrency/requests (serverless), CPU/custom metrics (K8s HPA/KEDA), invocations per instance (managed endpoints).
- **Cold starts**: container pull + runtime start + model load; reduce with small images, lazy imports, model caching, min instances, snapshotting.
- **Security**: private endpoints/VPC, service accounts/managed identities, KMS encryption, WAF/API gateway, audit logs.
- **IaC**: Terraform modules for networking, registries, endpoints; environments via workspaces; reviewed in PRs.
- **Cost**: on-demand vs reserved/savings plans (−30–70%) vs spot (−60–90%, preemptible); utilisation is the biggest lever.

```pysnippet
# Google Cloud Run deploy of a containerised FastAPI model
gcloud run deploy churn-api --image=REGION-docker.pkg.dev/PROJ/ml/churn-api:1.3.0 \
  --region=europe-west1 --cpu=2 --memory=2Gi --concurrency=40 --min-instances=0 --max-instances=20 \
  --service-account=churn-api@PROJ.iam.gserviceaccount.com --no-allow-unauthenticated
# Terraform sketch
resource "google_cloud_run_v2_service" "churn" {
  name = "churn-api"  location = "europe-west1"
  template { containers { image = var.image  resources { limits = { cpu = "2", memory = "2Gi" } } }
             scaling { min_instance_count = 0  max_instance_count = 20 } }
}
```

## [simple] A simple program to start with

In the cloud you rent computers. More visitors need more of them.

```python
import math

visitors_per_server = 100

for visitors in [50, 250, 900]:
    servers = math.ceil(visitors / visitors_per_server)
    print(visitors, "visitors ->", servers, "server(s)")
```

```output
50 visitors -> 1 server(s)
250 visitors -> 3 server(s)
900 visitors -> 9 server(s)
```

**What it does:** `math.ceil` rounds up, because 2.5 servers is not possible. The cloud can add servers when many people come and remove them later. This is **autoscaling**.

## [example] Worked example: break-even

Serverless: $0.000024 per vCPU-second; a request uses 0.2 vCPU-s → $4.8 per million requests... plus memory/request fees. A dedicated 2-vCPU instance at $60/month handles 400k requests/day comfortably. Below ~12M requests/month the serverless bill (~$58 compute) stays under the instance cost; above it, dedicated wins — and with idle nights, serverless wins longer.

## [python_full] Full program (longer)

```python
import numpy as np

rng = np.random.default_rng(0)

# Traffic patterns (requests per hour over 30 days)
hours = np.arange(24 * 30)
diurnal = np.clip(np.sin((hours % 24 - 6) / 24 * 2 * np.pi), 0, None)
patterns = {"internal tool (50/day)": rng.poisson(50 / 24 * 2 * diurnal),
            "steady API (20 rps)": rng.poisson(20 * 3600, len(hours)),
            "spiky consumer app": rng.poisson(3600 * (2 + 40 * diurnal ** 4))}

# Illustrative list prices (check your provider): serverless billed per vCPU-second while handling requests
PRICE = {"serverless_vcpu_s": 0.000024, "serverless_idle_vcpu_s": 0.0000025, "serverless_req": 0.40 / 1e6,
         "vm_hour_2vcpu": 0.083, "endpoint_hour_2vcpu": 0.115}
CPU_S_PER_REQ = 0.2                                   # a CPU model inference: 0.2 vCPU-seconds per request
VM_CAPACITY_RPS = 2 / CPU_S_PER_REQ                   # a 2-vCPU machine serves ~10 requests/s
def costs(reqs):
    total = reqs.sum()
    serverless = total * (CPU_S_PER_REQ * PRICE["serverless_vcpu_s"] + PRICE["serverless_req"])
    peak_rps = reqs.max() / 3600
    vms_static = max(2, int(np.ceil(peak_rps / VM_CAPACITY_RPS / 0.7)))      # provision for peak at 70%, 2 for HA
    static = vms_static * PRICE["vm_hour_2vcpu"] * len(reqs)
    per_hour_vms = np.maximum(2, np.ceil(reqs / 3600 / VM_CAPACITY_RPS / 0.7))
    autoscaled = per_hour_vms.sum() * PRICE["endpoint_hour_2vcpu"]
    return total, serverless, static, autoscaled, vms_static
print(f"{'traffic':24s} {'requests/mo':>12s} {'serverless':>11s} {'static VMs (peak)':>18s} {'autoscaled endpoint':>20s}")
for name, reqs in patterns.items():
    total, s, st, a, n = costs(reqs)
    print(f"{name:24s} {total:12,.0f} {s:10.2f}$ {st:13.2f}$ ({n:2d}) {a:19.2f}$")

print("low traffic -> serverless; steady high traffic -> right-sized always-on VMs; spiky -> pay-per-use or autoscaling beats provisioning for the peak")

# Cold starts: share of requests hitting a cold instance vs min-instances setting (idle timeout 15 min)
def cold_start_rate(reqs_per_hour, min_instances, idle_timeout_min=15):
    t = np.sort(rng.uniform(0, len(reqs_per_hour) * 60, int(reqs_per_hour.sum())))   # arrival minutes
    if min_instances > 0:
        return 0.0
    gaps = np.diff(np.r_[-1e9, t])
    return float(np.mean(gaps > idle_timeout_min))
low = patterns["internal tool (50/day)"]
for m in (0, 1):
    rate = cold_start_rate(low, m)
    extra = m * PRICE["serverless_idle_vcpu_s"] * 3600 * 24 * 30                     # one warm 1-vCPU instance at the idle rate
    print(f"min instances {m}: {rate:.0%} of requests see a cold start (~4 s), extra cost ~${extra:.2f}/month")

# Spot vs on-demand for a 200 GPU-hour batch job with checkpointing
on_demand, spot, interrupt_rate, redo_frac = 3.0, 0.9, 0.08, 0.5     # $/GPU-h, interruptions per hour, lost work per interruption (h)
expected_hours = 200 * (1 + interrupt_rate * redo_frac)
print(f"\n200 GPU-h job: on-demand ${200 * on_demand:.0f} vs spot ${expected_hours * spot:.0f} ({expected_hours:.0f} h incl. redone work after interruptions)")
```

## [mistakes] Common mistakes

- **Always-on GPU instances for low traffic** or work that could be batch.
- **Ignoring cold starts** for latency-sensitive endpoints.
- **Public endpoints and broad IAM roles**; secrets in env files.
- **ClickOps infrastructure** that can't be reproduced or reviewed.
- **No cost tags/budgets/alerts** → surprise bills.
- **Single-zone deployments** for critical services.

## [summary] Key takeaways

- Match the pattern to the workload: hosted APIs, serverless, managed endpoints, Kubernetes, batch, edge.
- Traffic shape and utilisation drive cost more than list prices.
- Handle cold starts, autoscaling, security (IAM, private networking, secrets) and IaC from day one.
- Use spot for fault-tolerant jobs, reservations for steady load, and scale-to-zero for spiky low traffic.

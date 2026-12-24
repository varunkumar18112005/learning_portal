---
slug: kubernetes
summary: Kubernetes orchestrates containers across a cluster, scheduling them, keeping them healthy, scaling them and rolling out new versions. Learn the core objects (Pods, Deployments, Services, Ingress, ConfigMaps, Secrets, Jobs, PersistentVolumes), declarative YAML and the reconciliation loop, liveness, readiness and startup probes, resource requests and limits, horizontal autoscaling (HPA and KEDA), rolling updates and canaries, GPU scheduling, and ML-specific tooling (KServe, Kubeflow, Ray on Kubernetes). A reconciliation controller, a bin-packing scheduler and the HPA scaling formula are simulated in Python.
difficulty: intermediate
minutes: 45
prerequisites: [docker]
visualizations: []
next: ci-cd
tags: [kubernetes, k8s, pods, deployments, services, ingress, hpa, autoscaling, probes, resource limits, rolling update, gpu scheduling, kserve, helm]
practice:
  - q: "Explain the difference between liveness, readiness and startup probes for a model server that takes 90 seconds to load weights."
    solution: "A startup probe gives slow-starting containers time (e.g. failureThreshold × period ≥ 90 s) before the other probes begin, so the container isn't killed mid-load. A readiness probe (e.g. /ready returns 200 only after the model loads) controls whether the Pod receives traffic from the Service; failing it removes the Pod from endpoints without restarting it. A liveness probe (/health) detects a hung process and restarts the container. Without a startup probe, an aggressive liveness probe would restart the container forever."
  - q: "The HPA targets 60% CPU. 4 pods currently average 90% CPU. How many replicas will it want?"
    solution: "desired = ceil(current × currentMetric/target) = ceil(4 × 90/60) = ceil(6) = 6 replicas, subject to minReplicas/maxReplicas and stabilisation windows."
interview:
  - q: "How would you deploy and scale an LLM inference service on Kubernetes?"
    a: "Package a serving runtime (vLLM or TGI) in a container with a pinned version. Store the weights on a shared volume or object storage with a node-local cache or pre-pull to cut cold starts. Use a Deployment (or KServe InferenceService) with GPU requests (nvidia.com/gpu: 1) on a GPU node pool with taints and tolerations and node selectors for the right GPU type. Add a long startup probe for weight loading, a readiness probe tied to the engine being ready, resource limits, and PodDisruptionBudgets. Autoscale on request-level metrics (queue depth, concurrent requests, tokens/s, via KEDA or a custom-metrics HPA) rather than CPU, with scale-to-zero only if cold starts are acceptable, and use the cluster autoscaler for GPU nodes. Expose it via a Service plus an Ingress or gateway with rate limiting and auth. Roll out with canaries (Argo Rollouts) watching latency, error rates and quality metrics. Monitor GPU utilisation and memory (DCGM exporter), per-token latency and cost per request."
quiz:
  - kind: mcq
    prompt: "A Deployment primarily manages:"
    options: ["Networking rules", "A desired number of identical Pod replicas and rolling updates", "Secrets", "Persistent disks"]
    answer: 1
    explanation: "Via ReplicaSets."
  - kind: mcq
    prompt: "A Service provides:"
    options: ["GPU drivers", "A stable virtual IP/DNS name load-balancing across matching Pods", "Container images", "Logs"]
    answer: 1
    explanation: "Selects pods by labels."
  - kind: numeric
    prompt: "HPA: 5 replicas at 80% CPU with target 50%. Desired replicas?"
    answer: 8
    tolerance: 0
    explanation: "ceil(5 × 80/50) = 8."
---

## [overview] What is Kubernetes?

A **declarative** system: you describe desired state in YAML; controllers continuously reconcile actual state toward it.

| Object | Purpose |
|---|---|
| **Pod** | one or more containers sharing network/storage; smallest unit |
| **Deployment** | N replicas of a Pod template; rolling updates/rollbacks |
| **Service** | stable endpoint load-balancing to Pods (ClusterIP, LoadBalancer) |
| **Ingress / Gateway** | HTTP routing, TLS, hostnames |
| **ConfigMap / Secret** | configuration / sensitive values injected as env or files |
| **Job / CronJob** | run-to-completion tasks (batch inference, retraining) |
| **PersistentVolume(Claim)** | durable storage (model caches, datasets) |
| **HPA / KEDA** | autoscaling on CPU, memory, custom/queue metrics |
| **Namespace, RBAC, NetworkPolicy** | isolation and security |

Tooling: `kubectl`, **Helm** (templated charts), Kustomize, Argo CD (GitOps), Argo Rollouts; ML: **KServe**, Kubeflow, Ray (KubeRay), NVIDIA GPU Operator.

## [why] Why this matters for AI engineers

- Most companies run ML services and batch jobs on Kubernetes (EKS, GKE, AKS, on-prem).
- Probes, resources and autoscaling determine reliability and GPU cost.
- Understanding the basics lets you debug "CrashLoopBackOff", "Pending" and OOMKilled pods.

## [intuition] The intuition

Kubernetes is a tireless operations team. You write a note: "always keep 3 copies of the churn API running, each with 1 CPU and 2 GB." It finds machines with room, starts them, restarts any that crash, sends traffic only to healthy copies, adds copies when busy, and replaces them one at a time when you ship a new version.

## [technical] How it works

```yaml
apiVersion: apps/v1
kind: Deployment
metadata: {name: churn-api, labels: {app: churn-api}}
spec:
  replicas: 3
  selector: {matchLabels: {app: churn-api}}
  strategy: {rollingUpdate: {maxUnavailable: 0, maxSurge: 1}}
  template:
    metadata: {labels: {app: churn-api}}
    spec:
      containers:
      - name: api
        image: registry.example.com/churn-api:1.3.0
        ports: [{containerPort: 8000}]
        resources: {requests: {cpu: "500m", memory: "1Gi"}, limits: {memory: "2Gi"}}
        envFrom: [{configMapRef: {name: churn-config}}, {secretRef: {name: churn-secrets}}]
        startupProbe: {httpGet: {path: /ready, port: 8000}, periodSeconds: 5, failureThreshold: 30}
        readinessProbe: {httpGet: {path: /ready, port: 8000}, periodSeconds: 5}
        livenessProbe: {httpGet: {path: /health, port: 8000}, periodSeconds: 10}
---
apiVersion: v1
kind: Service
metadata: {name: churn-api}
spec: {selector: {app: churn-api}, ports: [{port: 80, targetPort: 8000}]}
---
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata: {name: churn-api}
spec:
  scaleTargetRef: {apiVersion: apps/v1, kind: Deployment, name: churn-api}
  minReplicas: 2
  maxReplicas: 20
  metrics: [{type: Resource, resource: {name: cpu, target: {type: Utilization, averageUtilization: 60}}}]
# GPU pods: resources.limits: {nvidia.com/gpu: 1}, plus nodeSelector/tolerations for the GPU pool
# kubectl apply -f k8s/ ; kubectl get pods ; kubectl describe pod <p> ; kubectl logs <p> ; kubectl rollout undo deploy/churn-api
```

Debugging: `Pending` (no node fits requests / no GPU), `CrashLoopBackOff` (app exits; check logs), `OOMKilled` (memory limit too low), `ImagePullBackOff` (registry/tag/credentials).

## [example] Worked example: rolling update capacity

replicas 4, maxSurge 1, maxUnavailable 0: Kubernetes starts 1 new pod (5 total), waits for readiness, terminates 1 old, repeats → capacity never drops below 4; needs headroom for one extra pod.

## [python] Kubernetes in practice

### Run an app on Kubernetes

Save this as `app.yaml`. It asks for three copies of a web server and one address to reach them.

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: hello
spec:
  replicas: 3
  selector:
    matchLabels:
      app: hello
  template:
    metadata:
      labels:
        app: hello
    spec:
      containers:
        - name: web
          image: nginx:1.27
          ports:
            - containerPort: 80
---
apiVersion: v1
kind: Service
metadata:
  name: hello
spec:
  selector:
    app: hello
  ports:
    - port: 80
      targetPort: 80
```

You can try it on your own computer with a tool such as `minikube` or `kind`:

```bash
kubectl apply -f app.yaml                       # create or update everything in the file
kubectl get pods                                # three pods should be running
kubectl port-forward service/hello 8080:80      # open http://localhost:8080

kubectl scale deployment hello --replicas=5     # more copies
kubectl set image deployment/hello web=nginx:1.28    # update without downtime
kubectl rollout undo deployment/hello           # go back to the previous version

kubectl logs deployment/hello                   # see what the app printed
kubectl delete -f app.yaml                      # remove everything
```

### How it works inside

Below is small simulations of what Kubernetes does for you: repair, placement, scaling and updates.

---
slug: docker
summary: Docker packages an application with its dependencies into a container image that runs the same way everywhere, which is the standard unit for deploying ML services. Learn images, containers, layers and caching, writing efficient Dockerfiles for Python and ML (slim bases, multi-stage builds, pinned dependencies, non-root users, .dockerignore), handling model weights, GPU containers (NVIDIA Container Toolkit, CUDA base images), docker compose for local stacks, registries and tags, and image security scanning. Layer caching and image-size arithmetic are simulated in Python to show why instruction order matters.
difficulty: beginner
minutes: 40
prerequisites: [model-apis]
visualizations: []
next: kubernetes
tags: [docker, containers, dockerfile, image layers, multi-stage build, docker compose, gpu containers, nvidia container toolkit, container registry, image security]
practice:
  - q: "Why should 'COPY requirements.txt' and 'RUN pip install' come before 'COPY . .' in a Dockerfile?"
    solution: "Docker caches each layer and reuses it if the instruction and its inputs haven't changed. Dependencies change rarely; source code changes constantly. Copying only requirements.txt first means the expensive pip install layer is reused on most rebuilds. If you copy all the code first, every code edit invalidates the cache and reinstalls every dependency."
  - q: "Should model weights be baked into the image or downloaded at startup? Give trade-offs."
    solution: "Baked in: the image is immutable and fully reproducible, starts with no network dependency, and is versioned with the code. But images get large (slow pulls and scaling) and you rebuild for every model update. Downloaded at startup (or mounted from a volume or model registry): the images stay small and model updates are independent of code, but startup is slower and depends on storage availability, so you need checksums and version pinning. Common practice: small models baked in; large models (multi-GB LLMs) pulled from object storage or a shared volume, cached on the node, with the version pinned in config."
interview:
  - q: "Write down the key properties of a production-ready Dockerfile for a Python ML inference service."
    a: "Use a pinned, minimal base image (python:3.12-slim, or an nvidia/cuda runtime image for GPU work, pinned by tag or digest). Use a multi-stage build: compile wheels in a builder stage, and copy only the installed packages and app into the runtime stage (no compilers). Pin dependencies (a lock file with hashes) and install with --no-cache-dir. Order layers for caching (dependencies before code) and add a .dockerignore (data, .git, notebooks, venvs). Run as a non-root user and keep the filesystem read-only where possible. Set environment defaults (PYTHONDONTWRITEBYTECODE, PYTHONUNBUFFERED), add a HEALTHCHECK or rely on orchestrator probes, and use an exec-form ENTRYPOINT or CMD with a proper server (uvicorn or gunicorn with workers) so signals reach the process for graceful shutdown. Keep secrets out of the image (inject at runtime), add labels (version, git SHA), scan for vulnerabilities (Trivy or Grype) in CI, and push immutable tags (git SHA) to a registry."
quiz:
  - kind: mcq
    prompt: "A Docker image is:"
    options: ["A running process", "A read-only, layered template used to create containers", "A virtual machine", "A Python package"]
    answer: 1
    explanation: "A container is a running instance."
  - kind: mcq
    prompt: "Multi-stage builds mainly:"
    options: ["Speed up the CPU", "Keep build tools out of the final image, reducing size and attack surface", "Add GPUs", "Replace Kubernetes"]
    answer: 1
    explanation: "Copy only artefacts into the runtime stage."
  - kind: mcq
    prompt: "To use NVIDIA GPUs in Docker you need:"
    options: ["Nothing special", "NVIDIA drivers on the host + NVIDIA Container Toolkit, and run with --gpus", "A Windows host", "A special Python version"]
    answer: 1
    explanation: "CUDA libs in the image; driver on the host."
---

## [overview] What is Docker?

| Concept | Meaning |
|---|---|
| **Image** | immutable, layered filesystem + metadata (built from a Dockerfile) |
| **Container** | a running (isolated) process from an image |
| **Layer** | result of one Dockerfile instruction; cached and shared |
| **Registry** | stores images (Docker Hub, ECR, GCR/Artifact Registry, ACR, GHCR) |
| **Tag / digest** | human label (`:1.4.2`) / immutable content hash (`@sha256:...`) |
| **Volume** | persistent storage mounted into containers |
| **Compose** | multi-container local stacks (API + Redis + Postgres + vector DB) |

Containers share the host kernel (lighter than VMs) and isolate processes, filesystems and networks.

## [why] Why this matters for AI engineers

- "Works on my machine" disappears: the same image runs in CI, staging and production.
- Kubernetes, cloud runtimes (Cloud Run, ECS, Azure Container Apps) and ML platforms (SageMaker, Vertex) all run containers.
- ML images are notoriously huge (CUDA, PyTorch); good Dockerfiles cut build times and pull times dramatically.

## [intuition] The intuition

A container is a shipping container for software: everything the app needs is packed inside, and any ship (server) with standard cranes (Docker runtime) can carry it. Layers are like stacked trays — if only the top tray (your code) changes, you don't repack the trays underneath (OS, Python, PyTorch).

## [technical] How it works

```dockerfile
# ---- Dockerfile (multi-stage, CPU inference) ----
# syntax=docker/dockerfile:1
FROM python:3.12-slim AS builder
WORKDIR /build
COPY requirements.txt .
RUN pip wheel --no-cache-dir --wheel-dir /wheels -r requirements.txt

FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN useradd --create-home appuser
WORKDIR /app
COPY --from=builder /wheels /wheels
RUN pip install --no-cache-dir /wheels/* && rm -rf /wheels
COPY app/ ./app/
COPY models/model.joblib ./models/
USER appuser
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]

# ---- commands ----
# docker build -t churn-api:1.3.0 .
# docker run -p 8000:8000 --env-file .env churn-api:1.3.0
# docker run --gpus all nvcr.io/nvidia/pytorch:24.05-py3 nvidia-smi      # GPU check
# docker compose up -d                                                   # api + redis + postgres
# trivy image churn-api:1.3.0                                            # vulnerability scan
```

`.dockerignore`: `.git`, `data/`, `*.ipynb`, `.venv`, `__pycache__`, `mlruns/`, large checkpoints not needed.

GPU images: base on `nvidia/cuda:<ver>-cudnn-runtime` or framework images; match CUDA version to the host driver's supported range; install the PyTorch wheel built for that CUDA.

## [example] Worked example: cache-friendly ordering

Dependencies take 4 minutes to install; code changes 20 times a day. Bad order (code before deps): 20 × 4 = 80 minutes of daily rebuild time. Good order: deps rebuilt only when requirements change (say once a week) → ~seconds per rebuild.

## [python] Docker in practice

### Put an app into a container

First, a tiny app and its list of packages:

```pysnippet
# app.py
from flask import Flask

app = Flask(__name__)

@app.get("/")
def home():
    return "Hello from a container!"

app.run(host="0.0.0.0", port=5000)
```

```text
# requirements.txt
flask
```

The `Dockerfile` describes how to build the image:

```dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py .
EXPOSE 5000
CMD ["python", "app.py"]
```

Then build and run it in your terminal:

```bash
docker build -t hello-app .
docker run -d -p 5000:5000 --name hello hello-app      # open http://localhost:5000

docker ps               # see running containers
docker logs hello       # see what the app printed
docker stop hello
docker rm hello
```

### Start an app and a database together

```yaml
# compose.yaml
services:
  web:
    build: .
    ports: ["5000:5000"]
    depends_on: [db]
  db:
    image: postgres:16
    environment:
      POSTGRES_PASSWORD: example
```

```bash
docker compose up -d
docker compose down
```

### How it works inside

Below is why the order of the lines matters: a small simulation of Docker's layer cache.

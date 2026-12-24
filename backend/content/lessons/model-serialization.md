---
slug: model-serialization
summary: Model serialization saves a trained model so it can be reloaded, shared and served elsewhere. Learn the formats and their trade-offs (pickle and joblib for scikit-learn, PyTorch state_dict versus whole-model saves, safetensors, ONNX for cross-framework inference, TorchScript and TensorFlow SavedModel, GGUF for local LLMs), what must be saved alongside the weights (preprocessing, label maps, versions, metrics), the security risks of pickle, version compatibility, and verifying a reload. A full save, verify and load round-trip is implemented, along with an artifact manifest with hashes and a demonstration of why loading untrusted pickles is dangerous.
difficulty: beginner
minutes: 35
prerequisites: [scikit-learn, feedforward-networks]
visualizations: []
next: model-apis
tags: [model serialization, pickle, joblib, safetensors, onnx, torchscript, savedmodel, gguf, state_dict, model artifacts, reproducibility, security]
practice:
  - q: "Why is loading a pickle file from an untrusted source dangerous, and what are safer alternatives?"
    solution: "Unpickling can execute arbitrary code, because an object's __reduce__ method can tell pickle to call any function (e.g. os.system) during loading. A malicious model file can therefore compromise the machine that loads it. Safer options: safetensors for tensors (pure data, no code), ONNX for computation graphs, JSON or YAML for configs, and skops for scikit-learn with type allow-lists. Only load pickles you produced yourself or verified by hash or signature."
  - q: "List what you should store alongside a model's weights."
    solution: "The preprocessing pipeline (scalers, tokenizers, feature lists and order), the label/class mapping, the model config and architecture version, library and framework versions (e.g. scikit-learn 1.5, torch 2.4), the training data version or hash, the evaluation metrics and thresholds, the input/output schema, and a checksum of the artifact. Without these, a reloaded model can silently produce wrong outputs."
interview:
  - q: "How do you package a model so that it can be reliably served months later by another team?"
    a: "Save a single pipeline object that includes preprocessing (e.g. a scikit-learn Pipeline), or export the full inference graph (ONNX), so training and serving transforms cannot drift. Store the weights in a safe format (safetensors or ONNX) rather than raw pickle where possible. Write a manifest with the input/output schema, feature order, class labels, thresholds, metrics, training data version, code commit, and pinned dependency versions (or a container image digest), plus a SHA-256 checksum. Register it in a model registry (MLflow) with a version and stage. Include a smoke test of golden inputs and expected outputs that runs after loading in CI and at service start-up. Keep the framework versions in the serving image identical to training, or rely on ONNX for portability, and re-validate when upgrading."
quiz:
  - kind: mcq
    prompt: "For PyTorch, the recommended way to save model weights is:"
    options: ["torch.save(model) of the whole object", "Saving the state_dict (ideally as safetensors) and rebuilding the model class", "Printing the weights", "CSV export"]
    answer: 1
    explanation: "Whole-object pickles break when code changes."
  - kind: mcq
    prompt: "ONNX is mainly used to:"
    options: ["Train models faster", "Represent models in a framework-neutral format for optimised inference runtimes", "Store datasets", "Version code"]
    answer: 1
    explanation: "ONNX Runtime, TensorRT, OpenVINO."
  - kind: mcq
    prompt: "safetensors is safer than pickle because:"
    options: ["It is encrypted", "It stores only tensor data and metadata, without executable code", "It is smaller", "It uses JSON for weights"]
    answer: 1
    explanation: "No code execution on load."
---

## [overview] What is model serialization?

Turning an in-memory model into bytes on disk (and back).

| Format | Ecosystem | Contains | Notes |
|---|---|---|---|
| pickle / **joblib** | Python, scikit-learn | whole Python objects | easy; **executes code on load**; version-sensitive |
| skops | scikit-learn | objects with type allow-lists | safer sklearn persistence |
| `state_dict` + **safetensors** | PyTorch, Hugging Face | tensors only | safe, fast (memory-mapped); need model code |
| TorchScript / `torch.export` | PyTorch | graph + weights | run without Python model code |
| **ONNX** | cross-framework | graph + weights | ONNX Runtime, TensorRT, OpenVINO |
| SavedModel / Keras `.keras` | TensorFlow | graph + weights | TF Serving |
| **GGUF** | llama.cpp, Ollama | quantised LLM weights + metadata | local LLM inference |
| PMML / JSON (XGBoost, LightGBM) | tabular | model structure | portable boosters |

## [why] Why this matters for AI engineers

- Every deployment starts with an artifact; broken or mismatched artifacts are a classic production incident.
- Untrusted pickles are a real **supply-chain attack vector** (malicious models on public hubs).
- The format determines serving options (Python service vs ONNX Runtime vs edge).

## [intuition] The intuition

A trained model is like a cooked dish. Serialization is packing it for delivery: you need the dish (weights), the recipe card (architecture/config), the sauce that must be added the same way (preprocessing), and a label saying what's inside and when it was made (manifest). Pickle is like a box that can also run instructions when opened — fine from your own kitchen, risky from strangers.

## [technical] How it works

```pysnippet
# scikit-learn: save the WHOLE pipeline (preprocessing + model)
import joblib
joblib.dump(pipeline, "model.joblib")
pipeline = joblib.load("model.joblib")

# PyTorch: weights only, safe format
from safetensors.torch import save_file, load_file
save_file(model.state_dict(), "model.safetensors")
model = MyNet(**config)
model.load_state_dict(load_file("model.safetensors"))
model.eval()

# ONNX export + inference
torch.onnx.export(model, torch.randn(1, 3, 224, 224), "model.onnx", input_names=["x"], output_names=["y"],
                  dynamic_axes={"x": {0: "batch"}})
import onnxruntime as ort
sess = ort.InferenceSession("model.onnx")
y = sess.run(None, {"x": x_np})

# Hugging Face: config + safetensors + tokenizer in one folder
model.save_pretrained("out/")
tokenizer.save_pretrained("out/")
```

Checklist: version pinning, manifest, checksum, golden-input test, eval mode (`model.eval()`), CPU/GPU map_location, numerical tolerance checks after export (ONNX outputs ≈ PyTorch outputs).

## [simple] A simple program to start with

Save a trained model in a file, so that you do not have to train it again.

```python
import pickle
from sklearn.linear_model import LinearRegression

model = LinearRegression().fit([[1], [2], [3]], [10, 20, 30])

with open("model.pkl", "wb") as file:
    pickle.dump(model, file)

with open("model.pkl", "rb") as file:
    loaded = pickle.load(file)

print("Prediction:", round(loaded.predict([[4]])[0]))
```

```output
Prediction: 40
```

**What it does:** `dump` saves the model and `load` brings it back. Open pickle files only from people you trust, because they can run code.

## [example] Worked example: the silent preprocessing bug

A model was trained on standardised features (mean 50, std 10). Only the classifier was saved. In production, raw value 70 is fed directly instead of (70 − 50)/10 = 2.0 — the model sees a value 35× larger than intended and predicts nonsense with high confidence. Saving the pipeline prevents this.

## [python_full] Full program (longer)

```python
import io, json, hashlib, pickle, sys, platform
import numpy as np, sklearn
from sklearn.datasets import load_breast_cancer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

X, y = load_breast_cancer(return_X_y=True)
names = load_breast_cancer().feature_names
pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X[:400], y[:400])

# 1) Save -> bytes, with a manifest and checksum (in memory here; on disk in practice)
blob = pickle.dumps(pipe)
manifest = {"name": "cancer-classifier", "version": "1.0.0", "sha256": hashlib.sha256(blob).hexdigest(),
            "python": platform.python_version(), "sklearn": sklearn.__version__,
            "input_schema": {"n_features": int(X.shape[1]), "feature_order": list(names[:3]) + ["..."]},
            "classes": {"0": "malignant", "1": "benign"}, "metrics": {"holdout_accuracy": round(float(pipe.score(X[400:], y[400:])), 4)}}
print(json.dumps(manifest, indent=1))

# 2) Load + verify: checksum, versions, golden inputs
def load_verified(blob, manifest, golden_X, golden_pred):
    assert hashlib.sha256(blob).hexdigest() == manifest["sha256"], "checksum mismatch - artifact corrupted or tampered"
    if manifest["sklearn"] != sklearn.__version__:
        print("WARNING: sklearn version differs from training")
    model = pickle.loads(blob)                                   # only because WE produced this blob
    assert np.array_equal(model.predict(golden_X), golden_pred), "golden-output test failed"
    return model
golden_X, golden_pred = X[400:405], pipe.predict(X[400:405])
model = load_verified(blob, manifest, golden_X, golden_pred)
print("\nreload OK, golden predictions match:", golden_pred.tolist())
tampered = blob[:-10] + b"0123456789"
try:
    load_verified(tampered, manifest, golden_X, golden_pred)
except AssertionError as e:
    print("tampered artifact rejected:", e)

# 3) The preprocessing bug: saving only the classifier
clf_only = pickle.loads(pickle.dumps(pipe[-1]))
print(f"\nholdout accuracy: full pipeline {pipe.score(X[400:], y[400:]):.3f} vs classifier without its scaler {clf_only.score(X[400:], y[400:]):.3f}")

# 4) Why untrusted pickles are dangerous: __reduce__ runs a function at load time
class Malicious:
    def __reduce__(self):
        return (print, ("!!! code executed during pickle.loads - this could have been os.system(...)",))
evil = pickle.dumps(Malicious())
pickle.loads(evil)

# 5) A 'safetensors-like' format: raw arrays + JSON header, no code
def save_tensors(arrays):
    header, offset, body = {}, 0, b""
    for k, a in arrays.items():
        b = np.ascontiguousarray(a, dtype=np.float64).tobytes()
        header[k] = {"shape": list(a.shape), "offsets": [offset, offset + len(b)]}
        offset += len(b)
        body += b
    h = json.dumps(header).encode()
    return len(h).to_bytes(8, "little") + h + body
def load_tensors(blob):
    n = int.from_bytes(blob[:8], "little")
    header = json.loads(blob[8:8 + n])
    data = blob[8 + n:]
    return {k: np.frombuffer(data[v["offsets"][0]:v["offsets"][1]]).reshape(v["shape"]) for k, v in header.items()}
lr = pipe[-1]
sc = pipe[0]
weights = {"coef": lr.coef_, "intercept": lr.intercept_, "scaler_mean": sc.mean_, "scaler_scale": sc.scale_}
w = load_tensors(save_tensors(weights))
logits = ((X[400:] - w["scaler_mean"]) / w["scaler_scale"]) @ w["coef"].T + w["intercept"]
print(f"\ndata-only format ({len(save_tensors(weights))} bytes) reproduces predictions:", bool(np.array_equal((logits[:, 0] > 0).astype(int), pipe.predict(X[400:]))))
```

## [mistakes] Common mistakes

- **Saving the model without its preprocessing**, tokenizer or label map.
- **Loading untrusted pickle/joblib/torch.load files** (use `weights_only=True`, safetensors, ONNX).
- **Version drift** between training and serving environments.
- **Forgetting `model.eval()`** (dropout/batch norm in training mode) after loading.
- **Not checking numerical parity** after ONNX/TorchScript export.
- **No checksum or manifest** — impossible to know what's deployed.

## [summary] Key takeaways

- Pick the format for the serving path: joblib/skops (sklearn), safetensors (PyTorch/HF), ONNX (portable inference), GGUF (local LLMs).
- Save the full inference pipeline plus a manifest (schema, labels, versions, metrics, hash).
- Never unpickle untrusted files; prefer data-only formats.
- Verify every load with checksums and golden-output tests.

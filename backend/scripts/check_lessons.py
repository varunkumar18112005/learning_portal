"""Validate lesson Markdown files and run their Python code blocks.

Usage:  python backend/scripts/check_lessons.py [slug ...]      (no args = all lessons)

Checks front-matter fields, quiz answers, `next`/prerequisite slugs, `::viz[...]` ids,
and executes every ```python block (skipping ones that import libraries that only run
locally, e.g. torch). Exits non-zero on any problem.
"""
from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONTENT = ROOT / "backend" / "content"
SECTION_RE = re.compile(r"^## \[(?P<key>[a-z_]+)\]\s*(?P<title>.+?)\s*$", re.MULTILINE)


def parse_lesson_file(path: Path) -> dict:
    """Same format as app.content_loader.parse_lesson_file (kept dependency-free)."""
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---"):
        raise ValueError("missing front-matter")
    _, fm, body = text.split("---", 2)
    meta = yaml.safe_load(fm) or {}
    matches = list(SECTION_RE.finditer(body))
    if not matches:
        raise ValueError("no sections found")
    meta["sections"] = [{"key": m["key"], "title": m["title"]} for m in matches]
    meta.setdefault("slug", path.stem)
    return meta

LOCAL_ONLY = re.compile(r"^\s*(import|from)\s+(torch|tensorflow|keras|transformers|cv2|xgboost|lightgbm|catboost|fastapi|flask|mlflow|langchain\w*|langgraph|llama_index|anthropic|openai|sentence_transformers|faiss|chromadb|shap|lime|docker|kubernetes|requests|httpx|pydantic|boto3|uvicorn|seaborn|plotly|pyspark|great_expectations|dvc|onnx|onnxruntime|kafka|airflow|prefect|nltk|spacy|gensim|PIL|skimage|ultralytics|peft|datasets|trl|bitsandbytes|vllm|ray|librosa|soundfile|psutil|redis|qdrant_client|pinecone|weaviate|mcp|tiktoken|evaluate|statsmodels|scipy)\b", re.M)
VIZ_IDS = set(re.findall(r'\{ id: "([a-z0-9-]+)"', (ROOT / "frontend/src/viz/registry.tsx").read_text(encoding="utf-8")))
CODE_RE = re.compile(r"```python\n(.*?)```", re.S)


def topic_slugs() -> set[str]:
    data = yaml.safe_load((CONTENT / "curriculum.yaml").read_text(encoding="utf-8"))
    out = set()
    for m in data["modules"]:
        for ch in m.get("chapters", []):
            for t in ch["topics"]:
                out.add(t.split("|")[0].strip() if isinstance(t, str) else t["slug"])
    return out


def check(path: Path, slugs: set[str]) -> list[str]:
    errs: list[str] = []
    try:
        meta = parse_lesson_file(path)
    except Exception as exc:
        return [f"parse error: {exc}"]
    if meta["slug"] not in slugs:
        errs.append(f"slug {meta['slug']} not in curriculum")
    for f in ("summary", "difficulty", "minutes", "quiz"):
        if not meta.get(f):
            errs.append(f"missing {f}")
    if meta.get("next") and meta["next"] not in slugs:
        errs.append(f"next '{meta['next']}' not in curriculum")
    for p in meta.get("prerequisites", []):
        if p not in slugs:
            errs.append(f"prerequisite '{p}' not in curriculum")
    for v in meta.get("visualizations", []) + re.findall(r"::viz\[([a-z0-9-]+)\]", path.read_text(encoding="utf-8")):
        if v not in VIZ_IDS:
            errs.append(f"unknown viz '{v}'")
    for i, q in enumerate(meta.get("quiz", [])):
        kind = q.get("kind", "mcq")
        if kind == "mcq" and not (isinstance(q.get("answer"), int) and 0 <= q["answer"] < len(q.get("options", []))):
            errs.append(f"quiz {i}: bad mcq answer")
        if kind == "numeric" and not isinstance(q.get("answer"), (int, float)):
            errs.append(f"quiz {i}: numeric answer missing")
    for p in meta.get("practice", []):
        if not {"q", "solution"} <= set(p):
            errs.append("practice item needs q and solution")
    for p in meta.get("interview", []):
        if not {"q", "a"} <= set(p):
            errs.append("interview item needs q and a")
    keys = [s["key"] for s in meta["sections"]]
    if len(keys) != len(set(keys)):
        errs.append("duplicate section keys")
    for key in ("overview", "mistakes", "summary"):
        if key not in keys:
            errs.append(f"section [{key}] is missing")
    simple = re.search(r"^## \[simple\].*?(?=^## \[|\Z)", path.read_text(encoding="utf-8"), re.S | re.M)
    if simple and not CODE_RE.search(simple[0]):
        errs.append("section [simple] has no program")
    for n, block in enumerate(CODE_RE.findall(path.read_text(encoding="utf-8"))):
        if LOCAL_ONLY.search(block):
            continue
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "snippet.py"
            f.write_text("import matplotlib\nmatplotlib.use('Agg')\n" + block, encoding="utf-8")
            try:
                r = subprocess.run([sys.executable, str(f)], capture_output=True, text=True, timeout=60, cwd=d)
            except subprocess.TimeoutExpired:
                errs.append(f"code block {n}: timeout")
                continue
            if r.returncode != 0:
                errs.append(f"code block {n} failed:\n{r.stderr.strip()[-600:]}")
    return errs


def main() -> int:
    slugs = topic_slugs()
    wanted = sys.argv[1:]
    paths = [CONTENT / "lessons" / f"{s}.md" for s in wanted] if wanted else sorted((CONTENT / "lessons").glob("*.md"))
    bad = 0
    for p in paths:
        errs = check(p, slugs)
        if errs:
            bad += 1
            print(f"✗ {p.stem}")
            for e in errs:
                print("   ", e)
        else:
            print(f"✓ {p.stem}")
    print(f"{len(paths) - bad}/{len(paths)} lessons OK")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

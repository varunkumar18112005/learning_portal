---
slug: virtual-environments
summary: Virtual environments give each project its own isolated Python and package versions. With venv, pip, uv or conda plus pinned dependencies, your training code runs the same on your laptop, a colleague's machine, CI and a GPU server.
difficulty: beginner
minutes: 30
prerequisites: [modules-packages]
visualizations: []
next: type-hints
tags: [python, virtual environments, venv, pip, uv, conda, dependencies, reproducibility]
practice:
  - q: "Write the commands to create a virtual environment, activate it (Linux/macOS and Windows), install requirements and freeze exact versions."
    solution: "python -m venv .venv\nsource .venv/bin/activate        # Linux/macOS\n.venv\\Scripts\\activate           # Windows (PowerShell: .venv\\Scripts\\Activate.ps1)\npip install -r requirements.txt\npip freeze > requirements.lock.txt"
  - q: "Your code works locally but fails in CI with an AttributeError inside pandas. What's the likely cause and fix?"
    solution: "Different pandas versions: local has an older/newer version than CI because dependencies weren't pinned. Fix: pin versions with a lock file (pip freeze, pip-tools, uv lock, poetry lock) and install from it in CI; record the Python version too."
  - q: "Why shouldn't you commit the .venv folder to git?"
    solution: "It's large, platform-specific (contains compiled binaries and absolute paths) and fully reproducible from the dependency files. Commit pyproject.toml / requirements files and the lock file instead, and add .venv/ to .gitignore."
interview:
  - q: "Why use virtual environments?"
    a: "Different projects need different, often incompatible, package versions (e.g. one needs torch 2.1, another 2.4). Installing everything into the system Python causes conflicts and can break OS tools. A virtual environment is an isolated directory with its own interpreter link and site-packages, so each project's dependencies are independent and reproducible, and you can delete and recreate it any time."
  - q: "How do you make an ML project's environment reproducible?"
    a: "Declare direct dependencies (pyproject.toml), generate a lock file with exact versions and hashes (uv lock, pip-tools, poetry), pin the Python version, and install from the lock in CI and production. For system-level dependencies (CUDA, cuDNN, compilers) use conda environments or, better, Docker images with a pinned base image. Record the environment alongside experiment results (e.g. MLflow logs the requirements)."
quiz:
  - kind: mcq
    prompt: "python -m venv .venv creates:"
    options: ["A Docker container", "An isolated Python environment in the .venv folder", "A Git branch", "A conda channel"]
    answer: 1
    explanation: "With its own site-packages."
  - kind: mcq
    prompt: "pip freeze outputs:"
    options: ["Only your direct dependencies", "Every installed package with its exact version", "The Python version", "Security vulnerabilities"]
    answer: 1
    explanation: "Including transitive dependencies."
  - kind: mcq
    prompt: "Which tool manages non-Python dependencies like CUDA libraries most directly?"
    options: ["pip", "venv", "conda (or Docker)", "pytest"]
    answer: 2
    explanation: "conda packages include compiled system libraries; Docker captures the whole OS."
  - kind: mcq
    prompt: "Inside an active venv, sys.prefix differs from sys.base_prefix because:"
    options: ["Python is reinstalled", "The environment directory is a separate prefix pointing at the base interpreter", "Packages are encrypted", "It never differs"]
    answer: 1
    explanation: "That's how code can detect it's in a venv."
---

## [overview] What are virtual environments?

A **virtual environment** is an isolated Python installation for one project: its own `python` executable (linked to a base interpreter) and its own `site-packages` folder where `pip install` puts packages.

```text
python -m venv .venv                  # create
source .venv/bin/activate             # activate (Linux/macOS)
.venv\Scripts\activate                # activate (Windows)
pip install numpy pandas scikit-learn
pip freeze > requirements.txt         # record exact versions
deactivate
```

Tools:

| Tool | What it does |
|---|---|
| `venv` + `pip` | built-in; the baseline |
| **uv** | very fast all-in-one: venvs, installs, lock files, Python versions |
| pip-tools | compiles `requirements.in` into a pinned `requirements.txt` |
| poetry / pdm / hatch | project management with lock files |
| **conda / mamba** | environments with non-Python packages (CUDA, MKL, compilers) |
| pyenv | install and switch Python versions |

## [why] Why this matters for AI engineers

- ML stacks are fragile: `torch`, CUDA, `transformers`, `numpy` and `pandas` versions must be compatible. One global environment for all projects inevitably breaks.
- **Reproducibility**: a model's results depend on library versions (different defaults, bug fixes, numerics).
- **Deployment**: the production container must have exactly the versions you trained and tested with.
- **Collaboration and CI**: teammates and pipelines must recreate your environment from files, not instructions.

## [intuition] The intuition

Each project gets its own toolbox. Your NLP project's toolbox has hammer version 2; your legacy project needs hammer version 1. Keeping one shared toolbox means someone eventually swaps the hammer and breaks the other project. A **lock file** is the inventory list that lets anyone rebuild an identical toolbox.

## [technical] How it works

### What a venv is

A directory containing:
- `pyvenv.cfg` pointing at the base interpreter,
- `bin/` (`Scripts\` on Windows) with `python`, `pip` and activation scripts,
- `lib/pythonX.Y/site-packages/` for installed packages.

Activation just puts its `bin/` first on `PATH`. You can skip activation and call `.venv/bin/python` directly (common in scripts and CI). Inside the environment, `sys.prefix` points to it while `sys.base_prefix` points to the base installation.

### Direct vs locked dependencies

- **Direct dependencies** (what you import): `pandas>=2.0`, declared in `pyproject.toml` or `requirements.in`.
- **Lock file**: every package (including transitive ones) at an exact version, ideally with hashes: `uv.lock`, `poetry.lock`, or a pip-compiled `requirements.txt`.

Install from the lock file in CI and production; update it deliberately.

### uv workflow (modern, fast)

```text
uv init                      # create pyproject.toml
uv add pandas scikit-learn   # add deps, update uv.lock, sync .venv
uv run python train.py       # run inside the project environment
uv sync --frozen             # CI: install exactly what's locked
```

### GPU stacks

PyTorch wheels are built for specific CUDA versions (e.g. installing from the `cu121` index). Conda or Docker images (e.g. `pytorch/pytorch:<version>-cuda12.1-cudnn8-runtime`) bundle compatible CUDA libraries. Check with `torch.cuda.is_available()` and `torch.version.cuda`.

### Jupyter kernels

Notebooks run in a kernel tied to one environment. Register the venv as a kernel (`python -m ipykernel install --user --name myproj`) or you'll install packages into one environment and import from another.

### Good practices

- One environment per project, created in the project folder (`.venv/`), git-ignored.
- Pin the Python version (`requires-python`, `.python-version`).
- Commit `pyproject.toml` + lock file; never commit the environment.
- Rebuild environments from scratch occasionally to catch undeclared dependencies.
- For deployment, build a Docker image from the lock file.

## [simple] A simple program to start with

Two projects may need different versions of the same package. Give each project its own box.

```python
project_a = {"pandas": "1.5"}
project_b = {"pandas": "2.2"}

print("Project A uses pandas", project_a["pandas"])
print("Project B uses pandas", project_b["pandas"])

project_b["pandas"] = "2.3"               # upgrade only B
print("A is still on", project_a["pandas"])
```

```output
Project A uses pandas 1.5
Project B uses pandas 2.2
A is still on 1.5
```

**What it does:** Each dictionary is like a virtual environment. An upgrade in project B does not break project A.

## [example] Worked example: "works on my machine"

A teammate's training run gives different accuracy and a deprecation warning.

1. Compare `pip freeze` outputs: they have `scikit-learn 1.5`, you have `1.3`. A default changed between versions.
2. Fix: declare `scikit-learn>=1.3,<1.6` in `pyproject.toml`, generate a lock file, commit it.
3. Everyone runs `uv sync` (or `pip install -r requirements.lock.txt`); CI installs from the same lock.
4. The experiment tracker logs the lock file with each run, so any result can be traced back to its exact environment.

## [python] Commands and programs

Virtual environments are managed with **terminal commands**, so type these in your own terminal, not in the browser.

### Create, activate and use an environment

```bash
python -m venv .venv                 # create it, once per project

.venv\Scripts\activate               # turn it on (Windows)
source .venv/bin/activate            # turn it on (macOS and Linux)

pip install pandas                   # installs only inside this project
pip list                             # see what is installed
deactivate                           # turn it off
```

### Share the exact versions with others

```bash
pip freeze > requirements.txt        # you: save the list of versions
pip install -r requirements.txt      # a teammate: install the same versions
```

### Check whether you are inside one

This program runs anywhere, including here in the browser.

```python
import sys

print("Python version:", sys.version.split()[0])
print("Inside a virtual environment:", sys.prefix != sys.base_prefix)
```

### Check which version of a package you have

```python
from importlib.metadata import PackageNotFoundError, version

for name in ["pip", "numpy", "pandas"]:
    try:
        print(name, version(name))
    except PackageNotFoundError:
        print(name, "is not installed here")
```

Your output depends on what is installed where you run it. That difference between computers is the reason virtual environments exist.

## [mistakes] Common mistakes

- **Installing into the global/system Python** (or with `sudo pip`).
- **Forgetting to activate** the environment, so `pip` installs elsewhere — use `python -m pip` to be sure it matches `python`.
- **Unpinned dependencies** in production.
- **Committing `.venv/`** to git.
- **Jupyter kernel pointing at a different environment** from the terminal.
- **Mixing conda and pip carelessly** in one environment (install conda packages first, then pip).

## [summary] Key takeaways

- A virtual environment isolates a project's interpreter and packages.
- Declare direct dependencies; lock exact versions; install from the lock in CI and production.
- `venv` + `pip` is the baseline; `uv` is fast and modern; conda/Docker handle CUDA and system libraries.
- Never commit the environment itself; commit the files that recreate it.

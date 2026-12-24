---
slug: modules-packages
summary: Modules and packages organise Python code into importable files and folders. Understanding imports, __init__.py, __name__ == "__main__", relative imports, and pyproject-based packaging turns notebook experiments into maintainable, installable ML projects.
difficulty: intermediate
minutes: 35
prerequisites: [python-functions]
visualizations: []
next: virtual-environments
tags: [python, modules, packages, imports, pyproject, project structure, __main__]
practice:
  - q: "What is the purpose of `if __name__ == '__main__':` in a script?"
    solution: "Code under it runs only when the file is executed directly (python train.py), not when it's imported as a module (import train). This lets a file both define reusable functions and act as a script without side effects on import."
  - q: "Design a package layout for an ML project with data loading, models, training and an API."
    solution: "project/\n  pyproject.toml\n  src/mlproj/\n    __init__.py\n    data.py\n    features.py\n    models.py\n    train.py      (with a main() entry point)\n    api.py\n  tests/\n    test_data.py\n    test_models.py\n  configs/\n  notebooks/\nInstall with pip install -e . so tests and notebooks import mlproj."
  - q: "You get ModuleNotFoundError: No module named 'mlproj' when running pytest from the repo root. List two fixes."
    solution: "Install the project in editable mode (pip install -e .) so it's on sys.path; or configure pytest's pythonpath (e.g. pythonpath = ['src'] in pyproject's [tool.pytest.ini_options]). Avoid sys.path hacks inside code."
interview:
  - q: "What's the difference between a module and a package?"
    a: "A module is a single .py file whose top-level names (functions, classes, variables) can be imported. A package is a directory of modules (traditionally containing __init__.py) that forms a namespace, allowing dotted imports like mlproj.models.cnn. __init__.py runs on import and can expose a curated public API. Distribution packages (what pip installs) bundle one or more import packages with metadata from pyproject.toml."
  - q: "What happens when you import a module, and why can circular imports fail?"
    a: "Python searches sys.path for the module, executes its top-level code once, and caches the module object in sys.modules; later imports reuse it. With circular imports (a imports b, b imports a), one module is only partially initialised when the other tries to use its names, causing ImportError or AttributeError. Fixes: restructure shared code into a third module, import inside functions, or import the module rather than names from it."
quiz:
  - kind: mcq
    prompt: "A module's top-level code runs:"
    options: ["Every time it's imported", "Once, on first import (then cached in sys.modules)", "Never", "Only under __main__"]
    answer: 1
    explanation: "Re-imports reuse the cached module."
  - kind: mcq
    prompt: "from .utils import helper is a:"
    options: ["Absolute import", "Relative import within a package", "Wildcard import", "Syntax error"]
    answer: 1
    explanation: "The dot means the current package."
  - kind: mcq
    prompt: "Why avoid `from module import *`?"
    options: ["It's slower", "It pollutes the namespace and hides where names come from", "It doesn't work in packages", "It imports private names"]
    answer: 1
    explanation: "Explicit imports are clearer and safer."
  - kind: mcq
    prompt: "pip install -e . does what?"
    options: ["Exports the environment", "Installs the current project in editable mode, so code changes take effect without reinstalling", "Encrypts the package", "Installs only dependencies"]
    answer: 1
    explanation: "Common during development."
---

## [overview] What are modules and packages?

- A **module** is a `.py` file. Its functions, classes and variables can be imported elsewhere.
- A **package** is a directory of modules (usually with an `__init__.py`), giving a dotted namespace like `mlproj.models`.
- A **distribution** (what `pip install` installs) bundles packages with metadata, defined in `pyproject.toml`.

```pysnippet
import math                         # a standard-library module
import numpy as np                  # a third-party package, aliased
from pathlib import Path            # import a specific name
from mlproj.models import build_model   # your own package
```

## [why] Why this matters for AI engineers

- Moving from **notebooks to production** means splitting code into modules that can be imported, tested and reused by training scripts, APIs and batch jobs.
- **Reproducible projects** need a clear layout and a `pyproject.toml` declaring dependencies.
- **Import errors** (`ModuleNotFoundError`, circular imports, name clashes like a file called `torch.py`) are daily friction until you understand how imports work.
- Serving models (FastAPI apps, workers) requires your code to be importable as a package.

## [intuition] The intuition

Modules are chapters; packages are volumes; the distribution is the published book series. Instead of one 5,000-line notebook (a book with no chapters), you organise code so anyone can say "give me the `models` chapter of the `mlproj` volume" and get exactly that.

## [technical] How it works

### How `import` works

1. Check `sys.modules` (cache). If present, reuse it.
2. Otherwise search `sys.path` (the script's directory, `PYTHONPATH`, the environment's site-packages).
3. Execute the module's top-level code **once** and cache the module object.

Consequence: expensive work at module top level (loading a model, reading files) runs on import. Put it in functions.

### Import styles

```pysnippet
import numpy as np                        # module alias (conventional for numpy, pandas)
from collections import Counter           # specific name
from mlproj.data import load_dataset      # absolute import (preferred)
from .features import add_features        # relative import inside a package
```

Avoid `from x import *`. Order imports: standard library, third-party, local (tools like `ruff`/`isort` enforce this).

### `__name__ == "__main__"`

```pysnippet
def main():
    ...

if __name__ == "__main__":
    main()
```

When run as `python train.py`, `__name__` is `"__main__"`; when imported, it's the module name. `python -m mlproj.train` runs a module inside a package correctly (with package-relative imports working).

### `__init__.py`

Marks a directory as a regular package and runs on import. Use it to expose a clean public API (`from .models import build_model`) and set `__all__`. Keep it light — heavy imports there slow every import of the package.

### Project layout (src layout)

```text
mlproj/
├── pyproject.toml
├── README.md
├── src/
│   └── mlproj/
│       ├── __init__.py
│       ├── data.py
│       ├── features.py
│       ├── models.py
│       ├── train.py
│       └── api.py
├── tests/
├── configs/
└── notebooks/
```

### pyproject.toml

```text
[project]
name = "mlproj"
version = "0.1.0"
requires-python = ">=3.10"
dependencies = ["numpy>=1.26", "pandas>=2.0", "scikit-learn>=1.4"]

[project.optional-dependencies]
dev = ["pytest", "ruff"]

[project.scripts]
mlproj-train = "mlproj.train:main"

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"
```

`pip install -e ".[dev]"` installs the project in editable mode with dev tools; `mlproj-train` becomes a command.

### Common import problems

- **Shadowing**: a local file named `random.py`, `json.py` or `torch.py` hides the real module.
- **Circular imports**: move shared code into a separate module or import inside functions.
- **Running files inside packages directly** (`python src/mlproj/train.py`) breaks relative imports; use `python -m mlproj.train`.
- **Notebooks not seeing your code**: install the package in editable mode in the same environment as the kernel.

## [simple] A simple program to start with

A module is a file with ready-made code. You `import` it to use it.

```python
import math
import random

print(math.sqrt(16))
random.seed(1)
print(random.randint(1, 6))
```

```output
4.0
2
```

**What it does:** `math` and `random` come with Python. The dot means "from this module": `math.sqrt` is the `sqrt` function inside `math`.

## [example] Worked example: from notebook to package

A notebook has cells for loading data, feature engineering, training and evaluation.

1. Move each into functions in `data.py`, `features.py`, `models.py`, `evaluate.py`.
2. Add `train.py` with a `main()` that reads a config and calls them, guarded by `if __name__ == "__main__":`.
3. Declare dependencies in `pyproject.toml`; `pip install -e .`.
4. The notebook becomes `from mlproj.features import add_features` — exploration stays in notebooks, logic lives in tested modules.
5. The FastAPI app imports the same `features` module, guaranteeing training and serving use identical preprocessing.

## [python] Programs for modules and packages

### Import a module that comes with Python

```python
import math
from datetime import date

print(math.sqrt(49))
print(math.pi)
print(date(2025, 1, 26).strftime("%d %B %Y"))
```

```output
7.0
3.141592653589793
26 January 2025
```

`import math` brings in the whole module. `from datetime import date` brings in one name.

### Give a module a short name

```python
import statistics as st

print(st.mean([10, 20, 30]))
print(st.median([5, 1, 9]))
```

```output
20
5
```

`as st` gives the module a shorter name, so you can write `st.mean` in place of `statistics.mean`.

### Make and use your own module

A module is just a `.py` file. This program first creates the file, then imports it. In your own project you would type the two files yourself.

```python
import sys
from pathlib import Path

# File 1: shop.py
Path("shop.py").write_text('''
TAX = 18

def add_tax(price):
    return price + price * TAX / 100
''')

sys.path.insert(0, ".")     # look for modules in this folder

# File 2: main.py
import shop

print(shop.TAX)
print(shop.add_tax(200))
```

```output
18
236.0
```

### Make a package

A package is a folder of modules with an `__init__.py` file.

```python
import sys
from pathlib import Path

folder = Path("school")
folder.mkdir(exist_ok=True)
(folder / "__init__.py").write_text("")
(folder / "marks.py").write_text('''
def average(marks):
    return sum(marks) / len(marks)
''')
(folder / "people.py").write_text('''
def greet(name):
    return "Hello " + name
''')

sys.path.insert(0, ".")

from school.marks import average
from school import people

print(average([70, 80, 90]))
print(people.greet("Asha"))
```

```output
80.0
Hello Asha
```

`school` is the folder, and `marks` and `people` are files inside it. `from school.marks import average` means: from the file `marks` in the folder `school`, take `average`.

### Run code only when the file is started directly

```python
def add(a, b):
    return a + b

if __name__ == "__main__":
    print("started directly")
    print(add(2, 3))
```

```output
started directly
5
```

When another file imports this one, the part under `if __name__ == "__main__":` is skipped.

### See what a module offers

```python
import random

names = [name for name in dir(random) if not name.startswith("_")]
print("choice" in names, "shuffle" in names)
print(random.choice.__doc__)
```

```output
True True
Choose a random element from a non-empty sequence.
```

`dir` lists all the names in a module, and `__doc__` shows the short description of a function.

## [mistakes] Common mistakes

- **Naming files after libraries** (`numpy.py`, `torch.py`, `random.py`).
- **Heavy work at import time** (loading models, reading data) slowing every import and test.
- **`sys.path.append` hacks** instead of installing the package.
- **Running package modules as scripts** instead of `python -m`.
- **Circular imports** between tightly coupled modules.
- **Wildcard imports** that hide where names come from.

## [summary] Key takeaways

- A module is a file; a package is a directory of modules; a distribution is installed with pip.
- Imports search `sys.path`, execute modules once and cache them in `sys.modules`.
- Use `if __name__ == "__main__":` for script entry points and `python -m` to run package modules.
- Use a src layout with `pyproject.toml` and `pip install -e .` to turn experiments into maintainable projects.

---
slug: git
summary: Git tracks every change to your code so you can experiment safely, collaborate through branches and pull requests, and reproduce exactly the code that trained a model. Learn the mental model (commits, branches, remotes), the daily commands, and how ML projects handle data and large files.
difficulty: beginner
minutes: 40
prerequisites: []
visualizations: []
next: linux
tags: [git, github, version control, branches, commits, pull requests, merge, rebase, gitignore]
practice:
  - q: "Write the commands to start a feature branch, commit a change, and push it to GitHub to open a pull request."
    solution: "git switch -c feature/add-metrics\n# edit files\ngit add src/metrics.py tests/test_metrics.py\ngit commit -m \"Add precision/recall metrics\"\ngit push -u origin feature/add-metrics\n# then open a PR on GitHub (or: gh pr create)"
  - q: "You accidentally committed a .env file with an API key and pushed it. What should you do?"
    solution: "Treat the key as compromised: revoke/rotate it immediately at the provider. Then remove the file (git rm --cached .env), add .env to .gitignore, commit, and if needed purge it from history (git filter-repo or BFG) and force-push — but rotation is the essential step, since the secret may already be copied."
  - q: "What should an ML project's .gitignore contain?"
    solution: "Virtual environments (.venv/), caches (__pycache__/, .pytest_cache/, .ipynb_checkpoints/), secrets (.env), large data (data/raw/, *.parquet unless tracked by DVC), model artifacts (checkpoints/, *.pt, *.safetensors), experiment outputs (mlruns/, wandb/, outputs/), and OS/editor files (.DS_Store, .vscode/)."
interview:
  - q: "Explain merge vs rebase."
    a: "Both integrate changes from one branch into another. Merge creates a merge commit joining the histories, preserving exactly what happened (non-destructive). Rebase replays your commits on top of the target branch, producing a linear history but rewriting commit IDs — fine for local/private branches, dangerous for shared branches others have based work on. Many teams rebase feature branches locally and merge (or squash-merge) via pull requests."
  - q: "How do you make an ML experiment reproducible from the code side?"
    a: "Commit all code and configs before running, record the commit hash (and whether the working tree was dirty) with every experiment, pin dependencies with a committed lock file, version data with DVC or dataset IDs/hashes, fix random seeds, and tag the commit that produced a released model (git tag model-v1.2). Experiment trackers like MLflow and W&B log the git commit automatically."
quiz:
  - kind: mcq
    prompt: "git add file.py does what?"
    options: ["Commits the file", "Stages the file's current changes for the next commit", "Pushes to GitHub", "Creates a branch"]
    answer: 1
    explanation: "The staging area collects changes for a commit."
  - kind: mcq
    prompt: "A branch in Git is:"
    options: ["A full copy of the repository", "A movable pointer to a commit", "A remote server", "A tag that never moves"]
    answer: 1
    explanation: "Cheap to create and switch."
  - kind: mcq
    prompt: "git pull is roughly equivalent to:"
    options: ["git push + git fetch", "git fetch + git merge (or rebase)", "git clone", "git commit + git push"]
    answer: 1
    explanation: "Download remote changes, then integrate them."
  - kind: mcq
    prompt: "Large datasets and model weights are best handled with:"
    options: ["Committing them directly", "Git LFS, DVC or external storage with pointers in Git", "Email", "git stash"]
    answer: 1
    explanation: "Git is designed for text-sized files."
  - kind: mcq
    prompt: "Which command safely undoes a pushed commit by creating a new commit?"
    options: ["git reset --hard", "git revert <commit>", "git rm", "git checkout -- ."]
    answer: 1
    explanation: "Revert doesn't rewrite shared history."
---

## [overview] What is Git?

**Git** is a distributed **version control system**: it records snapshots of your project over time so you can see what changed, when, by whom and why — and go back to any version. **GitHub** (and GitLab, Bitbucket) host Git repositories online and add collaboration tools: pull requests, code review, issues and CI.

Core concepts:

| Concept | Meaning |
|---|---|
| Repository | the project plus its full history (`.git/` folder) |
| Commit | a snapshot of all tracked files, with a message, author and parent(s) |
| Working tree / staging area | your current files / changes selected for the next commit |
| Branch | a movable pointer to a commit — a line of development |
| `HEAD` | the commit/branch you currently have checked out |
| Remote (`origin`) | another copy of the repo, e.g. on GitHub |
| Pull request | a proposal to merge one branch into another, with review |

## [why] Why this matters for AI engineers

- **Experiment safely**: try a new architecture on a branch; throw it away or merge it.
- **Reproducibility**: every trained model should be traceable to an exact commit of code and config.
- **Collaboration**: code review via pull requests catches bugs and leakage; CI runs tests on every change.
- **Deployment**: CI/CD pipelines build and deploy from Git (tags and main branches).
- **Notebooks, configs, prompts and evaluation sets** benefit from versioning too — prompts are code.

## [intuition] The intuition

Git is a save-game system with a family tree. Each commit is a save point. A branch is a bookmark on the latest save of one storyline. You can start a new storyline from any save (branch), switch between them, and later combine storylines (merge). Because every save point is kept, nothing committed is ever truly lost.

## [technical] How it works

### The daily workflow

```bash
git clone https://github.com/org/project.git
git switch -c feature/better-tokenizer     # new branch
# ... edit files ...
git status                                 # what changed?
git diff                                   # see line-by-line changes
git add src/tokenizer.py                   # stage
git commit -m "Handle unicode normalisation in tokenizer"
git push -u origin feature/better-tokenizer
# open a pull request, get review, merge
git switch main && git pull                # update local main
```

### Inspecting history

`git log --oneline --graph`, `git show <commit>`, `git blame file.py` (who changed each line), `git diff main...feature` (what the branch adds).

### Integrating branches

- **Merge**: `git merge feature` — creates a merge commit if histories diverged.
- **Rebase**: `git rebase main` — replays your commits on top of main for linear history; don't rebase commits others already use.
- **Squash merge** (on GitHub): combines a PR's commits into one on main.
- **Conflicts**: Git marks conflicting regions (`<<<<<<<`, `=======`, `>>>>>>>`); edit to the correct result, `git add`, continue.

### Undoing things

| Situation | Command |
|---|---|
| discard unstaged changes to a file | `git restore file.py` |
| unstage a file | `git restore --staged file.py` |
| fix the last (unpushed) commit | `git commit --amend` |
| undo a pushed commit safely | `git revert <sha>` |
| move a branch back (local only!) | `git reset --hard <sha>` |
| park work temporarily | `git stash` / `git stash pop` |
| find "lost" commits | `git reflog` |

### What Git stores

Git is a content-addressed store: each file version (blob), directory (tree) and commit is identified by a hash of its content. Same content → same hash. That's why history is tamper-evident and why identical files are stored once.

### .gitignore and secrets

Never commit secrets (`.env`, API keys, credentials) or large generated artifacts. Use `.gitignore`, environment variables and secret managers. Pre-commit hooks (e.g. secret scanners, linters) catch mistakes before they're committed.

### Large files and data

Git handles text well and large binaries badly. For datasets and model weights use **Git LFS** (pointers in Git, content on a server), **DVC** (data versioning with remote storage, pipelines) or a model registry / Hugging Face Hub, and keep only small samples or metadata in Git.

### Notebooks

`.ipynb` files are JSON with embedded outputs, which make diffs noisy. Strip outputs before committing (`nbstripout`), use `jupytext` to pair notebooks with `.py` files, and move reusable logic into modules.

### Good commit practice

Small, focused commits; messages that say *why* ("Fix leakage: fit scaler on train only"); one logical change per pull request; tests passing before merging.

## [simple] A simple program to start with

Git saves a picture of your project each time you commit, so you can go back.

```python
commits = []

def commit(message, text):
    commits.append((message, text))

commit("Start the story", "Once upon a time")
commit("Add a cat", "Once upon a time there was a cat")

for message, text in reversed(commits):
    print("-", message)

print("Go back to the first one:", commits[0][1])
```

```output
- Add a cat
- Start the story
Go back to the first one: Once upon a time
```

**What it does:** Each commit has a message and the content at that time. This small program shows the idea; the real commands are in the next part.

## [example] Worked example: tracing a model regression

The production model's accuracy dropped after the last deploy.

1. The model registry entry for v1.8 records commit `a1b2c3d`; v1.7 recorded `9f8e7d6`.
2. `git log --oneline 9f8e7d6..a1b2c3d` lists 14 commits between them.
3. `git diff 9f8e7d6 a1b2c3d -- src/features.py` shows a changed date-parsing line.
4. `git bisect start a1b2c3d 9f8e7d6`, then mark each tested commit good/bad; Git binary-searches to the exact commit that broke the evaluation (about 4 steps for 14 commits).
5. Fix on a branch, add a regression test, open a PR, and tag the new release.

Without commit hashes recorded with models, this investigation would be guesswork.

## [python] Practice in your terminal

Git is a command-line tool, so type these commands in a terminal, one part after another. You will create a small project and see every step.

### 1. Start a repository and make the first commit

```bash
git init -q -b main shop
cd shop
echo "price = 100" > shop.py
git add shop.py
git commit -q -m "Add the price"
git log --oneline
```

```output
5268fe8 Add the price
```

`git add` chooses what goes into the next commit. `git commit` saves it. The code in front of the message identifies the commit, and yours will be different.

### 2. Change something and look at the difference

```bash
echo "tax = 18" >> shop.py
git status --short
git diff
```

```output
 M shop.py
diff --git a/shop.py b/shop.py
index f7e1494..4a9b09f 100644
--- a/shop.py
+++ b/shop.py
@@ -1 +1,2 @@
 price = 100
+tax = 18
```

`M` means modified. In the diff, a line starting with `+` was added.

### 3. Save the change

```bash
git add shop.py
git commit -q -m "Add tax"
git log --oneline
```

```output
e33c744 Add tax
5268fe8 Add the price
```

Every change follows the same two steps: `git add`, then `git commit`. The newest commit is at the top.

### 4. Try an idea on a branch

```bash
git switch -q -c discount
echo "discount = 10" >> shop.py
git commit -q -am "Add discount"
git switch -q main
cat shop.py
```

```output
price = 100
tax = 18
```

Back on `main` the discount is not there. Your idea stays on its own branch until you merge it.

### 5. Merge the branch

```bash
git merge -q discount
cat shop.py
git log --oneline
```

```output
price = 100
tax = 18
discount = 10
7832469 Add discount
e33c744 Add tax
5268fe8 Add the price
```

`git merge` brings the changes from `discount` into `main`, so the last line is there now.

### 6. Undo a change you have not committed

```bash
echo "oops" >> shop.py
git restore shop.py
cat shop.py
```

```output
price = 100
tax = 18
discount = 10
```

`git restore` brings the file back to the last commit, so "oops" is gone.

### 7. Undo a commit safely

```bash
git revert --no-edit HEAD > /dev/null
cat shop.py
git log --oneline
```

```output
price = 100
tax = 18
ce87333 Revert "Add discount"
7832469 Add discount
e33c744 Add tax
5268fe8 Add the price
```

`git revert` adds a **new** commit that undoes the old one, so nothing is lost.

### 8. Share your work

```bash
git remote add origin https://github.com/your-name/shop.git
git push -u origin main       # send your commits
git pull                      # get commits from others
```

`push` sends your commits to GitHub. `pull` brings the commits of other people to you.

## [mistakes] Common mistakes

- **Committing secrets, datasets, checkpoints or virtual environments.**
- **Huge commits with vague messages** ("update", "fix stuff").
- **Rewriting shared history** (`push --force` to `main`, rebasing others' commits).
- **Training models from uncommitted code**, making results irreproducible.
- **Long-lived branches** that diverge and cause painful merges.
- **Committing notebooks with large outputs**, bloating the repo.

## [summary] Key takeaways

- Git records snapshots (commits); branches are cheap pointers for parallel work.
- Daily loop: branch → edit → `add` → `commit` → `push` → pull request → merge.
- Undo with `restore`, `revert`, `stash`, `reflog`; avoid rewriting shared history.
- Keep secrets and large artifacts out of Git; use LFS/DVC for data and record commit hashes with every model.

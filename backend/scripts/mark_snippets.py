"""Mark ```python blocks outside the '## [python]' section as ```pysnippet (illustrative, not runnable).

Usage: python backend/scripts/mark_snippets.py slug1 slug2 ...
"""
import pathlib, re, sys

LESSONS = pathlib.Path(__file__).resolve().parents[1] / "content" / "lessons"
for slug in sys.argv[1:]:
    path = LESSONS / f"{slug}.md"
    out, section, changed = [], None, 0
    for line in path.read_text(encoding="utf-8").splitlines(keepends=True):
        m = re.match(r"## \[([a-z0-9-]+)\]", line)
        if m:
            section = m.group(1)
        if line.rstrip() == "```python" and section not in (None, "python"):
            line = line.replace("```python", "```pysnippet"); changed += 1
        out.append(line)
    path.write_text("".join(out), encoding="utf-8")
    print(f"{slug}: {changed} block(s) marked as snippets")

"""examples/echo-demo is what `ws new` and the README's worked example
leave: rebuilding it from this package must reproduce its tracked files.

The expected values are the committed files themselves; they are kept
from going stale by this test, not derived from the code under test.
Only the build-specific values differ (the commit, the build hash, the
time and the installed versions), and those are compared by structure.

One value in steps.json depends on thread timing: an analyse step's key
is digest(resolved config, sha256 of the run's sink), and the run writes
rows as its 8 workers return them, so a loaded machine can write the same
rows in another order (seen: 4 of 8 rebuilds under CPU load gave other
analyse keys, the run key unchanged).  That key is checked against its
definition on the sink this rebuild wrote, and the sink's rows, in any
order, against those behind the committed keys."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

from support.gitrepos import PACKAGE, clean_env, git, ws

from evalcore.core.spec import digest, file_sha256

REPO = PACKAGE.parent
DEMO = REPO / "examples" / "echo-demo"
EXAMPLE_FILES = ("configs/config.py", "make_tasks.py")
BUILD_SPECIFIC = ("build.json", "configs/SOURCE.json")
# sha256 of the run sink's lines sorted: the rows of the rebuild whose
# steps.json equals the committed one byte for byte (written out 7 Dec 2026)
ROWS_SORTED_SHA256 = ("6d8cc785d52019cc12ff38874089e578"
                      "0236b4822a602cbcbea61eca93601987")


def tracked(root: Path) -> list[str]:
    out = git(REPO, "ls-files", "--", str(root.relative_to(REPO)))
    return sorted(Path(p).relative_to(root.relative_to(REPO)).as_posix()
                  for p in out.splitlines())


def test_echo_demo_is_reproduced(tmp_path):
    repo = tmp_path / "repos" / "evalcore"
    shutil.copytree(PACKAGE, repo / "evalcore",
                    ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(REPO / "configs", repo / "configs",
                    ignore=shutil.ignore_patterns("__pycache__"))
    git(repo, "init", "-q")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "copy")
    store, exp = tmp_path / "store", tmp_path / "echo-demo"
    p = ws("new", str(exp), "--code", f"evalcore={repo}@HEAD", "--template",
           "evalcore", store=store, cwd=tmp_path)
    assert p.returncode == 0, p.stderr
    for rel in EXAMPLE_FILES:
        shutil.copyfile(DEMO / rel, exp / rel)
    subprocess.run([sys.executable, "make_tasks.py"], cwd=exp, check=True,
                   env=clean_env())
    p = ws("run", str(exp), store=store, cwd=tmp_path)
    assert p.returncode == 0, p.stderr

    files = tracked(DEMO)
    made = sorted(q.relative_to(exp).as_posix() for q in exp.rglob("*")
                  if q.is_file() and not q.is_symlink()
                  and not {"code", "outputs", "__pycache__"}
                  & set(q.relative_to(exp).parts))
    assert made == files
    for rel in files:
        if rel not in (*BUILD_SPECIFIC, "steps.json"):
            assert (exp / rel).read_bytes() == (DEMO / rel).read_bytes(), rel

    # steps.json: everything but the analyse keys as committed
    old, new = (json.loads((d / "steps.json").read_text()) for d in (DEMO, exp))
    keys = {c: new[c]["analyse"].pop("key") for c in new}
    for c in old:
        old[c]["analyse"].pop("key")
    assert new == old
    # the rows: those behind the committed keys, in whatever order
    (run,) = {s["run"]["key"] for s in new.values()}
    sink = store / "steps" / f"evalcore.run-{run[:16]}" / "rows.jsonl"
    lines = sorted(sink.read_text().splitlines(keepends=True))
    assert hashlib.sha256("".join(lines).encode()).hexdigest() \
        == ROWS_SORTED_SHA256
    # each analyse key by its definition, on the sink this rebuild wrote
    for c, s in new.items():
        resolved = json.loads((DEMO / "resolved_configs"
                               / f"{c}-{s['analyse']['resolved']}"
                               / "config.json").read_text())
        assert keys[c] == digest({"config": resolved,
                                  "rows": file_sha256(sink)}), c

    old, new = (json.loads((d / "configs/SOURCE.json").read_text())
                for d in (DEMO, exp))
    assert {k: v for k, v in old.items() if k != "commit"} == {
        k: v for k, v in new.items() if k != "commit"}
    old, new = (json.loads((d / "build.json").read_text()) for d in (DEMO, exp))
    assert sorted(old) == sorted(new)
    assert old["history"] == new["history"] == []
    assert sorted(old["code"]) == sorted(new["code"]) == ["evalcore"]
    assert old["code"]["evalcore"]["packages"] == ["evalcore"]
    assert new["code"]["evalcore"]["packages"] == ["evalcore"]


def test_the_readme_shows_the_example_files():
    """The README's worked example (`<!-- file: ... -->` blocks, run by
    tests/test_workspace_example.py) and examples/echo-demo hold the same
    files, so the committed directory is the one the README describes."""
    readme = (REPO / "README.md").read_text()
    shown = dict(re.findall(r"<!-- file: (\S+) -->\n```\w*\n(.*?)```",
                            readme, re.DOTALL))
    assert sorted(shown) == ["config.py", "make_tasks.py"]
    assert shown["config.py"] == (DEMO / "configs/config.py").read_text()
    assert shown["make_tasks.py"] == (DEMO / "make_tasks.py").read_text()

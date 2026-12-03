"""The README's worked example of an experiment directory, run as written.

The files the README shows (`<!-- file: ... -->` blocks) are written out,
the commands it shows are run against a throwaway git repo holding this
package and its configs/ template, and every plan the README prints must
be what the run prints (timestamps masked).  By construction 10 of the
20 items are answered correctly, the two configs are one job (one run
key), and the 80% interval lies inside the 95% one."""

from __future__ import annotations

import csv
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from support.gitrepos import PACKAGE, clean_env, git

REPO = Path(__file__).resolve().parents[1]
README = (REPO / "README.md").read_text()
FILE = re.compile(r"<!-- file: (\S+) -->\n```\w*\n(.*?)```", re.DOTALL)
STAMP = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+00:00")


def printed(command: str) -> list[str]:
    """The output the README shows after `$ <command>` (one block each)."""
    blocks = re.findall(r"```\n\$ " + re.escape(command) + r"\n(.*?)```",
                        README, re.DOTALL)
    return blocks


def plan_lines(text: str) -> list[str]:
    return [STAMP.sub("<time>", ln.rstrip()) for ln in text.splitlines()
            if ln.strip() and not ln.startswith("[")]


@pytest.fixture
def example(tmp_path):
    files = dict(FILE.findall(README))
    assert sorted(files) == ["config.py", "make_tasks.py"]
    repo = tmp_path / "evalcore"
    shutil.copytree(PACKAGE, repo / "evalcore",
                    ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(REPO / "configs", repo / "configs",
                    ignore=shutil.ignore_patterns("__pycache__"))
    git(repo, "init", "-q")
    git(repo, "symbolic-ref", "HEAD", "refs/heads/main")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "copy")
    evals = tmp_path / "my-experiments"
    evals.mkdir()
    env = {k: v for k, v in clean_env().items()
           if k not in ("PYTHONPATH", "EVALCORE_IN_BUILD")}
    env["EVALCORE_STORE"] = str(tmp_path / "experiment-store")

    def ws(*args: str) -> str:
        p = subprocess.run([sys.executable, "-m", "evalcore", "ws", *args],
                           cwd=evals, env=env, capture_output=True, text=True,
                           timeout=300, check=False)
        assert p.returncode == 0, p.stderr
        return p.stdout

    ws("new", "experiments/echo-demo", "--code", f"evalcore={repo}@main",
       "--template", "evalcore")
    exp = evals / "experiments" / "echo-demo"
    (exp / "configs" / "config.py").write_text(files["config.py"])
    (tmp_path / "make_tasks.py").write_text(files["make_tasks.py"])
    subprocess.run([sys.executable, str(tmp_path / "make_tasks.py")], cwd=exp,
                   check=True)
    return ws, exp


def summary(exp: Path, config: str) -> dict[str, str]:
    f = exp / "outputs" / config / "analyse" / "rows.jsonl.analysis" / "summary.csv"
    (row,) = list(csv.DictReader(f.open()))
    return row


def test_the_readme_example_prints_what_the_readme_shows(example):
    ws, exp = example
    cmd = "python -m evalcore ws run experiments/echo-demo"
    dry, = printed(cmd + " --dry-run")
    first, after_edit = printed(cmd)

    assert plan_lines(ws("run", "experiments/echo-demo", "--dry-run")) \
        == plan_lines(dry)
    assert plan_lines(ws("run", "experiments/echo-demo")) == plan_lines(first)
    again = plan_lines(ws("run", "experiments/echo-demo"))
    assert [ln.split()[3] for ln in again[1:]] == ["done"] * 4

    # by construction: 10 of 20 items correct, two repeats each
    s95, s80 = summary(exp, "ci95"), summary(exp, "ci80")
    for s in (s95, s80):
        assert float(s["point"]) == 0.5
        assert (s["n_clusters"], s["n_rows"]) == ("20", "40")
    # a lower level gives a nested interval, the same point and se
    assert float(s95["lo"]) <= float(s80["lo"]) <= float(s80["hi"]) \
        <= float(s95["hi"])
    assert s95["se"] == s80["se"]
    # the README's table states these intervals
    assert (float(s95["lo"]), float(s95["hi"])) == (0.30, 0.70)
    assert (float(s80["lo"]), float(s80["hi"])) == (0.35, 0.65)

    cfg = exp / "configs" / "config.py"
    old = "LEVELS = (0.95, 0.80) "
    assert old in cfg.read_text()
    cfg.write_text(cfg.read_text().replace(old, "LEVELS = (0.95, 0.80, 0.50)"))
    assert plan_lines(ws("run", "experiments/echo-demo")) == plan_lines(after_edit)
    # one run in the store, three analyses
    store = exp.parents[2] / "experiment-store" / "steps"
    kinds = sorted(p.name.split("-")[0] for p in store.iterdir())
    assert kinds == ["evalcore.analyse"] * 3 + ["evalcore.run"]

"""Throwaway git repos for the build and export tests.

Every git call drops the repository variables a git hook exports, so the
suite run from the pre-commit hook acts on these repos only."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from evalcore.provenance import GIT_LOCAL_ENV

PACKAGE = Path(__file__).resolve().parents[2] / "evalcore"
GIT_ENV = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.invalid"}

CONFIG = '''
def configs():
    return {"echo": {"task": {"type": "file", "path": "tasks.jsonl"},
                     "backend": {"type": "echo"}, "grid": {"model": ["echo"]},
                     "metric": "correct", "options": {"workers": 1}}}
'''
def clean_env() -> dict[str, str]:
    """The environment without git's repository-locating variables, which
    a git hook running this suite exports (see provenance.GIT_LOCAL_ENV)."""
    return {k: v for k, v in os.environ.items() if k not in GIT_LOCAL_ENV}


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True,
                          capture_output=True, text=True,
                          env={**clean_env(), **GIT_ENV}).stdout.strip()


def make_repo(path: Path, files: dict[str, str], package: str = "toy") -> Path:
    path.mkdir(parents=True)
    git(path, "init", "-q")
    (path / package).mkdir()
    (path / package / "__init__.py").write_text("")
    for rel, text in files.items():
        (path / rel).parent.mkdir(parents=True, exist_ok=True)
        (path / rel).write_text(text)
    git(path, "add", "-A")
    git(path, "commit", "-q", "-m", "first")
    return path


def commit(repo: Path, files: dict[str, str]) -> str:
    for rel, text in files.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "more")
    return git(repo, "rev-parse", "HEAD")


def evalcore_repo(tmp_path: Path) -> Path:
    """A git repo holding a copy of this package and the toy template."""
    repo = tmp_path / "repos" / "evalcore"
    repo.mkdir(parents=True)
    shutil.copytree(PACKAGE, repo / "evalcore",
                    ignore=shutil.ignore_patterns("__pycache__"))
    for rel, text in {"configs/config.py": CONFIG, "configs/__init__.py": ""
                      }.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text)
    git(repo, "init", "-q")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "copy")
    return repo


def ws(*args: str, store: Path, cwd: Path) -> subprocess.CompletedProcess:
    env = {k: v for k, v in clean_env().items()
           if k not in ("PYTHONPATH", "EVALCORE_IN_BUILD")}
    return subprocess.run([sys.executable, "-m", "evalcore", "ws", *args,
                           "--store", str(store)], cwd=cwd, env=env,
                          capture_output=True, text=True, timeout=300,
                          check=False)

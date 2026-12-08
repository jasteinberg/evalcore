"""What produced a result: the package's code (a source digest, the git
commit, the uncommitted diff), the script that ran, and the environment
(Python, platform, installed distributions).  The pipeline's report and
completion marker record it, and so does every finished step."""

from __future__ import annotations

import functools
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from .core.records import utc_now
from .core.spec import file_sha256


def source_digest(pkg: Path) -> str:
    """sha256 over the package's .py files (relative path and bytes, in
    sorted order).  Equal digests mean the same code, with or without git,
    and an edit anywhere in the package changes it."""
    h = hashlib.sha256()
    for f in sorted(pkg.rglob("*.py")):
        h.update(f.relative_to(pkg).as_posix().encode() + b"\0")
        h.update(f.read_bytes() + b"\0")
    return h.hexdigest()


# `git rev-parse --local-env-vars`: variables that point git at a
# repository.  A git hook (or `git rebase -x`) exports some of them, e.g.
# GIT_INDEX_FILE=.git/index, relative, which `git -C <other repo>` would
# then resolve inside that repo.  Every git call in evalcore drops them,
# so `-C` alone decides the repository.
GIT_LOCAL_ENV = frozenset({
    "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_CONFIG", "GIT_CONFIG_PARAMETERS",
    "GIT_OBJECT_DIRECTORY", "GIT_DIR", "GIT_WORK_TREE",
    "GIT_IMPLICIT_WORK_TREE", "GIT_GRAFT_FILE", "GIT_INDEX_FILE",
    "GIT_NO_REPLACE_OBJECTS", "GIT_REPLACE_REF_BASE", "GIT_PREFIX",
    "GIT_INTERNAL_SUPER_PREFIX", "GIT_SHALLOW_FILE", "GIT_COMMON_DIR"})


def _git_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k not in GIT_LOCAL_ENV}


def _git(pkg: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(pkg), *args], capture_output=True,
                          text=True, timeout=10, check=True,
                          env=_git_env()).stdout


def _script() -> dict[str, Any] | None:
    """The script `python script.py` ran, with its digest, or None under
    `python -m`, an interactive session or a test runner."""
    main = sys.modules.get("__main__")
    path = getattr(main, "__file__", None)
    if (not path or not path.endswith(".py") or getattr(main, "__spec__", None)
            is not None or not Path(path).is_file()):
        return {"path": None, "argv": list(sys.argv)}
    return {"path": str(Path(path).resolve()), "argv": list(sys.argv),
            "sha256": file_sha256(Path(path))}


PACKAGE = Path(__file__).resolve().parent


def checkout(pkg: Path = PACKAGE) -> dict[str, Any]:
    """The commit and dirty flag alone (None, None outside a git checkout),
    for the completion marker, which is written often.

    The package counts as a checkout only if the repository git finds
    tracks the package's own `__init__.py`.  git searches upward from
    `pkg`, so a copy installed into a virtualenv that sits inside another
    project's working tree (gitignored) would otherwise report that
    project's HEAD as evalcore's commit."""
    try:
        if not _git(pkg, "ls-files", "--", "__init__.py").strip():
            return {"commit": None, "dirty": None}   # not this repo's file
        return {"commit": _git(pkg, "rev-parse", "HEAD").strip(),
                "dirty": bool(_git(pkg, "status", "--porcelain", "--",
                                   ".").strip())}
    except (OSError, subprocess.SubprocessError):  # no git, or not a checkout
        return {"commit": None, "dirty": None}


_PATH_MARK = "evalcore-startup-path:"


def _path_flags() -> list[str]:
    """This interpreter's command-line flags that change its startup path:
    -I (implies -E and -s), -E (PYTHONPATH ignored), -s (no user site),
    -S (no site packages at all)."""
    f = sys.flags
    out = (["-I"] if f.isolated else
           ["-E"] * bool(f.ignore_environment) + ["-s"] * bool(f.no_user_site))
    return out + ["-S"] * bool(f.no_site)


def startup_path() -> list[str]:
    """The path a fresh `sys.executable` starts with, run with this
    interpreter's path flags (_path_flags) in this environment, without
    the working directory.  The working directory enters as '' (from
    `-c`) or as its absolute path (an empty PYTHONPATH component); both
    are dropped.  Raises RuntimeError, with the child's stderr, when the
    interpreter cannot be run or does not report its path."""
    if not sys.executable:
        raise RuntimeError("sys.executable is empty (an embedded "
                           "interpreter?), so no fresh interpreter can be run")
    cmd = [sys.executable, *_path_flags(), "-c",
           f"import json, sys; print({_PATH_MARK!r} + json.dumps(sys.path))"]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=60,
                           stdin=subprocess.DEVNULL, check=False)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise RuntimeError(f"{cmd} could not run: {e}") from e
    # a .pth file or sitecustomize may print too: read the marked line
    marked = [ln[len(_PATH_MARK):] for ln in p.stdout.splitlines()
              if ln.startswith(_PATH_MARK)]
    if p.returncode != 0 or len(marked) != 1:
        raise RuntimeError(f"{cmd} exited {p.returncode} without reporting "
                           f"its path; stderr:\n{p.stderr[-2000:]}")
    cwd = os.path.realpath(os.getcwd())
    return [e for e in json.loads(marked[0])
            if e and os.path.realpath(e) != cwd]


@functools.cache
def distributions() -> dict[str, str]:
    """Every installed distribution's version (fixed for a process).

    "Installed" means found on startup_path(), the path a fresh interpreter
    starts with, and not on this process's `sys.path`: an import can extend
    `sys.path` (`import ray` adds its vendored thirdparty_files, which hold
    psutil and colorama), so this process's list would depend on what it
    had imported before the first call.  A name found twice (compared as
    PEP 503 normalises it) takes the first on the path, which is the one
    `importlib.metadata.version` reports."""
    first: dict[str, tuple[str, str]] = {}
    for d in importlib.metadata.distributions(path=startup_path()):
        name = d.metadata["Name"]
        if name:
            first.setdefault(re.sub(r"[-_.]+", "-", name).lower(),
                             (name, d.version))
    return dict(sorted(first.values()))


def provenance(pkg: Path = PACKAGE) -> dict[str, Any]:
    """Enough to say what produced a result: when, on what, with which
    versions.  The code is identified three ways: `source_digest` (always),
    the commit (from a checkout), and `diff`, the package's uncommitted
    changes against that commit with untracked files listed (report_stage
    writes it to a .patch file).  `distributions` lists every installed
    package's version."""
    versions = {}
    for mod in ("numpy", "pandas", "scipy", "torch", "transformers", "httpx"):
        m = sys.modules.get(mod)
        if m is not None:
            versions[mod] = getattr(m, "__version__", "?")
    co = checkout(pkg)
    commit, dirty = co["commit"], co["dirty"]
    untracked: list[str] = []
    diff, prefix = "", None
    try:
        if commit is not None:          # where the package sits in the repo
            prefix = _git(pkg, "rev-parse", "--show-prefix").strip() or "."
        if dirty:
            # paths relative to the package directory, binary-safe:
            # `git apply --directory=<pkg path in repo>` from the repo root
            diff = _git(pkg, "diff", "--binary", "--relative", "HEAD", "--", ".")
            # NUL-separated: a file name may hold spaces or newlines
            untracked = [u for u in _git(pkg, "ls-files", "-z", "--others",
                                         "--exclude-standard", "--",
                                         ".").split("\0") if u]
            for u in untracked:     # new files, as patches against nothing
                p = subprocess.run(
                    ["git", "-C", str(pkg), "diff", "--binary", "--no-index",
                     "--", "/dev/null", u], capture_output=True, text=True,
                    timeout=10, check=False, env=_git_env())
                if p.returncode not in (0, 1):     # 1 = "differs", the norm
                    raise RuntimeError(f"git diff of untracked {u!r} failed "
                                       f"({p.returncode}): {p.stderr.strip()}")
                diff += p.stdout
    except (OSError, subprocess.SubprocessError) as exc:
        # git answered rev-parse and status in this checkout a moment ago,
        # so a failure now is an error, not a missing checkout
        raise RuntimeError(f"git failed in a checkout that answered "
                           f"rev-parse a moment ago: {exc}") from exc
    from . import __version__
    return {"time": utc_now(),
            "evalcore": __version__, "commit": commit, "dirty": dirty,
            "source_digest": source_digest(pkg), "untracked": untracked,
            # the code again: git checkout <commit>, then from the repo root
            # git apply --directory=<package_dir> <out>.repo.patch
            "package_dir": prefix,
            "diff": diff, "script": _script(),
            "python": platform.python_version(), "platform": platform.platform(),
            "versions": versions,
            "distributions": distributions()}

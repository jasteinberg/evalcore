"""Experiment directories as builds: pinned code, copied configs, the store.

    python -m evalcore ws new <dir> --code NAME=REPO@REF ... --template NAME
                                    [--from <dir>]
    python -m evalcore ws rebuild <dir> --code NAME=REPO@REF ...
    python -m evalcore ws install-configs <dir> [--force]
    python -m evalcore ws run <dir> [--dry-run | --link] [--force STEP ...]
    python -m evalcore ws export <dir> ... --to OUT [--with-cache]
    python -m evalcore ws check-release OUT --code NAME=REPO@REF ... --work DIR
                                        [--rerun STEP ...]     (export.py)

Every command takes the store root from --store or $EVALCORE_STORE (no
default: it decides where outputs live).

An experiment directory, kept in a (private) experiments repo:

    <dir>/
      build.json        per code repo: commit, tree, worktree (relative to
                        the store), top-level packages; python version,
                        installed distributions; build hash; earlier builds
      configs/          a copy of the template (or of another experiment)
        SOURCE.json     template name and commit, sha256 of each copied file
      resolved_configs/ see workspace.py
      steps.json        see steps.py
      code/<name>  ->   <store>/code/<name>-<commit12>   (gitignored)
      outputs/          links into <store>/steps          (gitignored)

The code a build runs is a git worktree at the pinned commit, never the
working copy: a link to a live repo would run whatever its tree holds at
run time while build.json names another commit.  `ws run` refuses a
worktree that is not clean at its commit, then runs itself again in a
fresh process with each worktree first on PYTHONPATH, and refuses to go on
unless every package of the build imports from its worktree (an editable
install of the same package would otherwise be imported silently).

    build hash = digest({code: {name: (commit, tree)}, python,
                         distributions})

Code is not in any step key (steps.py): the build is recorded beside each
output (FINISHED.json records the checkout) and rebuilding to newer code
reruns nothing by itself.  `--force STEP` reruns a step whose results a code
change alters.

Tracked files hold no machine path: worktrees are named relative to the
store, and a repo's location is given on the command line each time.

Drafted with the assistance of Claude (Anthropic).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .core.records import utc_now, write_atomic
from .core.spec import digest
from .registry import ConfigError
from .steps import Store, broken_links, format_plan, link, run_steps

__all__ = ["CodeSpec", "check_build", "install_configs", "new_experiment",
           "rebuild", "run_experiment"]

BUILD_JSON = "build.json"
SOURCE_JSON = "SOURCE.json"
CONFIGS = "configs"
CODE = "code"
STORE_ENV = "EVALCORE_STORE"
IN_BUILD_ENV = "EVALCORE_IN_BUILD"
COMMIT_LEN = 12
GITIGNORE = "code/\noutputs/\n"


# `git rev-parse --local-env-vars`: variables that point git at a
# repository.  A git hook (or `git rebase -x`) exports some of them, e.g.
# GIT_INDEX_FILE=.git/index, relative, which `git -C <other repo>` would
# then resolve inside that repo.  Every git call here drops them, so `-C`
# alone decides the repository.
GIT_LOCAL_ENV = frozenset({
    "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_CONFIG", "GIT_CONFIG_PARAMETERS",
    "GIT_OBJECT_DIRECTORY", "GIT_DIR", "GIT_WORK_TREE",
    "GIT_IMPLICIT_WORK_TREE", "GIT_GRAFT_FILE", "GIT_INDEX_FILE",
    "GIT_NO_REPLACE_OBJECTS", "GIT_REPLACE_REF_BASE", "GIT_PREFIX",
    "GIT_INTERNAL_SUPER_PREFIX", "GIT_SHALLOW_FILE", "GIT_COMMON_DIR"})


def _git_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k not in GIT_LOCAL_ENV}


def _git(repo: Path, *args: str) -> str:
    p = subprocess.run(["git", "-C", str(repo), *args], capture_output=True,
                       text=True, timeout=60, check=False, env=_git_env())
    if p.returncode != 0:
        raise ConfigError(f"git {' '.join(args)} in {repo}: "
                          f"{p.stderr.strip()}")
    return p.stdout.strip()


def _write_json(path: Path, obj: Any) -> None:
    text = json.dumps(obj, indent=2, sort_keys=True) + "\n"
    write_atomic(path, lambda tmp: tmp.write_text(text))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---- code ------------------------------------------------------------------------

class CodeSpec:
    """NAME=REPO@REF from the command line: a repo's local path and the ref
    to build (a commit, tag or branch)."""

    def __init__(self, text: str) -> None:
        if "=" not in text or "@" not in text.split("=", 1)[1]:
            raise ConfigError(f"--code {text!r}: give NAME=REPO@REF")
        self.name, rest = text.split("=", 1)
        repo, self.ref = rest.rsplit("@", 1)
        self.repo = Path(repo).expanduser()
        if not self.name or not self.ref:
            raise ConfigError(f"--code {text!r}: give NAME=REPO@REF")


def _packages(tree: Path) -> list[str]:
    """Top-level packages in a worktree: directories at its root, or under
    src/, holding an __init__.py.  The config template (configs/) is not
    one: each experiment imports its own copy under that name."""
    found = []
    for root in (tree, tree / "src"):
        if root.is_dir():
            found += [d.name for d in sorted(root.iterdir())
                      if (d / "__init__.py").is_file() and d.name != CONFIGS]
    if not found:
        raise ConfigError(f"{tree}: no package (a directory with "
                          f"__init__.py) at its root or in src/")
    return found


def _import_root(tree: Path) -> Path:
    return tree / "src" if (tree / "src").is_dir() else tree


def _pin(spec: CodeSpec, store: Store) -> dict[str, Any]:
    """The worktree of spec.repo at spec.ref in the store, made if absent,
    and its build.json entry."""
    commit = _git(spec.repo, "rev-parse", "--verify", f"{spec.ref}^{{commit}}")
    head = _git(spec.repo, "rev-parse", "HEAD")
    # what runs: the packages and the config template.  An uncommitted
    # edit there, with the ref at HEAD, means the working copy (which the
    # user may think they are building) differs from the commit built.
    # Edits elsewhere (a README) cannot change a run.
    runs = [str(Path(_import_root(spec.repo)).relative_to(spec.repo) / pkg)
            for pkg in _packages(spec.repo)]
    if (spec.repo / CONFIGS).is_dir():
        runs.append(CONFIGS)
    dirty = _git(spec.repo, "status", "--porcelain", "--", *runs)
    if commit == head and dirty:
        raise ConfigError(f"{spec.name}: {spec.repo} has uncommitted changes "
                          f"in {runs} and {spec.ref} is its HEAD.  A build "
                          f"runs a commit: commit first\n{dirty}")
    rel = f"{CODE}/{spec.name}-{commit[:COMMIT_LEN]}"
    tree = store.root / rel
    if tree.exists():
        if _git(tree, "rev-parse", "HEAD") != commit:
            raise ConfigError(f"{tree}: not at {commit}")
    else:
        tree.parent.mkdir(parents=True, exist_ok=True)
        # a store deleted by hand leaves its worktrees registered, and git
        # refuses to add one at a registered path; prune drops only the
        # registrations whose directories are gone
        _git(spec.repo, "worktree", "prune")
        _git(spec.repo, "worktree", "add", "--detach", str(tree), commit)
    return {"commit": commit, "tree": _git(tree, "rev-parse", "HEAD^{tree}"),
            "worktree": rel, "packages": _packages(tree)}


def _environment() -> dict[str, Any]:
    return {"python": platform.python_version(),
            "distributions": dict(sorted(
                (d.metadata["Name"], d.version)
                for d in importlib.metadata.distributions()
                if d.metadata["Name"]))}


def _build_record(code: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    env = _environment()
    rec = {"code": {n: dict(c) for n, c in sorted(code.items())}, **env}
    rec["build_hash"] = digest({
        "code": {n: [c["commit"], c["tree"]] for n, c in rec["code"].items()},
        **env})
    rec["built_at"] = utc_now()
    return rec


def _link_code(exp_dir: Path, store: Store, build: Mapping[str, Any]) -> None:
    for name, c in build["code"].items():
        link(exp_dir / CODE / name, store.root / c["worktree"])


def _store(arg: str | None) -> Store:
    root = arg or os.environ.get(STORE_ENV)
    if not root:
        raise ConfigError(f"no store: give --store or set ${STORE_ENV}")
    return Store(Path(root).expanduser().resolve())


# ---- new, rebuild ----------------------------------------------------------------

def _copy_configs(src: Path, dest: Path) -> dict[str, str]:
    """Copy the .py files of `src` (recursively) to `dest`; return
    {relative path: sha256} of what was copied."""
    if not (src / "config.py").is_file():
        raise ConfigError(f"{src}: no config.py, so not a config template")
    files = {}
    for f in sorted(src.rglob("*.py")):
        if "__pycache__" in f.parts:
            continue
        rel = f.relative_to(src).as_posix()
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, dest / rel)
        files[rel] = _sha256(f)
    return files


def new_experiment(exp_dir: Path, code: Sequence[CodeSpec], template: str,
                   store: Store, from_dir: Path | None = None
                   ) -> dict[str, Any]:
    """Make the experiment directory: pin the code, link it, copy the
    configs (from the template repo's configs/, or another experiment's
    copy), write build.json and SOURCE.json."""
    if exp_dir.exists():
        raise ConfigError(f"{exp_dir}: exists; an experiment is made once")
    names = [c.name for c in code]
    if len(set(names)) != len(names):
        raise ConfigError(f"--code: a name given twice in {names}")
    if template not in names:
        raise ConfigError(f"--template {template!r}: not one of --code {names}")
    pinned = {c.name: _pin(c, store) for c in code}
    exp_dir.mkdir(parents=True)
    build = _build_record(pinned)
    build["history"] = []
    _write_json(exp_dir / BUILD_JSON, build)
    _link_code(exp_dir, store, build)
    (exp_dir / ".gitignore").write_text(GITIGNORE)
    if from_dir is None:
        files = _copy_configs(store.root / pinned[template]["worktree"]
                              / CONFIGS, exp_dir / CONFIGS)
        source = {"template": template,
                  "commit": pinned[template]["commit"], "files": files}
    else:
        _copy_configs(from_dir / CONFIGS, exp_dir / CONFIGS)
        source = json.loads((from_dir / CONFIGS / SOURCE_JSON).read_text())
        source["copied_from"] = from_dir.name
    _write_json(exp_dir / CONFIGS / SOURCE_JSON, source)
    return build


def rebuild(exp_dir: Path, code: Sequence[CodeSpec], store: Store
            ) -> dict[str, Any]:
    """Re-pin the named repos (others keep their pin).  The previous build
    moves into "history"."""
    old = json.loads((exp_dir / BUILD_JSON).read_text())
    unknown = sorted({c.name for c in code} - set(old["code"]))
    if unknown:
        raise ConfigError(f"rebuild: {unknown} not in this build "
                          f"({sorted(old['code'])})")
    pinned = {**old["code"], **{c.name: _pin(c, store) for c in code}}
    build = _build_record(pinned)
    prev = {k: v for k, v in old.items() if k != "history"}
    build["history"] = [*old["history"], prev]
    _write_json(exp_dir / BUILD_JSON, build)
    _link_code(exp_dir, store, build)
    return build


# ---- install-configs -------------------------------------------------------------

def _committed(exp_dir: Path) -> bool:
    """The directory is inside a git repo and has no uncommitted change."""
    p = subprocess.run(["git", "-C", str(exp_dir), "status", "--porcelain",
                        "--", "."], capture_output=True, text=True,
                       timeout=60, check=False, env=_git_env())
    return p.returncode == 0 and not p.stdout.strip()


def install_configs(exp_dir: Path, store: Store, force: bool = False
                    ) -> dict[str, list[str]]:
    """Bring the experiment's configs/ up to its build's template.

    Per template file (sha256 of the workspace copy `cur`, of the copied
    original `base` from SOURCE.json, of the new template file `new`):

        no copy            copied
        cur == new         unchanged
        new == base        edited_here: the template did not change it, so
                           the experiment's copy stays, edited or not
        cur == base        replaced (the experiment had not edited it)
        otherwise          edited (both sides changed it): refused, and
                           nothing is installed, unless force (which needs
                           the directory committed, so the overwritten copy
                           stays in git history)

    config.py is the experiment's own and is never replaced unless it is
    identical to the new template or force is given.  Files no longer in
    the template are kept and reported."""
    build = json.loads((exp_dir / BUILD_JSON).read_text())
    source = json.loads((exp_dir / CONFIGS / SOURCE_JSON).read_text())
    tname = source["template"]
    tdir = store.root / build["code"][tname]["worktree"] / CONFIGS
    new_files = {f.relative_to(tdir).as_posix(): f
                 for f in sorted(tdir.rglob("*.py"))
                 if "__pycache__" not in f.parts}
    report: dict[str, list[str]] = {"copied": [], "unchanged": [],
                                    "edited_here": [], "replaced": [],
                                    "edited": [], "kept": []}
    for rel, f in new_files.items():
        cur = exp_dir / CONFIGS / rel
        new = _sha256(f)
        # None: the file was not in the template when it was copied
        base = source["files"].get(rel)
        if not cur.exists():
            report["copied"].append(rel)
        elif _sha256(cur) == new:
            report["unchanged"].append(rel)
        elif new == base:
            report["edited_here"].append(rel)
        elif rel != "config.py" and _sha256(cur) == base:
            report["replaced"].append(rel)
        else:
            report["edited"].append(rel)
    report["kept"] = sorted({p.relative_to(exp_dir / CONFIGS).as_posix()
                             for p in (exp_dir / CONFIGS).rglob("*.py")
                             if "__pycache__" not in p.parts}
                            - set(new_files))
    if report["edited"] and not force:
        raise ConfigError(f"install-configs: {report['edited']} edited in "
                          f"this experiment and changed in the template "
                          f"since it was copied; nothing installed.  Merge "
                          f"by hand, or --force "
                          f"(overwrites them)")
    if force and report["edited"] and not _committed(exp_dir):
        raise ConfigError(f"install-configs --force: commit {exp_dir} first, "
                          f"so the overwritten files stay in git history")
    for rel in report["copied"] + report["replaced"] + report["edited"]:
        (exp_dir / CONFIGS / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(new_files[rel], exp_dir / CONFIGS / rel)
    source["commit"] = build["code"][tname]["commit"]
    source["files"] = {rel: _sha256(f) for rel, f in new_files.items()}
    _write_json(exp_dir / CONFIGS / SOURCE_JSON, source)
    return report


# ---- run -------------------------------------------------------------------------

def check_build(exp_dir: Path, store: Store) -> dict[str, Any]:
    """The build, after checking each worktree exists, is at its commit,
    and is clean (an edit inside a worktree would run unrecorded code)."""
    build: dict[str, Any] = json.loads((exp_dir / BUILD_JSON).read_text())
    for name, c in build["code"].items():
        tree = store.root / c["worktree"]
        if not tree.is_dir():
            raise ConfigError(f"{name}: no worktree {tree}; rebuild")
        if _git(tree, "rev-parse", "HEAD") != c["commit"]:
            raise ConfigError(f"{name}: {tree} is not at {c['commit']}")
        dirty = _git(tree, "status", "--porcelain", "--untracked-files=no")
        if dirty:
            raise ConfigError(f"{name}: {tree} has edits:\n{dirty}")
    return build


def check_imports(build: Mapping[str, Any], store: Store,
                  modules: Mapping[str, Any] | None = None) -> None:
    """Every package of the build, imported, comes from its worktree."""
    for name, c in build["code"].items():
        root = (store.root / c["worktree"]).resolve()
        for pkg in c["packages"]:
            mod = (modules[pkg] if modules is not None
                   else importlib.import_module(pkg))
            where = Path(str(mod.__file__)).resolve()
            if root not in where.parents:
                raise ConfigError(f"{name}: package {pkg} imports from "
                                  f"{where}, not the build's worktree {root}")


def _reexec(exp_dir: Path, store: Store, build: Mapping[str, Any],
            flags: Sequence[str]) -> int:
    """`ws run` again in a fresh process with the build's worktrees first
    on PYTHONPATH.  It runs in the experiment directory with absolute
    paths: `python -m` puts the working directory ahead of PYTHONPATH, so
    run from inside a checkout of evalcore it would import that checkout
    (check_imports would then refuse)."""
    roots = [str(_import_root(store.root / c["worktree"]))
             for _, c in sorted(build["code"].items())]
    env = {**_git_env(), IN_BUILD_ENV: build["build_hash"],
           "PYTHONPATH": os.pathsep.join(
               [*roots, *filter(None, [os.environ.get("PYTHONPATH")])])}
    argv = ["run", str(exp_dir.resolve()), *flags, "--store", str(store.root)]
    return subprocess.run([sys.executable, "-m", "evalcore", "ws", *argv],
                          env=env, cwd=exp_dir.resolve(),
                          check=False).returncode


def run_experiment(exp_dir: Path, store: Store, mode: str,
                   force: frozenset[str] = frozenset()) -> str:
    """Inside the build: resolve and write the configs, then plan, link or
    run the experiment's steps (workspace.experiment_steps: config.py's
    steps(), else each config as evalcore's run and analyse).  Returns
    the printed report.  (A consumer with its own runner calls workspace
    and steps.run_steps after check_build and check_imports.)"""
    from .workspace import experiment_steps, resolve_experiment, write_resolved
    resolved = resolve_experiment(exp_dir)
    report = write_resolved(exp_dir, resolved)
    pipelines = experiment_steps(exp_dir, resolved, cache_root=store.root)
    rows = run_steps(exp_dir, store, pipelines, mode, force)
    lines = [f"configs: {k} {v}" for k, v in report.items() if v]
    lines.append(format_plan(rows))
    broken = broken_links(exp_dir)
    if broken:
        lines.append(f"broken links: {[str(b) for b in broken]}")
    return "\n".join(lines)


# ---- command line ----------------------------------------------------------------

def main(argv: Sequence[str]) -> int:
    ap = argparse.ArgumentParser(prog="python -m evalcore ws")
    sub = ap.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("new", help="make an experiment directory")
    n.add_argument("dir", type=Path)
    n.add_argument("--code", action="append", required=True,
                   metavar="NAME=REPO@REF")
    n.add_argument("--template", required=True, metavar="NAME")
    n.add_argument("--from", dest="from_dir", type=Path)
    b = sub.add_parser("rebuild", help="re-pin code repos")
    b.add_argument("dir", type=Path)
    b.add_argument("--code", action="append", required=True,
                   metavar="NAME=REPO@REF")
    i = sub.add_parser("install-configs", help="update configs/ from the "
                       "build's template")
    i.add_argument("dir", type=Path)
    i.add_argument("--force", action="store_true")
    r = sub.add_parser("run", help="resolve, then plan, link or run")
    r.add_argument("dir", type=Path)
    g = r.add_mutually_exclusive_group()
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--link", action="store_true")
    r.add_argument("--force", action="append", default=[], metavar="STEP")
    for p in (n, b, i, r):
        p.add_argument("--store", help=f"store root (else ${STORE_ENV})")
    from . import export as ex  # export imports this module
    ex.add_commands(sub)
    a = ap.parse_args(list(argv))
    if a.cmd == "check-release":      # its store is the export's copy
        return ex.run_command(a, None)
    store = _store(a.store)
    if a.cmd == "export":
        return ex.run_command(a, store)
    if a.cmd == "new":
        build = new_experiment(a.dir, [CodeSpec(c) for c in a.code],
                               a.template, store, a.from_dir)
        print(f"built {a.dir}: {build['build_hash']}")
    elif a.cmd == "rebuild":
        build = rebuild(a.dir, [CodeSpec(c) for c in a.code], store)
        print(f"rebuilt {a.dir}: {build['build_hash']}")
    elif a.cmd == "install-configs":
        report = install_configs(a.dir, store, a.force)
        for k, v in report.items():
            if v:
                print(f"{k}: {v}")
    else:
        build = check_build(a.dir, store)
        if os.environ.get(IN_BUILD_ENV) != build["build_hash"]:
            flags = (["--dry-run"] if a.dry_run else ["--link"] if a.link
                     else [])
            for st in a.force:
                flags += ["--force", st]
            return _reexec(a.dir, store, build, flags)
        check_imports(build, store)
        mode = "dry-run" if a.dry_run else "link" if a.link else "run"
        print(run_experiment(a.dir, store, mode, frozenset(a.force)))
    return 0

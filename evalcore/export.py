"""Exporting finished experiments for publication, and the release check.

    python -m evalcore ws export <dir> ... --to OUT [--with-cache]
    python -m evalcore ws check-release OUT --code NAME=REPO@REF ...
                                        --work DIR [--rerun STEP ...]

An export is a directory that stands alone:

    OUT/
      EXPORT.json                 what was exported: per experiment its build
                                  hash and every step's kind, key and
                                  output hash; the path substitutions made
      experiments/<id>/           the tracked text: build.json, configs/,
                                  resolved_configs/, steps.json, .gitignore
      store/steps/<kind>-<key16>/ every step output the experiments name,
                                  copied with their relative links
      store/cache/                (--with-cache) the cached responses of
                                  every exported row, so a rerun of the
                                  model steps calls no model

Outputs hold machine paths only in their sidecars (run.json, config.json,
event logs, done markers, calibration), never in what an output hash
covers (sinks, analysis tables, reports).  The export rewrites those
sidecars' prefixes, longest first: the store root to ${EVALCORE_STORE},
each experiment directory to ${EXPERIMENT}, the home directory to ~.  It
then scans every exported text file and refuses (writing no EXPORT.json)
if a home path or the user name is left anywhere.

The release check is what a reader does with the published pieces:

    1. copy the export to a fresh work directory;
    2. rebuild each experiment from the given repos, refusing unless each
       ref is the commit the experiment pins;
    3. `ws run --dry-run` in the build: every step must be done, under the
       key the export names (so every key is recomputed from the public
       code and the exported configs, and agrees);
    4. rerun the named steps (`--rerun`, e.g. the analyses) with --force,
       and compare each new output hash with the exported one.

API keys are set to placeholders in the check when absent: building an
HTTP backend needs one, and nothing in a passing check calls a model.

Drafted with the assistance of Claude (Anthropic).
"""

from __future__ import annotations

import getpass
import json
import re
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .build import BUILD_JSON, CONFIGS, IN_BUILD_ENV, STORE_ENV, CodeSpec, rebuild
from .config import input_files
from .core.backends.http import API_KEY_ENV
from .core.records import read_jsonl, utc_now, write_text_atomic
from .provenance import _git_env
from .registry import ConfigError
from .steps import FINISHED, STEPS_JSON, Store
from .workspace import RESOLVED, current_configs

__all__ = ["check_release", "export"]

EXPORT_JSON = "EXPORT.json"
TRACKED = (BUILD_JSON, STEPS_JSON, ".gitignore")
TRACKED_DIRS = (CONFIGS, RESOLVED)
# files beside an output that may name paths; none enters an output hash
SIDECAR = re.compile(r"(\.run\.json|\.config\.json|\.events\.jsonl|\.done|"
                     r"\.calibration\.json|\.repo\.patch)$")
# the providers whose key a model step reads from the environment
KEY_ENVS = tuple(env for flavour, env in API_KEY_ENV.items() if flavour != "vllm")


def _copy_tracked(exp: Path, dest: Path) -> list[str]:
    """Copy the experiment's tracked text, and every input file its
    current resolved configs read (named relative to the experiment, so
    they are copied to the same relative place).  Returns the inputs."""
    dest.mkdir(parents=True)
    for f in TRACKED:
        if not (exp / f).is_file():
            raise ConfigError(f"{exp}: no {f} (run or --link it first)")
        shutil.copyfile(exp / f, dest / f)
    for d in TRACKED_DIRS:
        shutil.copytree(exp / d, dest / d,
                        ignore=shutil.ignore_patterns("__pycache__"))
    inputs: set[str] = set()
    for cfg_path in current_configs(exp).values():
        for loc, rel in input_files(json.loads(cfg_path.read_text())).items():
            src = (exp / rel).resolve()
            if exp.resolve() not in src.parents:
                raise ConfigError(f"{exp.name}: {loc} = {rel} is outside the "
                                  f"experiment directory, so it cannot be "
                                  f"exported with it")
            inputs.add(rel)
    for rel in sorted(inputs):
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(exp / rel, dest / rel)
    return sorted(inputs)


def _check_steps_current(exp: Path) -> None:
    """steps.json must name the outputs of the configs the experiment now
    has.  `ws run --dry-run` rewrites resolved_configs/ but not steps.json,
    so after an edited config and only a dry run, steps.json still names
    the old outputs.  Each step record carries the hash of the resolved
    config it was made from ("resolved", written by ws run)."""
    current = {n: p.parent.name.rsplit("-", 1)[1]
               for n, p in current_configs(exp).items()}
    steps = json.loads((exp / STEPS_JSON).read_text())
    stale = []
    for config, by_step in sorted(steps.items()):
        for step, s in sorted(by_step.items()):
            if "resolved" not in s:
                if config in current:
                    stale.append(f"{config}/{step} (no resolved hash: "
                                 f"steps.json predates it)")
            elif current.get(config) != s["resolved"]:
                stale.append(f"{config}/{step} (made from {s['resolved']}, "
                             f"current {current.get(config)})")
    missing = sorted(set(current) - set(steps))
    if stale or missing:
        raise ConfigError(f"{exp.name}: steps.json does not match the current "
                          f"configs: stale {stale}, no finished step for "
                          f"{missing}.  Run `ws run` (or `--link` if the "
                          f"outputs exist) before exporting")


def _request_keys(entry: Path) -> tuple[set[str], dict[str, int]]:
    """(the request keys of the rows in the entry's sinks, {sink: lines that
    did not parse}).  A run killed mid-write and resumed leaves a fragment
    line in a finished sink; it is counted, as everywhere else rows are
    read (records.read_jsonl), not fatal."""
    keys: set[str] = set()
    bad: dict[str, int] = {}
    for f in sorted(entry.glob("*.jsonl")):
        if f.is_symlink() or SIDECAR.search(f.name) or f.name.endswith(
                ".manifest.jsonl"):
            continue
        rows, n_bad = read_jsonl(f)
        if n_bad:
            bad[f"{entry.name}/{f.name}"] = n_bad
        for row in rows:
            k = row.get("request_key") if isinstance(row, dict) else None
            if k:
                keys.add(k)
    return keys, bad


def _scrub(root: Path, subs: Sequence[tuple[str, str]]) -> list[str]:
    """Rewrite each prefix in every sidecar under `root`; return the
    files rewritten."""
    done = []
    for f in sorted(root.rglob("*")):
        if f.is_symlink() or not f.is_file() or not SIDECAR.search(f.name):
            continue
        text = f.read_text()
        new = text
        for old, rep in subs:
            new = new.replace(old, rep)
        if new != text:
            f.write_text(new)
            done.append(f.relative_to(root).as_posix())
    return done


def _leaks(root: Path) -> list[str]:
    """Exported text files still naming a home path or the user."""
    home, user = str(Path.home()), getpass.getuser()
    pat = re.compile("|".join(map(re.escape, [home, f"/{user}/",
                                              f"\\{user}\\"])))
    found = []
    for f in sorted(root.rglob("*")):
        if f.is_symlink() or not f.is_file():
            continue
        try:
            text = f.read_text()
        except UnicodeDecodeError:
            continue
        if pat.search(text):
            found.append(f.relative_to(root).as_posix())
    return found


def export(exp_dirs: Sequence[Path], to: Path, store: Store,
           with_cache: bool = False) -> dict[str, Any]:
    """Export the experiments to `to` (see the module docstring)."""
    if to.exists():
        raise ConfigError(f"{to}: exists; an export is written once")
    names = [e.resolve().name for e in exp_dirs]
    if len(set(names)) != len(names):
        raise ConfigError(f"export: two experiments named alike in {names}")
    record: dict[str, Any] = {"experiments": {}, "exported_at": utc_now()}
    entries: set[str] = set()
    keys: set[str] = set()
    unreadable: dict[str, int] = {}
    cache_dirs: set[str] = set()
    exps = [e.resolve() for e in exp_dirs]
    for exp in exps:                    # every check before anything is copied
        _check_steps_current(exp)
    for exp in exps:
        inputs = _copy_tracked(exp, to / "experiments" / exp.name)
        build = json.loads((exp / BUILD_JSON).read_text())
        steps = json.loads((exp / STEPS_JSON).read_text())
        for cfg_path in current_configs(exp).values():
            d = json.loads(cfg_path.read_text())["options"]["cache_dir"]
            if d is not None:
                cache_dirs.add(d)
        rec: dict[str, Any] = {"build_hash": build["build_hash"],
                               "inputs": inputs, "steps": {}}
        for config, by_step in steps.items():
            for name, s in by_step.items():
                fin = store.finished(s["kind"], s["key"])
                if fin is None:
                    raise ConfigError(f"{exp.name}: {config}/{name} is not "
                                      f"finished in the store")
                entry = store.entry(s["kind"], s["key"])
                if entry.name not in entries:
                    shutil.copytree(entry.resolve(),
                                    to / "store" / "steps" / entry.name,
                                    symlinks=True)
                    entries.add(entry.name)
                    if with_cache:
                        found, bad = _request_keys(entry)
                        keys |= found
                        unreadable.update(bad)
                rec["steps"].setdefault(config, {})[name] = {
                    **s, "output_hash": fin["output_hash"]}
        record["experiments"][exp.name] = rec
    n_cached = 0
    if with_cache:
        # each config's options.cache_dir, relative to the store (an
        # absolute one is refused when the config is resolved)
        for d in sorted(cache_dirs):
            for k in sorted(keys):
                src = store.root / d / k[:2] / f"{k}.json"
                if src.is_file():
                    dst = to / "store" / d / k[:2] / src.name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, dst)
                    n_cached += 1
    subs = sorted([(str(store.root), "${EVALCORE_STORE}"),
                   *[(str(e.resolve()), "${EXPERIMENT}") for e in exp_dirs],
                   (str(Path.home()), "~")], key=lambda s: -len(s[0]))
    record["rewritten"] = _scrub(to, subs)
    record["substitutions"] = [rep for _, rep in subs]
    record["cache_entries"] = n_cached
    if with_cache:
        record["cache_dirs"] = sorted(cache_dirs)
        record["unreadable_lines"] = unreadable
    leaks = _leaks(to)
    if leaks:
        raise ConfigError(f"export {to}: machine paths or the user name left "
                          f"in {leaks}; no {EXPORT_JSON} written")
    text = json.dumps(record, indent=2, sort_keys=True) + "\n"
    write_text_atomic(to / EXPORT_JSON, text)
    return record


def _plan(out: str) -> dict[tuple[str, str], tuple[str, str]]:
    """{(config, step): (key16, status)} from a printed plan."""
    rows = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 4 and re.fullmatch(r"[0-9a-f]{16}|-", parts[2]):
            rows[(parts[0], parts[1])] = (parts[2], parts[3])
    return rows


def _ws(argv: Sequence[str], store: Path) -> subprocess.CompletedProcess:
    env = {k: v for k, v in _git_env().items()
           if k not in ("PYTHONPATH", IN_BUILD_ENV)}
    for k in KEY_ENVS:
        env.setdefault(k, "release-check-placeholder")
    return subprocess.run([sys.executable, "-m", "evalcore", "ws", *argv,
                           "--store", str(store)], env=env,
                          capture_output=True, text=True, check=False,
                          timeout=3600)


def check_release(export_dir: Path, code: Sequence[CodeSpec], work: Path,
                  rerun: Sequence[str] = ()) -> list[str]:
    """The release check (module docstring).  Returns the problems found;
    an empty list is a pass."""
    record = json.loads((export_dir / EXPORT_JSON).read_text())
    have = {step for rec in record["experiments"].values()
            for by_step in rec["steps"].values() for step in by_step}
    unknown = sorted(set(rerun) - have)
    if unknown:
        raise ConfigError(f"--rerun {unknown}: no exported experiment has "
                          f"such a step")
    if work.exists():
        raise ConfigError(f"{work}: exists; the check starts from nothing")
    shutil.copytree(export_dir, work, symlinks=True)
    store = Store((work / "store").resolve())
    problems: list[str] = []
    for name, rec in sorted(record["experiments"].items()):
        problems += _check_one(name, rec, work / "experiments" / name, code,
                               store, rerun)
    return problems


def _check_one(name: str, rec: Mapping[str, Any], exp: Path,
               code: Sequence[CodeSpec], store: Store, rerun: Sequence[str]
               ) -> list[str]:
    """The problems of one exported experiment (check_release)."""
    problems: list[str] = []
    pinned = json.loads((exp / BUILD_JSON).read_text())["code"]
    given = {c.name: c for c in code}
    missing = sorted(set(pinned) - set(given))
    if missing:
        raise ConfigError(f"{name}: give --code for {missing}")
    build = rebuild(exp, [given[n] for n in pinned], store)
    for n, c in build["code"].items():
        if c["commit"] != pinned[n]["commit"]:
            problems.append(f"{name}: {n} given at {c['commit'][:12]}, "
                            f"the export pins {pinned[n]['commit'][:12]}")
    if problems:
        return problems
    p = _ws(["run", str(exp), "--dry-run"], store.root)
    if p.returncode != 0:
        problems.append(f"{name}: dry run failed:\n{p.stderr[-2000:]}")
        return problems
    plan = _plan(p.stdout)
    for config, by_step in rec["steps"].items():
        for step, s in by_step.items():
            got = plan.get((config, step))
            if got is None:
                problems.append(f"{name}: {config}/{step} not planned")
            elif got != (s["key"][:16], "done"):
                problems.append(f"{name}: {config}/{step} is {got}, the "
                                f"export has ({s['key'][:16]}, done)")
    mine = sorted({st for by_step in rec["steps"].values()
                   for st in by_step} & set(rerun))
    if mine and not problems:
        argv = ["run", str(exp)]
        for st in mine:
            argv += ["--force", st]
        p = _ws(argv, store.root)
        if p.returncode != 0:
            problems.append(f"{name}: rerun failed:\n{p.stderr[-2000:]}")
            return problems
        for config, by_step in rec["steps"].items():
            for step, s in by_step.items():
                if step not in rerun:
                    continue
                fin = json.loads((store.entry(s["kind"], s["key"])
                                  / FINISHED).read_text())
                if fin["output_hash"] != s["output_hash"]:
                    problems.append(f"{name}: {config}/{step} reran to "
                                    f"another output")
    return problems


def add_commands(sub: Any) -> None:
    e = sub.add_parser("export", help="export finished experiments")
    e.add_argument("dirs", nargs="+", type=Path)
    e.add_argument("--to", required=True, type=Path)
    e.add_argument("--with-cache", action="store_true")
    c = sub.add_parser("check-release", help="rebuild an export from the "
                       "public repos and check every key and output")
    c.add_argument("export", type=Path)
    c.add_argument("--code", action="append", required=True,
                   metavar="NAME=REPO@REF")
    c.add_argument("--work", required=True, type=Path)
    c.add_argument("--rerun", action="append", default=[], metavar="STEP")
    e.add_argument("--store", help=f"store root (else ${STORE_ENV})")


def run_command(a: Any, store: Store | None) -> int:
    if a.cmd == "export":
        assert store is not None
        rec = export(a.dirs, a.to, store, a.with_cache)
        n = sum(len(v) for r in rec["experiments"].values()
                for v in r["steps"].values())
        print(f"exported {len(rec['experiments'])} experiment(s), {n} step "
              f"outputs, {rec['cache_entries']} cache entries, to {a.to}")
        return 0
    problems = check_release(a.export, [CodeSpec(c) for c in a.code], a.work,
                             a.rerun)
    for p in problems:
        print("FAIL", p)
    print("release check passed" if not problems else
          f"release check failed: {len(problems)} problem(s)")
    return 0 if not problems else 1


"""python -m evalcore run config.json [--dry-run] [--yes] [--recalibrate]
                                     [--shard I/N | slurm | k8s/N]
python -m evalcore merge config.json --shards N
python -m evalcore summarize runs/sweep.jsonl
python -m evalcore list [kind] [--plugin module_or_file.py ...]
python -m evalcore ws new|rebuild|install-configs|run ...   (see build.py)
python -m evalcore ws export|check-release ...               (see export.py)"""

from __future__ import annotations

import argparse
import dataclasses
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .config import _plugins, from_config
from .core.events import format_summary, summarize_events
from .core.shards import check_shard, shard_from_env, shard_from_k8s

if TYPE_CHECKING:
    from .steps import Store


def main(argv: list[str] | None = None) -> int:
    given_argv = sys.argv[1:] if argv is None else argv
    if given_argv[:1] == ["ws"]:        # experiment directories: build.py
        return ws_main(given_argv[1:])
    ap = argparse.ArgumentParser(prog="python -m evalcore")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run an experiment from a JSON config")
    r.add_argument("config")
    r.add_argument("--dry-run", action="store_true",
                   help="calibrate and plan, report the cost, call nothing more")
    r.add_argument("--yes", action="store_true",
                   help="proceed even above options.max_cost")
    r.add_argument("--recalibrate", action="store_true")
    r.add_argument("--shard", metavar="I/N|slurm|k8s/N",
                   help="run only shard I of N (\"slurm\": this array task's, "
                        "\"k8s/N\": this Indexed Job pod's, of N)")
    m = sub.add_parser("merge", help="combine a sharded run, then analyse it")
    m.add_argument("config")
    m.add_argument("--shards", type=int, required=True, metavar="N")
    for p in (r, m):
        p.add_argument("--out", metavar="PATH",
                       help="where the run's outputs go, in place of the "
                            "config's out: a directory, or a .jsonl sink")
    s = sub.add_parser("summarize", help="summarise a sink's event log")
    s.add_argument("sink")
    ls = sub.add_parser("list", help="registered components and their keys")
    ls.add_argument("kind", nargs="?", help="one kind (backend, task, ...)")
    ls.add_argument("--plugin", action="append", default=[],
                    help="import a plugin first (repeatable)")
    a = ap.parse_args(argv)

    if a.cmd == "list":
        from .registry import REGISTRIES
        _plugins(a.plugin, None)
        for kind, reg in REGISTRIES.items():
            if a.kind and kind != a.kind:
                continue
            print(f"{kind}:")
            for name in reg.names():
                keys, context = reg.schema(name)
                args = ", ".join(k if v == "required" else f"{k}={v!r}"
                                 for k, v in keys.items())
                given = f"   [given: {', '.join(context)}]" if context else ""
                print(f"  {name}({args}){given}")
        return 0

    if a.cmd == "summarize":
        print(format_summary(summarize_events(a.sink)))
        return 0
    exp = from_config(a.config, out=a.out)
    if a.cmd == "merge":
        res = exp.merge(a.shards)
        print(f"merged {a.shards} shards into {exp.out}: "
              f"{res.marker['status'] if res.marker else '?'}")
        for i, st in (res.marker or {}).get("shards", {}).items():
            if st != "complete":
                print(f"  shard {i}: {st}")
        for name, table in res.analysis.items():
            print(f"\n{name}:\n{table.to_string(index=False)}")
        print(f"\nreport: {res.report_path}")
        return 0
    if a.shard:
        exp = exp.sharded(*_shard_arg(a.shard))
    exp.options = dataclasses.replace(
        exp.options, dry_run_only=a.dry_run or exp.options.dry_run_only,
        confirm=a.yes or exp.options.confirm,
        recalibrate=a.recalibrate or exp.options.recalibrate)
    res = exp.run()
    if res.dry_run:
        print("plan:", res.dry_run)
    if res.halted:
        print(f"halted: {res.halted}")
    for name, table in res.analysis.items():
        print(f"\n{name}:\n{table.to_string(index=False)}")
    print(f"\nreport: {res.report_path}")
    return 1 if res.halted and res.halted != "dry run only" else 0


def _shard_arg(text: str) -> tuple[int, int]:
    """"3/16" -> (3, 16), "slurm" -> this array task's shard, "k8s/16" ->
    this Indexed Job pod's shard of 16."""
    if text == "slurm":
        return shard_from_env()
    i, sep, n = text.partition("/")
    if not sep or not n.isdigit() or not (i.isdigit() or i == "k8s"):
        raise SystemExit(f"--shard: expected I/N, slurm or k8s/N, got "
                         f"{text!r}")
    if i == "k8s":
        return shard_from_k8s(int(n))
    return check_shard((int(i), int(n)))


# ---- ws: experiment directories (build.py, export.py) -------------------------

def ws_main(argv: Sequence[str]) -> int:
    """`python -m evalcore ws ...`.  build and export are imported here, so
    the other commands do not load them."""
    from .build import (
        IN_BUILD_ENV,
        STORE_ENV,
        CodeSpec,
        _reexec,
        check_build,
        check_imports,
        install_configs,
        new_experiment,
        rebuild,
        run_experiment,
    )
    ap = argparse.ArgumentParser(prog="python -m evalcore ws")
    sub = ap.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("new", help="make an experiment directory")
    n.add_argument("dir", type=Path)
    n.add_argument("--code", action="append", required=True,
                   metavar="NAME=REPO@REF")
    n.add_argument("--template", required=True, metavar="NAME")
    n.add_argument("--from", dest="from_dir", type=Path)
    b = sub.add_parser("rebuild", help="re-pin code repos and record the "
                       "environment (no --code: the environment only)")
    b.add_argument("dir", type=Path)
    b.add_argument("--code", action="append", default=[],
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
    r.add_argument("--force", action="append", default=[],
                   metavar="STEP|CONFIG/STEP",
                   help="rerun a step, in every config or in one")
    for p in (n, b, i, r):
        p.add_argument("--store", help=f"store root (else ${STORE_ENV})")
    _add_export_commands(sub)
    a = ap.parse_args(list(argv))
    if a.cmd == "check-release":      # its store is the export's copy
        return _run_export_command(a, None)
    store = _store(a.store)
    if a.cmd == "export":
        return _run_export_command(a, store)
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


def _store(arg: str | None) -> Store:
    from .build import STORE_ENV
    from .registry import ConfigError
    from .steps import Store
    root = arg or os.environ.get(STORE_ENV)
    if not root:
        raise ConfigError(f"no store: give --store or set ${STORE_ENV}")
    return Store(Path(root).expanduser().resolve())


def _add_export_commands(sub: Any) -> None:
    from .build import STORE_ENV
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


def _run_export_command(a: Any, store: Store | None) -> int:
    from .build import CodeSpec
    from .export import check_release, export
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


if __name__ == "__main__":
    sys.exit(main())

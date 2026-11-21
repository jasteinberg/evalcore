"""Experiment workspaces: configs written as Python objects, resolved to JSON.

    configs/                       the template, as before any experiment
        config.py                  defines configs() -> {name: config}
        defaults/                  one module per component kind: classes
                                   and named defaults
    experiments/<id>/              one experiment: a copy of configs/
        configs/                   edited for it
        resolved_configs/
            <name>-<hash8>/config.json
            index.json             per name: the current hash and earlier ones

An experiment's `configs/config.py` defines `configs()`, returning
{name: config object}.  A config object is a dataclass (or a plain dict)
that `to_dict` turns into a `from_config` dict without "out".  Resolving
builds the Experiment through `from_config`, the one authority on what a
config may say, and takes its resolved config (every default written out,
and "inputs", the sha256 of every file it reads):

    hash = digest(resolved config)[:8]

The resolved config has no "out": where a run writes is decided by
whoever runs it (the step runner puts it in the store under the step key,
see steps.py), so the same resolved config is the same directory however
it is run.  Writing twice changes nothing.  An edited config gets a new
directory, and the index keeps the earlier hash.

Input files are named relative to the workspace and recorded with their
sha256, so a resolved config holds no machine path, its hash is the same
on every machine, and `build(exp_dir, config, out)` refuses an input whose
content changed.  An absolute input path is refused, and so is an
absolute options.cache_dir: a relative one is relative to the store when
the runner builds the experiment (`build(..., cache_root=store root)`), so
every experiment shares one response cache and no config names a machine
path.

`configs/config.py` may also define `steps(exp_dir, resolved, store_root)
-> {name: [Step]}` (resolved: {name: resolved config}; store_root, where a
step built in Python puts its cache) for steps of its own, such as a judge
panel over several configs' runs.  Without it each config is evalcore's run
and analyse steps (`experiment_steps`).  configs() may return {} only when
steps() is defined.

Resolving builds every component, as `python -m evalcore run --dry-run`
does: an "hf" backend loads its weights.

Python is the authoring language, so values can be computed (a grid as
loops, a variant as a function over finished objects).  What is written out
and run is the resolved dict.

Template classes are dataclasses with `kw_only=True`.  A step-class module
must not use `from __future__ import annotations`: `experiment_configs`
purges the `configs` package from sys.modules between workspaces, after
which `typing.get_type_hints` cannot resolve string annotations naming
classes imported earlier.  Named defaults are functions returning fresh
objects, never module-level instances, so an override in one config cannot
leak into another.
"""

from __future__ import annotations

import dataclasses
import fnmatch
import importlib
import json
import re
import sys
import types
import typing
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import from_config, input_files
from .core.records import write_atomic
from .core.spec import digest
from .pipeline import Experiment
from .registry import ConfigError

__all__ = ["REQUIRED", "Resolved", "build", "canonical_json",
           "current_configs", "experiment_configs", "experiment_steps",
           "from_dict", "resolve", "resolve_experiment", "to_dict",
           "write_resolved"]

RESOLVED = "resolved_configs"
INDEX = "index.json"
CONFIG_JSON = "config.json"
SINK = "rows.jsonl"
HASH_LEN = 8
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


class _Required:
    """The value of a template field the experiment must set itself."""

    def __repr__(self) -> str:
        return "REQUIRED"


REQUIRED: Any = _Required()


# ---- object <-> dict -----------------------------------------------------

def to_dict(obj: Any, where: str = "") -> Any:
    """A config object as plain JSON data.  A dataclass becomes a dict of
    its fields, and a field whose value is None is left out (an optional key
    that is absent).  Lists, tuples and dicts are converted item by item.
    A field still REQUIRED, a dict key that is not a string, and any value
    that is not str/int/float/bool are refused by their dotted path."""
    here = where or "config"
    if obj is REQUIRED:
        raise ConfigError(f"{here} is REQUIRED and not set")
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        out = {}
        for f in dataclasses.fields(obj):
            v = getattr(obj, f.name)
            if v is not None:
                out[f.name] = to_dict(v, f"{where}.{f.name}" if where else f.name)
        return out
    if isinstance(obj, (list, tuple)):
        return [to_dict(v, f"{here}[{i}]") for i, v in enumerate(obj)]
    if isinstance(obj, Mapping):
        bad = [k for k in obj if not isinstance(k, str)]
        if bad:
            raise ConfigError(f"{here}: key {bad[0]!r} is not a string")
        return {k: to_dict(v, f"{where}.{k}" if where else k)
                for k, v in obj.items()}
    if isinstance(obj, (str, int, float, bool)):
        return obj
    raise ConfigError(f"{here}: {type(obj).__name__} is not config data")


def _dataclass_in(tp: Any) -> type | None:
    """The dataclass a field annotation names, alone or in `X | None`."""
    if isinstance(tp, type) and dataclasses.is_dataclass(tp):
        return tp
    if isinstance(tp, types.UnionType) or typing.get_origin(tp) is typing.Union:
        found = [a for a in typing.get_args(tp)
                 if isinstance(a, type) and dataclasses.is_dataclass(a)]
        if len(found) > 1:
            raise TypeError(f"{tp}: more than one dataclass in a union")
        return found[0] if found else None
    return None


def _list_of_dataclass(tp: Any) -> type | None:
    """The dataclass X of an annotation `list[X]` or `list[X] | None`."""
    for t in (tp, *typing.get_args(tp)):
        if typing.get_origin(t) is list:
            (item,) = typing.get_args(t)
            return _dataclass_in(item)
    return None


def from_dict(cls: type, data: Any, where: str = "") -> Any:
    """`data` as an instance of dataclass `cls`: every key a field, every
    field without a default present, nested dataclasses (and lists of them)
    converted by their annotations.  Unknown and missing keys are refused by
    name.  Values are not checked here: `from_config` checks them."""
    name = where or cls.__name__
    if not isinstance(data, Mapping):
        raise ConfigError(f"{name}: expected a table, got {type(data).__name__}")
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(data) - set(fields)
    missing = {n for n, f in fields.items()
               if f.default is dataclasses.MISSING
               and f.default_factory is dataclasses.MISSING and n not in data}
    if unknown:
        raise ConfigError(f"{name}: unknown keys {sorted(unknown)}")
    if missing:
        raise ConfigError(f"{name}: missing keys {sorted(missing)}")
    hints = typing.get_type_hints(cls)
    kw = {}
    for k, v in data.items():
        sub, item = _dataclass_in(hints[k]), _list_of_dataclass(hints[k])
        if sub is not None and v is not None:
            kw[k] = from_dict(sub, v, f"{name}.{k}")
        elif item is not None and v is not None:
            if not isinstance(v, list):
                raise ConfigError(f"{name}.{k}: expected a list of tables")
            kw[k] = [from_dict(item, x, f"{name}.{k}[{i}]")
                     for i, x in enumerate(v)]
        else:
            kw[k] = v
    return cls(**kw)


# ---- resolving -------------------------------------------------------------

@dataclass(frozen=True)
class Resolved:
    """One resolved config: its name, content hash and content (no "out")."""
    name: str
    hash: str
    config: dict[str, Any]

    @property
    def dirname(self) -> str:
        return f"{self.name}-{self.hash}"


def canonical_json(config: Mapping[str, Any]) -> str:
    """The text a resolved config is written as: sorted keys, indent 2,
    a trailing newline.  Non-JSON values raise (no `default=`)."""
    return json.dumps(config, indent=2, sort_keys=True,
                      ensure_ascii=False, allow_nan=False) + "\n"


def resolve(name: str, obj: Any, base: Path) -> Resolved:
    """Config object `obj`, built through `from_config` with its inputs
    found against `base` (the workspace), and returned as the resolved
    config without "out", its input paths as given (relative to `base`)."""
    if not isinstance(name, str) or not NAME.match(name):
        raise ConfigError(f"name {name!r} is not a file-safe name")
    raw = to_dict(obj, name)
    if not isinstance(raw, dict):
        raise ConfigError(f"{name}: a config is a table, got "
                          f"{type(raw).__name__}")
    if "out" in raw:
        raise ConfigError(f"{name}: sets 'out', which whoever runs the "
                          f"config assigns")
    given = input_files(raw)
    absolute = sorted(loc for loc, p in given.items() if Path(p).is_absolute())
    cache = raw.get("options", {}).get("cache_dir")
    if isinstance(cache, str) and Path(cache).is_absolute():
        absolute.append("options.cache_dir")
    if absolute:
        raise ConfigError(f"{name}: {absolute} absolute: name inputs relative "
                          f"to the workspace, and the cache relative to the "
                          f"store, so the config holds no machine path")
    exp = build(base, raw, SINK)
    if exp.config is None:          # from_config always sets it
        raise AssertionError("from_config returned no resolved config")
    cfg = {k: v for k, v in exp.config.items() if k != "out"}
    # from_config made the paths absolute to find them; record them as given
    task = cfg["task"]
    for key in ("path", "corpus"):
        if f"task.{key}" in given:
            task[key] = given[f"task.{key}"]
    if "plugins" in cfg:
        cfg["plugins"] = list(raw["plugins"])
    return Resolved(name, digest(cfg)[:HASH_LEN], cfg)


def build(exp_dir: Path, config: Mapping[str, Any], out: str | Path,
          cache_root: Path | None = None) -> Experiment:
    """The Experiment a resolved config describes, writing to `out`, with
    its inputs found in the workspace at `exp_dir` (and, when the config
    records "inputs", refused unless each still has that sha256), and a
    relative options.cache_dir under `cache_root` when given."""
    if "out" in config:
        raise ConfigError("build: the config sets 'out'; pass it as out")
    cfg = dict(config)
    opts = dict(cfg.get("options", {}))
    cache = opts.get("cache_dir")
    if (cache_root is not None and isinstance(cache, str)
            and not Path(cache).is_absolute()):
        cfg["options"] = {**opts, "cache_dir": str(cache_root / cache)}
    return from_config({**cfg, "out": str(out)}, base=exp_dir.resolve())


def _purge(package: str) -> None:
    for m in [m for m in sys.modules
              if m == package or m.startswith(package + ".")]:
        del sys.modules[m]


def _call(exp_dir: Path, fn: str, *args: Any, required: bool = True) -> Any:
    """`fn(*args)` from the experiment's own configs/config.py (never
    another workspace's copy, though all are the package `configs`), or
    None when it is not defined and not required.  The package is purged
    before and after, so the next workspace imports its own."""
    exp_dir = exp_dir.resolve()
    path = exp_dir / "configs" / "config.py"
    if not path.is_file():
        raise ConfigError(f"{exp_dir}: no configs/config.py")
    _purge("configs")
    sys.path.insert(0, str(exp_dir))
    try:
        mod = importlib.import_module("configs.config")
        if Path(str(mod.__file__)).resolve() != path:
            raise ConfigError(f"imported {mod.__file__}, not {path}")
        if not hasattr(mod, fn):
            if required:
                raise ConfigError(f"{path}: defines no {fn}()")
            return None
        return getattr(mod, fn)(*args)
    finally:
        sys.path.remove(str(exp_dir))
        _purge("configs")


def experiment_configs(exp_dir: Path) -> dict[str, Any]:
    """{name: config object}: the experiment's configs()."""
    path = exp_dir.resolve() / "configs" / "config.py"
    objs = _call(exp_dir, "configs")
    if not isinstance(objs, Mapping):
        raise ConfigError(f"{path}: configs() must return {{name: config}}, "
                          f"got {type(objs).__name__}")
    return dict(objs)


def experiment_steps(exp_dir: Path, resolved: Sequence[Resolved],
                     cache_root: Path | None = None) -> dict[str, list[Any]]:
    """{name: [steps]}: the experiment's own steps(exp_dir, {name: resolved
    config}, cache_root) when config.py defines it, else evalcore's run and
    analyse steps for each config (cache_root: see build)."""
    from .steps import ExperimentSteps  # steps imports this module
    by_name = {r.name: r.config for r in resolved}
    own = _call(exp_dir, "steps", exp_dir.resolve(), by_name, cache_root,
                required=False)
    if own is None and not by_name:
        raise ConfigError(f"{exp_dir}: configs() returned nothing and "
                          f"config.py defines no steps()")
    if own is not None:
        if not isinstance(own, Mapping):
            raise ConfigError(f"{exp_dir}: steps() must return {{name: "
                              f"[steps]}}, got {type(own).__name__}")
        return {n: list(v) for n, v in own.items()}
    return {n: ExperimentSteps(exp_dir, c, cache_root=cache_root).steps()
            for n, c in by_name.items()}


def resolve_experiment(exp_dir: Path) -> list[Resolved]:
    """Every config of the experiment at `exp_dir`, resolved, in name
    order.  Relative inputs are found against the workspace directory."""
    objs = experiment_configs(exp_dir)
    return [resolve(n, objs[n], exp_dir.resolve()) for n in sorted(objs)]


def _read_index(root: Path) -> dict[str, dict[str, Any]]:
    ip = root / INDEX
    if not ip.exists():
        return {}
    index = json.loads(ip.read_text())
    for name, entry in index.items():
        if set(entry) - {"current", "history"} or "history" not in entry:
            raise ConfigError(f"{ip}: entry {name!r} is not "
                              f"{{current, history}}")
    return index


def _write_text(path: Path, text: str) -> None:
    write_atomic(path, lambda tmp: tmp.write_text(text))


def write_resolved(exp_dir: Path, resolved: Iterable[Resolved]
                   ) -> dict[str, list[str]]:
    """Write each resolved config to resolved_configs/<name>-<hash>/ and
    update the index.  An existing config.json must hold exactly the same
    text, else it is refused (it was edited by hand).  Returns the names by
    what happened: new, changed (a new hash for a known name), unchanged,
    dropped (in the index, no longer produced: "current" removed, the
    history kept)."""
    root = exp_dir / RESOLVED
    root.mkdir(exist_ok=True)
    index = _read_index(root)
    report: dict[str, list[str]] = {"new": [], "changed": [], "unchanged": [],
                                    "dropped": []}
    produced: set[str] = set()
    for r in resolved:
        if r.name in produced:
            raise ConfigError(f"{exp_dir.name}: name {r.name!r} given twice")
        produced.add(r.name)
        f = root / r.dirname / CONFIG_JSON
        text = canonical_json(r.config)
        if f.exists():
            if f.read_text() != text:
                raise ConfigError(f"{f} differs from its resolved config: "
                                  f"it was edited by hand")
        else:
            f.parent.mkdir(exist_ok=True)
            _write_text(f, text)
        entry = index.setdefault(r.name, {"history": []})
        if entry.get("current") == r.hash:
            report["unchanged"].append(r.name)
        else:
            report["changed" if entry["history"] else "new"].append(r.name)
            entry["current"] = r.hash
            if r.hash not in entry["history"]:
                entry["history"].append(r.hash)
    for name, entry in index.items():
        if name not in produced and "current" in entry:
            del entry["current"]
            report["dropped"].append(name)
    _write_text(root / INDEX,
                json.dumps(dict(sorted(index.items())), indent=2) + "\n")
    return {k: sorted(v) for k, v in report.items()}


def current_configs(exp_dir: Path, pattern: str = "*") -> dict[str, Path]:
    """{name: config.json} of each config the experiment currently has
    whose name matches the fnmatch `pattern`, in name order.  Configs are
    looked up by name, never by globbing directories."""
    root = exp_dir / RESOLVED
    if not (root / INDEX).is_file():
        raise ConfigError(f"{exp_dir}: no {RESOLVED}/{INDEX} (resolve first)")
    return {n: root / f"{n}-{e['current']}" / CONFIG_JSON
            for n, e in sorted(_read_index(root).items())
            if "current" in e and fnmatch.fnmatchcase(n, pattern)}

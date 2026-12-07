"""Steps, the store, and the runner that links a workspace to the store.

A pipeline is a sequence of steps per config.  A step reads the outputs of
earlier steps (its `inputs`, by step name) and writes one output directory.
Each output lives once, in the store, under its step key:

    <store>/steps/<kind>-<key16>/        the output, FINISHED.json written last
    <workspace>/outputs/<config>/<name>  -> that entry (a relative link)

    key = step.key(upstream)     upstream: {input name: Done(path, output_hash,
                                                     rows_hash)}

Downstream keys read an input's `key_hash`: its rows_hash where the step
gives one (an evalcore run: the rows an analysis reads, in any order,
records.rows_digest), else its output_hash.  A run with several workers
writes its rows in the order the calls return, so two runs of one job
differ in bytes but not in rows, and keyed on bytes they would store one
analysis twice.  output_hash stays the hash of the bytes for every entry,
and an entry finished before rows_hash existed has none, so what it keys
downstream is what it keyed when it finished.

The key states what the output IS, so two configs (or two experiments)
whose step has the same key share one stored output, and a step reruns
only when its key changes.  Code is not in the key: every FINISHED.json
records the checkout that made it, and `force` reruns a step whose key is
unchanged (the previous output is kept, renamed, never deleted).

A step is done when its entry holds FINISHED.json with that key.  An
entry without it is an unfinished run: running again resumes it (for an
evalcore run, by unit id, so finished calls are not repeated).

evalcore's own steps (`ExperimentSteps`) are two:

    evalcore.run      key = Experiment.job_hash(): task items in full, the
                      request keys, backend identity, repeats.  Workers,
                      retries and cache_dir do not enter, so changing them
                      reuses the output.  The entry holds the sink, its
                      manifest and events, the calibration, the marker and
                      run.json.  No analyses.
    evalcore.analyse  key = digest(resolved config, the run's rows hash:
                      its kept rows in any order, records.rows_digest).
                      The entry holds those rows in canonical order
                      (records.kept_lines) as its sink, links the files
                      beside the run's sink, and holds the analysis CSVs
                      and its own run.json.

So editing an analysis reruns only the analysis, with no model calls, and
two experiments with the same job but different analyses do not write
into one directory.

Drafted with the assistance of Claude (Anthropic).
"""

from __future__ import annotations

import copy
import json
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from .core.records import kept_lines, rows_digest, utc_now, write_text_atomic
from .core.spec import digest, file_sha256
from .pipeline import Experiment
from .provenance import checkout
from .registry import ConfigError
from .workspace import NAME, SINK, Resolved, _call, build

__all__ = ["Done", "ExperimentSteps", "FunctionStep", "PlanRow",
           "PythonExperiments", "Step", "StepIncomplete", "Store", "run_steps"]

FINISHED = "FINISHED.json"
KEY_LEN = 16
STEPS_JSON = "steps.json"
OUTPUTS = "outputs"


class StepIncomplete(RuntimeError):
    """A step ran but its output is not finished (a halted or incomplete
    evalcore run): no FINISHED.json is written, so nothing downstream runs
    on it, and the next run resumes the entry."""


@dataclass(frozen=True)
class Done:
    """A finished upstream output: where it is and what it holds.
    `rows_hash` is None for a step that gives none, and for an entry
    finished before steps recorded it."""
    path: Path
    output_hash: str
    rows_hash: str | None = None

    @property
    def key_hash(self) -> str:
        """What a downstream key reads (module docstring)."""
        return self.rows_hash if self.rows_hash is not None else self.output_hash

    @classmethod
    def from_finished(cls, path: Path, fin: Mapping[str, Any]) -> Done:
        """The output of the entry at `path`, from its FINISHED.json `fin`.
        An entry finished before rows_hash was recorded has none."""
        return cls(path, fin["output_hash"],
                   fin["rows_hash"] if "rows_hash" in fin else None)


class Step(Protocol):
    """One step of a pipeline.

    kind         the store namespace ("evalcore.run"): entries are
                 <kind>-<key16>, so steps of different kinds never share one
    name         the step's name within its config's pipeline, which is the
                 link name and what later steps list in `inputs`
    inputs       names of earlier steps whose outputs this one reads
    key          what the output is, from the step's config and its
                 inputs' output hashes; never from a file path
    run          write the output into `out` (the store entry), resuming
                 what is there; raise StepIncomplete if it is not finished.
                 It may return a note on a finished but imperfect output
                 ("2 error rows"): FINISHED.json keeps it and every later
                 plan shows it, so a done step's errors stay visible
    output_hash  the content hash of what downstream steps read

    A step may also define release(): run_steps calls it once its config's
    steps are all planned or run, to drop what it holds in memory (a
    built Experiment holds a local model's weights).  And rows_hash(out):
    a hash of the output that ignores what downstream steps do not read
    (the order of an evalcore sink's rows), recorded beside output_hash
    and read by downstream keys in its place (`Done.key_hash`)."""

    @property
    def kind(self) -> str: ...

    @property
    def name(self) -> str: ...

    @property
    def inputs(self) -> Sequence[str]: ...

    def key(self, upstream: Mapping[str, Done]) -> str: ...

    def run(self, out: Path, upstream: Mapping[str, Done]) -> str | None: ...

    def output_hash(self, out: Path) -> str: ...


# ---- the store -----------------------------------------------------------------

@dataclass(frozen=True)
class Store:
    """Step outputs by kind and key, under `root`/steps."""
    root: Path

    def entry(self, kind: str, key: str) -> Path:
        if not NAME.match(kind):
            raise ConfigError(f"step kind {kind!r} is not a file-safe name")
        if len(key) < KEY_LEN:
            raise ConfigError(f"step key {key!r}: shorter than {KEY_LEN}")
        return self.root / "steps" / f"{kind}-{key[:KEY_LEN]}"

    def finished(self, kind: str, key: str) -> dict[str, Any] | None:
        """The entry's FINISHED.json, or None.  One naming the same
        16-character prefix but another full key is refused (a prefix
        collision, or a hand-made entry)."""
        f = self.entry(kind, key) / FINISHED
        if not f.exists():
            return None
        rec: dict[str, Any] = json.loads(f.read_text())
        if rec["kind"] != kind or rec["key"] != key:
            raise ConfigError(f"{f}: records {rec['kind']} {rec['key']}, "
                              f"not {kind} {key}")
        return rec

    def finish(self, kind: str, key: str, output_hash: str,
               note: str | None = None, rows_hash: str | None = None
               ) -> dict[str, Any]:
        """Write FINISHED.json, last, into the entry.  rows_hash is
        written only when the step gives one."""
        rec = {"kind": kind, "key": key, "output_hash": output_hash,
               "finished_at": utc_now(), "code": checkout(), "note": note}
        if rows_hash is not None:
            rec["rows_hash"] = rows_hash
        text = json.dumps(rec, indent=2, sort_keys=True) + "\n"
        write_text_atomic(self.entry(kind, key) / FINISHED, text)
        return rec

    def set_aside(self, kind: str, key: str) -> Path | None:
        """Rename an existing entry to <entry>.replaced-<time>[-<n>], so a
        forced rerun starts empty and nothing is deleted.  The time is to the
        second, so a second set-aside within it takes the next free n.
        Returns the new name."""
        e = self.entry(kind, key)
        if not e.exists():
            return None
        stamp = utc_now().replace(":", "").replace("-", "")
        dest = e.with_name(f"{e.name}.replaced-{stamp}")
        n = 1
        while dest.exists():
            n += 1
            dest = e.with_name(f"{e.name}.replaced-{stamp}-{n}")
        e.rename(dest)
        return dest


def link(link_path: Path, target: Path) -> None:
    """`link_path` -> `target` as a RELATIVE symlink, replacing an existing
    link (never a real file or directory).  The relative path is taken from
    the link's resolved parent to the target's resolved parent: resolving
    the target itself would follow a link that is the target."""
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if link_path.is_symlink():
        link_path.unlink()
    elif link_path.exists():
        raise ConfigError(f"{link_path}: exists and is not a link")
    rel = os.path.relpath(target.parent.resolve() / target.name,
                          link_path.parent.resolve())
    link_path.symlink_to(rel)


# ---- the runner ----------------------------------------------------------------

@dataclass(frozen=True)
class PlanRow:
    """One step of one config, as the runner found (and left) it."""
    config: str
    step: str
    kind: str
    key: str | None          # None while an input is not finished
    status: str              # done | ran | to run | waits | linked
    reason: str


def run_steps(exp_dir: Path, store: Store,
              pipelines: Mapping[str, Sequence[Step]], mode: str,
              force: frozenset[str] = frozenset(),
              labels: Mapping[str, Mapping[str, str]] | None = None
              ) -> list[PlanRow]:
    """Plan, link or run every config's steps in order, configs in the
    order of `pipelines`.

    A step's input "s" is step s of its own config; "c/s" is step s of
    config c, which must come earlier (a study-level step reading every
    config's run, e.g. a judge panel over three conditions).

    mode "dry-run"  report each step's key and whether it is done; no
                    step runs, nothing is written
    mode "link"     link finished outputs into outputs/<config>/<step>;
                    nothing runs
    mode "run"      run every step not done (or named in `force`, as
                    "step" for every config or "config/step"), then
                    link.  An entry several configs share reruns once
                    under `force`, by the first config naming it

    The keys found are written to <exp_dir>/steps.json ({config: {step:
    {kind, key}}}) in "link" and "run", so the experiment's tracked text
    names its outputs and `link` rebuilds the links from the store.
    `labels` holds, for the configs it names, fields added to each of
    their step records there (ws run: each resolved config's hash, which
    export checks against the current configs; a pipeline of config.py's
    own steps() that is not a config has none)."""
    if mode not in ("dry-run", "link", "run"):
        raise ConfigError(f"mode {mode!r}: dry-run, link or run")
    # "step" forces that step in every config, "config/step" in one
    names = {n for c, steps in pipelines.items() for s in steps
             for n in (s.name, f"{c}/{s.name}")}
    unknown = sorted(force - names)
    if unknown:
        raise ConfigError(f"force: no step named {unknown}")
    rows: list[PlanRow] = []
    record: dict[str, dict[str, dict[str, str]]] = {}
    done: dict[str, Done] = {}          # "config/step" -> its output
    seen: set[str] = set()              # "config/step" already listed
    # (kind, key) -> the "config/step" that forced it.  Configs share an
    # entry by key, so a forced step reruns once per invocation: a second
    # rerun would replace the output the first one's downstream steps
    # were keyed on.
    forced: dict[tuple[str, str], str] = {}
    # (kind, key) -> the first "config/step" that used the entry as done
    used: dict[tuple[str, str], str] = {}
    for config in pipelines:
        for step in pipelines[config]:
            me = f"{config}/{step.name}"
            if me in seen:
                raise ConfigError(f"{config}: step {step.name!r} twice")
            path = {i: (i if "/" in i else f"{config}/{i}") for i in step.inputs}
            late = [i for i in step.inputs if path[i] not in seen]
            if late:
                raise ConfigError(f"{config}: step {step.name!r} reads "
                                  f"{late}, which do not come before it")
            seen.add(me)
            waiting = [i for i in step.inputs if path[i] not in done]
            if waiting:
                rows.append(PlanRow(config, step.name, step.kind, None,
                                    "waits", f"after {waiting}"))
                continue
            upstream = {i: done[path[i]] for i in step.inputs}
            key = step.key(upstream)
            fin = store.finished(step.kind, key)
            entry = store.entry(step.kind, key)
            first = forced.get((step.kind, key))
            named = step.name in force or me in force
            # in a run, a later sharer of a forced entry finds it rerun;
            # in a plan, nothing ran, so it shows as forced too
            forcing = named and (first is None or mode != "run")
            if forcing and first is None and (step.kind, key) in used:
                raise ConfigError(
                    f"force {me}: its output is {used[(step.kind, key)]}'s "
                    f"too, which this invocation has already used; a rerun "
                    f"would replace it under that config's later steps.  "
                    f"Force {step.name} (every config) instead")
            status, reason = _status(fin, forcing, first, entry)
            if named and first is None:
                forced[(step.kind, key)] = me
            if mode == "run" and status == "to run":
                if forcing:
                    aside = store.set_aside(step.kind, key)
                    reason += f"; previous kept as {aside.name}" if aside else ""
                fin, note = _run_and_finish(store, step, key, entry, upstream)
                status = "ran"
                if note:
                    reason += f"; {note}"
            if fin is not None and status in ("done", "ran"):
                done[me] = Done.from_finished(entry, fin)
                used.setdefault((step.kind, key), me)
                if mode != "dry-run":
                    link(exp_dir / OUTPUTS / config / step.name, entry)
                    record.setdefault(config, {})[step.name] = {
                        "kind": step.kind, "key": key,
                        **(labels or {}).get(config, {})}
            rows.append(PlanRow(config, step.name, step.kind, key, status,
                                reason))
        for step in pipelines[config]:
            release = getattr(step, "release", None)   # optional (Step)
            if release is not None:
                release()
    if mode != "dry-run":
        text = json.dumps(record, indent=2, sort_keys=True) + "\n"
        write_text_atomic(exp_dir / STEPS_JSON, text)
    return rows


def _status(fin: Mapping[str, Any] | None, forcing: bool, first: str | None,
            entry: Path) -> tuple[str, str]:
    """A step's status before anything runs, and why: "done" when its entry
    is finished (FINISHED.json `fin`) and not being forced, else "to run"
    (forced, an unfinished entry that resumes, or no entry).  `first` is
    the "config/step" that already forced this entry in this invocation."""
    if fin is not None and not forcing:
        reason = fin["finished_at"]
        if fin.get("note"):
            reason += f"; {fin['note']}"
        if first is not None:
            reason += f"; forced once, by {first}"
        return "done", reason
    if forcing:
        return "to run", ("forced" if first is None else
                          f"forced; runs once, by {first}")
    if entry.exists():
        return "to run", "unfinished output (resumes)"
    return "to run", "no output"


def _run_and_finish(store: Store, step: Step, key: str, entry: Path,
                    upstream: Mapping[str, Done]
                    ) -> tuple[dict[str, Any], str | None]:
    """Run `step` into `entry` and write its FINISHED.json: the record
    written, and the step's note.  rows_hash is recorded only for a step
    that defines it (Step)."""
    entry.mkdir(parents=True, exist_ok=True)
    note = step.run(entry, upstream)
    rows_of = getattr(step, "rows_hash", None)  # optional (Step)
    fin = store.finish(step.kind, key, step.output_hash(entry), note,
                       rows_of(entry) if rows_of is not None else None)
    return fin, note


def format_plan(rows: Sequence[PlanRow]) -> str:
    lines = []
    for r in rows:
        key = r.key[:KEY_LEN] if r.key else "-"
        lines.append(f"{r.config:24} {r.step:12} {key:16} {r.status:7} "
                     f"{r.reason}")
    return "\n".join(lines)


def broken_links(exp_dir: Path) -> list[Path]:
    """Links under outputs/ whose target does not exist."""
    root = exp_dir / OUTPUTS
    if not root.exists():
        return []
    return sorted(p for p in root.rglob("*") if p.is_symlink()
                  and not p.exists())


# ---- evalcore's steps ------------------------------------------------------------

ConfigFor = Callable[[Mapping[str, Done]], Mapping[str, Any]]


@dataclass
class ExperimentSteps:
    """An evalcore config as two steps, `run` then `analyse` (see the
    module docstring).  `config` is a resolved config without "out"
    (workspace.resolve), or a function of the upstream outputs returning
    one, for a config that reads an earlier step's output (its file
    task's path named from `upstream[name].path`).  `inputs` names those
    earlier steps.  Relative inputs are found against `exp_dir`, and a
    relative cache_dir under `cache_root` (the store root, from ws run).

    Building an Experiment loads a local model's weights, so it is built
    once per job and reused: the run step's key builds it, the run step
    runs it, and the analyse step runs a copy pointed at its own entry."""

    exp_dir: Path
    config: Mapping[str, Any] | ConfigFor
    inputs: Sequence[str] = ()
    run_name: str = "run"
    analyse_name: str = "analyse"
    cache_root: Path | None = None
    _built: dict[str, Experiment] = field(default_factory=dict, init=False,
                                          repr=False)

    def steps(self) -> list[Step]:
        return [_RunStep(self), _AnalyseStep(self)]

    def resolved(self, upstream: Mapping[str, Done]) -> dict[str, Any]:
        cfg = (self.config(upstream) if callable(self.config)
               else self.config)
        if "out" in cfg:
            raise ConfigError("ExperimentSteps: the config sets 'out', which "
                              "the store entry decides")
        return dict(cfg)

    def experiment(self, upstream: Mapping[str, Done]) -> Experiment:
        """The Experiment for these upstream outputs, built once (keyed on
        the resolved config), its out in a temporary directory until a
        step points it at its entry."""
        cfg = self.resolved(upstream)
        k = digest(cfg)
        if k not in self._built:
            with tempfile.TemporaryDirectory() as tmp:
                self._built[k] = build(self.exp_dir, cfg, Path(tmp) / SINK,
                                       self.cache_root)
        return self._built[k]


def experiment_steps(exp_dir: Path, resolved: Sequence[Resolved],
                     cache_root: Path | None = None) -> dict[str, list[Any]]:
    """{name: [steps]}: the experiment's own steps(exp_dir, {name: resolved
    config}, cache_root) when config.py defines it, else evalcore's run and
    analyse steps for each config (cache_root: see build)."""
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


def _finished(label: str, step: str, res: Any, out: Path) -> str | None:
    """None for a complete run, a note naming its error rows for a run
    complete with errors (errors are rows: --force STEP retries them, and
    the cache serves every ok row again); StepIncomplete otherwise."""
    marker = res.marker or {}
    status = marker.get("status")
    if status == "complete":
        return None
    if status == "complete_with_errors":
        counts = marker.get("counts", {})
        bad = {k: counts[k] for k in ("error", "tool_error") if counts.get(k)}
        return f"{label}: error rows {bad} (--force {step} retries them)"
    raise StepIncomplete(f"{label}: ended {status!r} in {out}; run again to "
                         f"resume")


def _point_at(exp: Experiment, out: Path) -> Experiment:
    """A shallow copy of `exp` writing to `out` (the backend shared, so no
    model is loaded again).  The job hash does not read `out`, so a key
    computed before stays the key; the resolved config records the new
    out."""
    exp = copy.copy(exp)
    exp.out = out
    out.parent.mkdir(parents=True, exist_ok=True)
    if exp.config is not None:
        exp.config = {**exp.config, "out": str(out)}
    return exp


@dataclass
class _RunStep:
    owner: ExperimentSteps
    kind: str = "evalcore.run"

    @property
    def name(self) -> str:
        return self.owner.run_name

    @property
    def inputs(self) -> Sequence[str]:
        return self.owner.inputs

    def key(self, upstream: Mapping[str, Done]) -> str:
        return self.owner.experiment(upstream).job_hash()

    def run(self, out: Path, upstream: Mapping[str, Done]) -> str | None:
        exp = _point_at(self.owner.experiment(upstream), out / SINK)
        exp.analyse = None
        return _finished(self.name, self.name, exp.run(), out)

    def output_hash(self, out: Path) -> str:
        return file_sha256(out / SINK)

    def rows_hash(self, out: Path) -> str:
        return rows_digest(out / SINK)

    def release(self) -> None:
        self.owner._built.clear()


@dataclass
class _AnalyseStep:
    owner: ExperimentSteps
    kind: str = "evalcore.analyse"

    @property
    def name(self) -> str:
        return self.owner.analyse_name

    @property
    def inputs(self) -> Sequence[str]:
        return (*self.owner.inputs, self.owner.run_name)

    def key(self, upstream: Mapping[str, Done]) -> str:
        return digest({"config": self.owner.resolved(upstream),
                       "rows": upstream[self.owner.run_name].key_hash})

    def run(self, out: Path, upstream: Mapping[str, Done]) -> None:
        run_dir = upstream[self.owner.run_name].path
        # the run's sink and the files beside it that analyses read; what
        # the analyse and report stages write is this step's own
        own = {f"{SINK}.{n}" for n in ("analysis", "run.json", "config.json",
                                       "done", "repo.patch", "script.py")}
        for f in sorted(run_dir.iterdir()):
            if (f.name.startswith(SINK) and f.name != SINK
                    and f.name not in own):
                link(out / f.name, f)
        # the sink itself in canonical form: the rows to_frame keeps, in an
        # order fixed by their content, so the analysis is a function of the
        # rows hash in this step's key whatever order the run wrote them in
        # (a float metric's within-cluster sums depend on the order)
        write_text_atomic(out / SINK,
                          "".join(line + "\n"
                                  for line in kept_lines(run_dir / SINK)))
        exp = _point_at(self.owner.experiment(upstream), out / SINK)
        exp.calibrate = exp.dry_run = exp.execute = None
        exp.run()

    def output_hash(self, out: Path) -> str:
        adir = out / f"{SINK}.analysis"
        files = sorted(adir.iterdir()) if adir.exists() else []
        return digest({f.name: file_sha256(f) for f in files})


# ---- steps built in Python -------------------------------------------------------

BuildExperiments = Callable[[Mapping[str, Done]], Mapping[str, Experiment]]


@dataclass
class PythonExperiments:
    """Named Experiments built in Python from the upstream outputs (a judge
    panel: one Experiment per judge over answers read from earlier runs),
    run into one entry as <name>.jsonl each.

        key = digest({name: Experiment.job_hash()})

    so it is what every one of them is, by the same definition as an
    evalcore run step's key.  `build` may give any out: each Experiment is
    pointed at the entry before it runs.  Building happens once per set of
    upstream hashes, and the key is computed from that build."""

    kind: str
    name: str
    build: BuildExperiments
    inputs: Sequence[str] = ()
    _built: dict[str, dict[str, Experiment]] = field(
        default_factory=dict, init=False, repr=False)

    def _experiments(self, upstream: Mapping[str, Done]) -> dict[str, Experiment]:
        k = digest({i: d.key_hash for i, d in sorted(upstream.items())})
        if k not in self._built:
            exps = dict(self.build(upstream))
            bad = [n for n in exps if not NAME.match(n)]
            if not exps or bad:
                raise ConfigError(f"{self.name}: build gave {sorted(exps)}; "
                                  f"names must be file-safe and not none")
            self._built[k] = exps
        return self._built[k]

    def key(self, upstream: Mapping[str, Done]) -> str:
        return digest({n: e.job_hash() for n, e in
                       sorted(self._experiments(upstream).items())})

    def run(self, out: Path, upstream: Mapping[str, Done]) -> str | None:
        notes = [_finished(f"{self.name}/{n}", self.name,
                           _point_at(exp, out / f"{n}.jsonl").run(), out)
                 for n, exp in sorted(self._experiments(upstream).items())]
        return "; ".join(n for n in notes if n) or None

    def output_hash(self, out: Path) -> str:
        return digest({f.name: file_sha256(f) for f in _sinks(out)})

    def rows_hash(self, out: Path) -> str:
        return digest({f.name: rows_digest(f) for f in _sinks(out)})


def _sinks(out: Path) -> list[Path]:
    """The sinks of a PythonExperiments entry, without their event logs and
    manifests."""
    return [f for f in sorted(out.glob("*.jsonl"))
            if not f.name.endswith((".events.jsonl", ".manifest.jsonl"))]


StepFunction = Callable[[Mapping[str, Done], Path], None]


@dataclass
class FunctionStep:
    """A Python function of the upstream outputs that writes files into its
    entry (a cross-run analysis, a report).

        key = digest({"config": config, "inputs": {input: key_hash}})

    `config` states every value that changes the result (seeds, criteria,
    thresholds) as JSON; the function's code is not in the key, like any
    step's.  The output hash covers every file the function wrote."""

    kind: str
    name: str
    fn: StepFunction
    config: Mapping[str, Any]
    inputs: Sequence[str] = ()

    def key(self, upstream: Mapping[str, Done]) -> str:
        return digest({"config": dict(self.config),
                       "inputs": {i: d.key_hash
                                  for i, d in sorted(upstream.items())}})

    def run(self, out: Path, upstream: Mapping[str, Done]) -> None:
        self.fn(upstream, out)

    def output_hash(self, out: Path) -> str:
        return digest({p.relative_to(out).as_posix(): file_sha256(p)
                       for p in sorted(out.rglob("*"))
                       if p.is_file() and p.name != FINISHED})

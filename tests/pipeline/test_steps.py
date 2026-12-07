"""Steps, the store and the runner.

The runner's logic is tested on toy steps that count their runs (expected
counts by hand).  evalcore's own steps are tested against the JSON route
(`from_config` and `Experiment.run`, which predate the steps): the run
step's key is that experiment's job hash, and the analyse step writes the
CSVs that route writes."""

from __future__ import annotations

import hashlib
import json
import os
import types
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from support.runner import jsonl_text, write_jsonl

from evalcore import digest, from_config
from evalcore.core.records import rows_digest
from evalcore.registry import ConfigError
from evalcore.steps import (
    Done,
    ExperimentSteps,
    FunctionStep,
    StepIncomplete,
    Store,
    broken_links,
    run_steps,
)
from evalcore.workspace import resolve

pytestmark = pytest.mark.filterwarnings(
    # plumbing fixtures are deliberately tiny. Caveats are tested in test_stats
    "ignore:.*carry caveats:RuntimeWarning")


# ---- toy steps ---------------------------------------------------------------

@dataclass
class Writes:
    """Writes `value` (plus its input's text) to out/value.txt."""
    name: str
    value: str
    inputs: Sequence[str] = ()
    kind: str = "toy"
    runs: list[Path] = field(default_factory=list)
    fail: bool = False

    def key(self, upstream: Mapping[str, Done]) -> str:
        return digest({"value": self.value,
                       "up": {k: d.output_hash for k, d in upstream.items()}})

    def run(self, out: Path, upstream: Mapping[str, Done]) -> None:
        self.runs.append(out)
        text = self.value + "".join((d.path / "value.txt").read_text()
                                    for d in upstream.values())
        (out / "value.txt").write_text(text)
        if self.fail:
            raise StepIncomplete("halted")

    def output_hash(self, out: Path) -> str:
        return hashlib.sha256((out / "value.txt").read_bytes()).hexdigest()


def toy(a: str = "A", b: str = "B") -> tuple[Writes, Writes]:
    return Writes("gen", a), Writes("fit", b, inputs=("gen",))


def test_entry_layout(tmp_path):
    key = "0123456789abcdef" + "f" * 16
    assert (Store(tmp_path).entry("toy", key)
            == tmp_path / "steps" / "toy-0123456789abcdef")


def test_first_run_runs_all_then_all_are_done(tmp_path):
    store, ws = Store(tmp_path / "store"), tmp_path / "ws"
    gen, fit = toy()
    rows = run_steps(ws, store, {"c": [gen, fit]}, "run")
    assert [r.status for r in rows] == ["ran", "ran"]
    assert (ws / "outputs" / "c" / "fit" / "value.txt").read_text() == "BA"
    rows = run_steps(ws, store, {"c": [gen, fit]}, "run")
    assert [r.status for r in rows] == ["done", "done"]
    assert len(gen.runs) == len(fit.runs) == 1


def test_only_steps_downstream_of_a_change_rerun(tmp_path):
    store, ws = Store(tmp_path / "store"), tmp_path / "ws"
    run_steps(ws, store, {"c": list(toy())}, "run")
    gen, fit = toy(b="B2")                     # only fit changed
    assert [r.status for r in run_steps(ws, store, {"c": [gen, fit]}, "run")
            ] == ["done", "ran"]
    gen, fit = toy(a="A2")                     # gen changed: both rerun
    assert [r.status for r in run_steps(ws, store, {"c": [gen, fit]}, "run")
            ] == ["ran", "ran"]
    assert (ws / "outputs" / "c" / "fit" / "value.txt").read_text() == "BA2"


def test_two_configs_with_one_key_share_one_output(tmp_path):
    store, ws = Store(tmp_path / "store"), tmp_path / "ws"
    gen1, fit1 = toy(b="x")
    gen2, fit2 = toy(b="y")
    run_steps(ws, store, {"c1": [gen1, fit1], "c2": [gen2, fit2]}, "run")
    assert len(gen1.runs) + len(gen2.runs) == 1
    assert len(list((store.root / "steps").glob("toy-*"))) == 3
    assert ((ws / "outputs" / "c1" / "gen").resolve()
            == (ws / "outputs" / "c2" / "gen").resolve())


def test_dry_run_writes_nothing_and_shows_what_waits(tmp_path):
    store, ws = Store(tmp_path / "store"), tmp_path / "ws"
    gen, fit = toy()
    rows = run_steps(ws, store, {"c": [gen, fit]}, "dry-run")
    assert [(r.status, r.reason) for r in rows] == [
        ("to run", "no output"), ("waits", "after ['gen']")]
    assert rows[1].key is None
    assert not ws.exists() and not store.root.exists()
    assert gen.runs == []


def test_force_reruns_and_keeps_the_previous_output(tmp_path):
    store, ws = Store(tmp_path / "store"), tmp_path / "ws"
    gen, fit = toy()
    run_steps(ws, store, {"c": [gen, fit]}, "run")
    rows = run_steps(ws, store, {"c": [gen, fit]}, "run",
                     force=frozenset({"gen"}))
    # gen's output is the same text, so fit's key is unchanged: done
    assert [r.status for r in rows] == ["ran", "done"]
    assert "previous kept as toy-" in rows[0].reason
    kept = list((store.root / "steps").glob("toy-*.replaced-*"))
    assert len(kept) == 1 and (kept[0] / "value.txt").read_text() == "A"


def test_force_reruns_a_shared_entry_once(tmp_path):
    """Two configs share gen's entry.  Forcing gen reruns it once, by the
    first config; the second finds it rerun.  One previous output is set
    aside."""
    store, ws = Store(tmp_path / "store"), tmp_path / "ws"
    gen1, fit1 = toy(b="x")
    gen2, fit2 = toy(b="y")
    pipes = {"c1": [gen1, fit1], "c2": [gen2, fit2]}
    run_steps(ws, store, pipes, "run")
    plan = run_steps(ws, store, pipes, "dry-run", force=frozenset({"gen"}))
    assert [(r.config, r.status, r.reason) for r in plan if r.step == "gen"
            ] == [("c1", "to run", "forced"),
                  ("c2", "to run", "forced; runs once, by c1/gen")]
    rows = run_steps(ws, store, pipes, "run", force=frozenset({"gen"}))
    assert [(r.config, r.step, r.status) for r in rows] == [
        ("c1", "gen", "ran"), ("c1", "fit", "done"),
        ("c2", "gen", "done"), ("c2", "fit", "done")]
    assert rows[2].reason.endswith("; forced once, by c1/gen")
    assert len(gen1.runs) + len(gen2.runs) == 2        # first run + one rerun
    assert len(list((store.root / "steps").glob("toy-*.replaced-*"))) == 1


def test_set_aside_twice_in_one_second_keeps_both(tmp_path, monkeypatch):
    import evalcore.steps as steps_mod
    monkeypatch.setattr(steps_mod, "utc_now",
                        lambda: "2026-12-04T10:04:28+00:00")
    store = Store(tmp_path / "store")
    key = "0123456789abcdef" + "f" * 16
    names = []
    for text in ("first", "second"):
        store.entry("toy", key).mkdir(parents=True)
        (store.entry("toy", key) / "value.txt").write_text(text)
        names.append(store.set_aside("toy", key).name)
    assert names == ["toy-0123456789abcdef.replaced-20261204T100428+0000",
                     "toy-0123456789abcdef.replaced-20261204T100428+0000-2"]
    assert [(store.root / "steps" / n / "value.txt").read_text()
            for n in names] == ["first", "second"]


def test_each_configs_steps_are_released_before_the_next_config(tmp_path):
    """release() runs once per step, after its own config's steps and
    before the next config's, so one config's built state is held at a
    time."""
    log: list[str] = []

    @dataclass
    class Releasing(Writes):
        config: str = ""

        def run(self, out, upstream):
            log.append(f"run {self.config}/{self.name}")
            super().run(out, upstream)

        def release(self):
            log.append(f"release {self.config}/{self.name}")

    pipes = {c: [Releasing("gen", c, config=c),
                 Releasing("fit", c + "f", inputs=("gen",), config=c)]
             for c in ("c1", "c2")}
    run_steps(tmp_path / "ws", Store(tmp_path / "store"), pipes, "run")
    assert log == ["run c1/gen", "run c1/fit", "release c1/gen",
                   "release c1/fit", "run c2/gen", "run c2/fit",
                   "release c2/gen", "release c2/fit"]


def test_labels_go_into_the_named_configs_step_records(tmp_path):
    ws = tmp_path / "ws"
    run_steps(ws, Store(tmp_path / "store"),
              {"c1": list(toy()), "c2": list(toy(b="y"))}, "run",
              labels={"c1": {"resolved": "abcd1234"}})
    rec = json.loads((ws / "steps.json").read_text())
    assert rec["c1"]["gen"]["resolved"] == rec["c1"]["fit"]["resolved"] \
        == "abcd1234"
    assert "resolved" not in rec["c2"]["gen"]


def test_force_one_configs_step(tmp_path):
    store, ws = Store(tmp_path / "store"), tmp_path / "ws"
    pipes = {"c1": list(toy(a="A")), "c2": list(toy(a="Z"))}
    run_steps(ws, store, pipes, "run")
    rows = run_steps(ws, store, pipes, "run", force=frozenset({"c2/gen"}))
    assert [(r.config, r.step, r.status) for r in rows] == [
        ("c1", "gen", "done"), ("c1", "fit", "done"),
        ("c2", "gen", "ran"), ("c2", "fit", "done")]


def test_forcing_one_config_of_a_used_shared_entry_is_refused(tmp_path):
    """c1 and c2 share gen's entry.  Forcing c2/gen would replace the
    output c1/fit was keyed on in this invocation: refused.  c1/gen, the
    first user, may be forced, and c2 finds it rerun."""
    store, ws = Store(tmp_path / "store"), tmp_path / "ws"
    pipes = {"c1": list(toy(b="x")), "c2": list(toy(b="y"))}
    run_steps(ws, store, pipes, "run")
    with pytest.raises(ConfigError, match=r"force c2/gen: .*c1/gen's too.*"
                                          r"Force gen \(every config\)"):
        run_steps(ws, store, pipes, "run", force=frozenset({"c2/gen"}))
    rows = run_steps(ws, store, pipes, "run", force=frozenset({"c1/gen"}))
    assert [(r.config, r.step, r.status) for r in rows] == [
        ("c1", "gen", "ran"), ("c1", "fit", "done"),
        ("c2", "gen", "done"), ("c2", "fit", "done")]


def test_force_names_must_be_steps(tmp_path):
    with pytest.raises(ConfigError, match=r"no step named \['gne'\]"):
        run_steps(tmp_path, Store(tmp_path), {"c": list(toy())}, "run",
                  force=frozenset({"gne"}))


def test_an_unfinished_step_stops_its_pipeline_and_resumes(tmp_path):
    store, ws = Store(tmp_path / "store"), tmp_path / "ws"
    gen, fit = toy()
    gen.fail = True
    with pytest.raises(StepIncomplete):
        run_steps(ws, store, {"c": [gen, fit]}, "run")
    assert fit.runs == []
    assert not (gen.runs[0] / "FINISHED.json").exists()
    gen.fail = False
    rows = run_steps(ws, store, {"c": [gen, fit]}, "dry-run")
    assert rows[0].reason == "unfinished output (resumes)"
    run_steps(ws, store, {"c": [gen, fit]}, "run")
    assert gen.runs[0] == gen.runs[1]                       # same entry


def test_link_mode_links_finished_outputs_only(tmp_path):
    store, ws = Store(tmp_path / "store"), tmp_path / "ws"
    run_steps(tmp_path / "other", store, {"c": list(toy())}, "run")
    gen, fit = toy()
    rows = run_steps(ws, store, {"c": [gen, fit], "d": list(toy(a="new"))},
                     "link")
    assert [(r.config, r.status) for r in rows] == [
        ("c", "done"), ("c", "done"), ("d", "to run"), ("d", "waits")]
    assert gen.runs == [] and (ws / "outputs" / "c" / "fit").is_symlink()
    assert not (ws / "outputs" / "d").exists()
    assert json.loads((ws / "steps.json").read_text()) == {
        "c": {"gen": {"kind": "toy", "key": rows[0].key},
              "fit": {"kind": "toy", "key": rows[1].key}}}


def test_links_are_relative_and_survive_moving_both(tmp_path):
    root = tmp_path / "a"
    store, ws = Store(root / "store"), root / "ws"
    run_steps(ws, store, {"c": list(toy())}, "run")
    link_path = ws / "outputs" / "c" / "gen"
    assert not os.path.isabs(os.readlink(link_path))
    root.rename(tmp_path / "b")
    assert (tmp_path / "b" / "ws" / "outputs" / "c" / "gen" / "value.txt"
            ).read_text() == "A"


def test_broken_links_are_listed(tmp_path):
    store, ws = Store(tmp_path / "store"), tmp_path / "ws"
    run_steps(ws, store, {"c": list(toy())}, "run")
    for e in (store.root / "steps").iterdir():
        e.rename(e.with_name(e.name + ".gone"))
    assert broken_links(ws) == [ws / "outputs" / "c" / "fit",
                                ws / "outputs" / "c" / "gen"]


def test_an_input_after_its_reader_is_refused(tmp_path):
    gen, fit = toy()
    with pytest.raises(ConfigError, match="do not come before it"):
        run_steps(tmp_path, Store(tmp_path), {"c": [fit, gen]}, "dry-run")


def test_a_finished_record_for_another_key_is_refused(tmp_path):
    store = Store(tmp_path)
    k1, k2 = "a" * 16 + "1" * 16, "a" * 16 + "2" * 16     # same 16-char prefix
    store.entry("toy", k1).mkdir(parents=True)
    store.finish("toy", k1, "h")
    with pytest.raises(ConfigError, match="records toy"):
        store.finished("toy", k2)


# ---- evalcore's steps ------------------------------------------------------------

def workspace(tmp_path: Path, n: int = 4) -> Path:
    ws = tmp_path / "ws"
    ws.mkdir(parents=True)
    (ws / "tasks.jsonl").write_text("\n".join(
        json.dumps({"id": f"t{i}", "prompt": f"say {i}", "gold": i,
                    "grader": "numeric"}) for i in range(n)))
    return ws


def cfg(**over) -> dict:
    c = {"task": {"type": "file", "path": "tasks.jsonl"},
         "backend": {"type": "echo"}, "grid": {"model": ["echo"]},
         "metric": "correct", "options": {"workers": 1}}
    c.update(over)
    return c


def evalcore_steps(ws: Path, **over) -> list:
    return ExperimentSteps(ws, resolve("a", cfg(**over), ws).config).steps()


def test_the_built_experiment_is_released_after_its_config(tmp_path):
    ws = workspace(tmp_path)
    owner = ExperimentSteps(ws, resolve("a", cfg(), ws).config)
    run_steps(ws, Store(tmp_path / "store"), {"a": owner.steps()}, "run")
    assert owner._built == {}


def test_run_key_is_the_json_routes_job_hash(tmp_path):
    ws = workspace(tmp_path)
    rows = run_steps(ws, Store(tmp_path / "store"),
                     {"a": evalcore_steps(ws)}, "dry-run")
    json_route = from_config({**cfg(), "out": str(tmp_path / "j" / "r.jsonl")},
                             base=ws)
    assert rows[0].key == json_route.job_hash()
    assert [r.status for r in rows] == ["to run", "waits"]


def test_run_then_analyse_write_what_the_json_route_writes(tmp_path):
    ws = workspace(tmp_path)
    store = Store(tmp_path / "store")
    rows = run_steps(ws, store, {"a": evalcore_steps(ws)}, "run")
    assert [r.status for r in rows] == ["ran", "ran"]
    run_dir = ws / "outputs" / "a" / "run"
    an_dir = ws / "outputs" / "a" / "analyse"
    assert not (run_dir / "rows.jsonl.analysis").exists()      # run: no analyses
    # the analyse step's sink: the run's rows, each unit's last, as sorted
    # JSON lines (checked by hand on the rows), not a link to the run's
    sink = an_dir / "rows.jsonl"
    assert not sink.is_symlink()
    ran = [json.loads(x) for x in (run_dir / "rows.jsonl").read_text().splitlines()]
    assert sink.read_text().splitlines() == sorted(
        json.dumps(r, sort_keys=True, separators=(",", ":")) for r in ran)

    json_out = tmp_path / "j" / "r.jsonl"
    from_config({**cfg(), "out": str(json_out)}, base=ws).run()
    json_csvs = sorted(p.name for p in
                       json_out.with_name("r.jsonl.analysis").iterdir())
    assert json_csvs and sorted(p.name for p in (an_dir / "rows.jsonl.analysis"
                                                 ).iterdir()) == json_csvs
    for name in json_csvs:
        assert ((an_dir / "rows.jsonl.analysis" / name).read_text()
                == (json_out.with_name("r.jsonl.analysis") / name).read_text())


def test_changing_workers_reuses_the_run(tmp_path):
    ws = workspace(tmp_path)
    store = Store(tmp_path / "store")
    run_steps(ws, store, {"a": evalcore_steps(ws)}, "run")
    sink = (ws / "outputs" / "a" / "run" / "rows.jsonl").read_bytes()
    rows = run_steps(ws, store,
                     {"a": evalcore_steps(ws, options={"workers": 3})}, "run")
    assert rows[0].status == "done"           # same job: no calls
    assert rows[1].status == "ran"            # its config changed
    assert (ws / "outputs" / "a" / "run" / "rows.jsonl").read_bytes() == sink


def test_changing_the_analysis_reruns_only_the_analysis(tmp_path):
    ws = workspace(tmp_path)
    store = Store(tmp_path / "store")
    run_steps(ws, store, {"a": evalcore_steps(ws)}, "run")
    other = {k: v for k, v in cfg().items() if k != "metric"}
    other["analyses"] = {"att": {"type": "attrition"}}
    steps = ExperimentSteps(ws, resolve("a", other, ws).config).steps()
    rows = run_steps(ws, store, {"a": steps}, "run")
    assert [r.status for r in rows] == ["done", "ran"]
    adir = ws / "outputs" / "a" / "analyse" / "rows.jsonl.analysis"
    assert [p.name for p in adir.iterdir()] == ["att.csv"]


def test_changing_the_task_reruns_both(tmp_path):
    ws = workspace(tmp_path)
    store = Store(tmp_path / "store")
    first = run_steps(ws, store, {"a": evalcore_steps(ws)}, "run")
    ws2 = workspace(tmp_path / "second", n=5)
    rows = run_steps(ws2, store, {"a": evalcore_steps(ws2)}, "run")
    assert [r.status for r in rows] == ["ran", "ran"]
    assert rows[0].key != first[0].key


def test_a_config_from_an_upstream_output(tmp_path):
    """An evalcore step whose task file is an earlier step's output: its key
    follows that file's content."""
    ws = workspace(tmp_path)
    store = Store(tmp_path / "store")

    @dataclass
    class MakeTasks:
        n: int
        name: str = "gen"
        kind: str = "toy.tasks"
        inputs: Sequence[str] = ()

        def key(self, upstream):
            return digest({"n": self.n})

        def run(self, out, upstream):
            (out / "tasks.jsonl").write_text("\n".join(
                json.dumps({"id": f"t{i}", "prompt": f"say {i}", "gold": i,
                            "grader": "numeric"}) for i in range(self.n)))

        def output_hash(self, out):
            return hashlib.sha256((out / "tasks.jsonl").read_bytes()).hexdigest()

    def pipeline(n):
        ev = ExperimentSteps(ws, lambda up: {
            **cfg(), "task": {"type": "file",
                              "path": str(up["gen"].path / "tasks.jsonl")}},
            inputs=("gen",))
        return [MakeTasks(n), *ev.steps()]

    first = run_steps(ws, store, {"a": pipeline(3)}, "run")
    assert [r.status for r in first] == ["ran", "ran", "ran"]
    assert len((ws / "outputs" / "a" / "run" / "rows.jsonl").read_text()
               .splitlines()) == 3
    again = run_steps(ws, store, {"a": pipeline(3)}, "run")
    assert [r.status for r in again] == ["done", "done", "done"]
    changed = run_steps(ws, store, {"a": pipeline(4)}, "run")
    assert [r.status for r in changed] == ["ran", "ran", "ran"]


# ---- inputs from another config ----------------------------------------------

def test_a_step_reads_other_configs_steps(tmp_path):
    """A study-level config whose step reads each condition's output."""
    store, ws = Store(tmp_path / "store"), tmp_path / "ws"
    a, b = Writes("gen", "A"), Writes("gen", "B")
    both = Writes("panel", "P", inputs=("x/gen", "y/gen"))
    rows = run_steps(ws, store, {"x": [a], "y": [b], "study": [both]}, "run")
    assert [r.status for r in rows] == ["ran", "ran", "ran"]
    assert (ws / "outputs" / "study" / "panel" / "value.txt").read_text() == "PAB"
    b2 = Writes("gen", "B2")
    both2 = Writes("panel", "P", inputs=("x/gen", "y/gen"))
    rows = run_steps(ws, store, {"x": [a], "y": [b2], "study": [both2]}, "run")
    assert [r.status for r in rows] == ["done", "ran", "ran"]


def test_another_configs_step_must_come_earlier(tmp_path):
    both = Writes("panel", "P", inputs=("x/gen",))
    with pytest.raises(ConfigError, match="do not come before it"):
        run_steps(tmp_path, Store(tmp_path), {"study": [both],
                                               "x": [Writes("gen", "A")]},
                  "dry-run")


def test_cache_dir_is_relative_to_the_cache_root(tmp_path, monkeypatch):
    """A workspace config's relative cache_dir lands under the store, so a
    second experiment's run is served from the first one's cache.  (Run
    from tmp_path: were the root ignored, "cache" would be the working
    directory's.)"""
    monkeypatch.chdir(tmp_path)
    ws = workspace(tmp_path)
    store = Store(tmp_path / "store")
    c = resolve("a", cfg(options={"workers": 1, "cache_dir": "cache"}), ws).config
    steps = ExperimentSteps(ws, c, cache_root=store.root).steps()
    run_steps(ws, store, {"a": steps}, "run")
    assert any((store.root / "cache").rglob("*.json"))
    assert not (ws / "cache").exists()


# ---- steps built in Python -----------------------------------------------------

def test_python_experiments_key_is_the_digest_of_job_hashes(tmp_path):
    from evalcore.steps import PythonExperiments
    ws = workspace(tmp_path)
    store = Store(tmp_path / "store")

    def build(upstream):
        return {n: from_config({**cfg(repeats=r), "out": str(tmp_path / "b" / n)},
                               base=ws) for n, r in (("one", 1), ("two", 2))}

    step = PythonExperiments("toy.panel", "panel", build)
    expect = digest({n: e.job_hash() for n, e in build({}).items()})
    rows = run_steps(ws, store, {"c": [step]}, "run")
    assert rows[0].key == expect
    entry = ws / "outputs" / "c" / "panel"
    assert len((entry / "one.jsonl").read_text().splitlines()) == 4
    assert len((entry / "two.jsonl").read_text().splitlines()) == 8
    again = PythonExperiments("toy.panel", "panel", build)
    assert run_steps(ws, store, {"c": [again]}, "run")[0].status == "done"


def test_function_step_keys_on_its_config_and_inputs(tmp_path):
    from evalcore.steps import FunctionStep
    store, ws = Store(tmp_path / "store"), tmp_path / "ws"
    calls = []

    def count(upstream, out):
        calls.append(1)
        text = (upstream["gen"].path / "value.txt").read_text()
        (out / "n.txt").write_text(str(len(text)))

    def pipeline(value, seed):
        return [Writes("gen", value),
                FunctionStep("toy.fn", "count", count, {"seed": seed},
                             inputs=("gen",))]

    run_steps(ws, store, {"c": pipeline("AB", 0)}, "run")
    assert (ws / "outputs" / "c" / "count" / "n.txt").read_text() == "2"
    run_steps(ws, store, {"c": pipeline("AB", 0)}, "run")
    assert len(calls) == 1
    run_steps(ws, store, {"c": pipeline("AB", 1)}, "run")     # config changed
    run_steps(ws, store, {"c": pipeline("ABC", 1)}, "run")    # input changed
    assert len(calls) == 3
    assert (ws / "outputs" / "c" / "count" / "n.txt").read_text() == "3"


def test_a_finished_steps_note_stays_in_every_plan(tmp_path):
    @dataclass
    class Noted(Writes):
        def run(self, out, upstream):
            super().run(out, upstream)
            return "2 error rows"

    store, ws = Store(tmp_path / "store"), tmp_path / "ws"
    rows = run_steps(ws, store, {"c": [Noted("gen", "A")]}, "run")
    assert rows[0].reason == "no output; 2 error rows"
    later = run_steps(ws, store, {"c": [Noted("gen", "A")]}, "dry-run")
    assert later[0].status == "done" and later[0].reason.endswith("; 2 error rows")
    fin = json.loads((ws / "outputs" / "c" / "gen" / "FINISHED.json").read_text())
    assert fin["note"] == "2 error rows"


def test_error_rows_finish_with_a_note_naming_the_step(tmp_path):
    from evalcore.steps import _finished
    res = types.SimpleNamespace(marker={"status": "complete_with_errors",
                                        "counts": {"ok": 8, "error": 2}})
    assert _finished("judges/haiku", "judges", res, tmp_path) == (
        "judges/haiku: error rows {'error': 2} (--force judges retries them)")
    assert _finished("run", "run", types.SimpleNamespace(
        marker={"status": "complete"}), tmp_path) is None
    with pytest.raises(StepIncomplete, match="'incomplete'"):
        _finished("run", "run", types.SimpleNamespace(
            marker={"status": "incomplete"}), tmp_path)


# ---- downstream keys read a run's rows in any order (Done.key_hash) ------------

@dataclass
class SinkNoRows:
    """A run-like step that writes its rows in a given order, as an evalcore
    run with several workers writes them in the order its calls return.
    Same key whatever the order (one job).  No rows_hash: a step as they
    were before rows_hash existed."""
    name: str
    lines: Sequence[Mapping]
    inputs: Sequence[str] = ()
    kind: str = "toysink"

    def key(self, upstream: Mapping[str, Done]) -> str:
        return digest(sorted(json.dumps(r, sort_keys=True) for r in self.lines))

    def run(self, out: Path, upstream: Mapping[str, Done]) -> None:
        write_jsonl(out / "rows.jsonl", self.lines)

    def output_hash(self, out: Path) -> str:
        return hashlib.sha256((out / "rows.jsonl").read_bytes()).hexdigest()


@dataclass
class Sink(SinkNoRows):
    def rows_hash(self, out: Path) -> str:
        return rows_digest(out / "rows.jsonl")


ROWS = [{"unit_id": f"u{i}", "correct": i % 2} for i in range(4)]


def downstream() -> FunctionStep:
    return FunctionStep("toyfn", "fit",
                        lambda up, out: (out / "x.txt").write_text("x"),
                        {"alpha": 0.05}, inputs=("gen",))


def plan_keys(rows) -> dict[str, str | None]:
    return {r.step: r.key for r in rows}


def test_a_reordered_run_keys_its_downstream_steps_as_before(tmp_path):
    """The same rows in two orders: two output hashes (bytes), one rows
    hash, so the downstream step has one key and is stored once."""
    keys, fins = [], []
    for k, lines in enumerate([ROWS, ROWS[::-1]]):
        store = Store(tmp_path / f"store{k}")
        rows = run_steps(tmp_path / f"ws{k}", store,
                         {"c": [Sink("gen", lines), downstream()]}, "run")
        keys.append(plan_keys(rows))
        fins.append(store.finished("toysink", keys[-1]["gen"]))
    assert keys[0] == keys[1]
    assert fins[0]["output_hash"] != fins[1]["output_hash"]
    assert fins[0]["rows_hash"] == fins[1]["rows_hash"]
    # the downstream key by its definition (FunctionStep): the input's
    # rows hash in place of its output hash
    assert keys[0]["fit"] == digest({"config": {"alpha": 0.05},
                                     "inputs": {"gen": fins[0]["rows_hash"]}})


def test_an_entry_finished_without_a_rows_hash_keys_as_it_did(tmp_path):
    """A store written before rows_hash existed: FINISHED.json has none,
    so downstream keys read the output hash (the sha256 of the bytes) and
    every step is found done, nothing reruns."""
    store, ws = Store(tmp_path / "store"), tmp_path / "ws"
    before = run_steps(ws, store, {"c": [SinkNoRows("gen", ROWS),
                                         downstream()]}, "run")
    fin = store.finished("toysink", plan_keys(before)["gen"])
    assert "rows_hash" not in fin
    data = jsonl_text(ROWS).encode()
    assert plan_keys(before)["fit"] == digest({
        "config": {"alpha": 0.05},
        "inputs": {"gen": hashlib.sha256(data).hexdigest()}})
    after = run_steps(ws, store, {"c": [Sink("gen", ROWS), downstream()]},
                      "dry-run")
    assert [r.status for r in after] == ["done", "done"]
    assert plan_keys(after) == plan_keys(before)


def test_key_hash_is_the_rows_hash_where_there_is_one():
    assert Done(Path("x"), "bytes", "rows").key_hash == "rows"
    assert Done(Path("x"), "bytes").key_hash == "bytes"


def test_done_from_a_finished_record_with_and_without_rows_hash():
    """A FINISHED.json written before rows_hash existed gives rows_hash
    None, so the entry keys downstream on its output hash."""
    p = Path("x")
    assert Done.from_finished(p, {"output_hash": "b", "rows_hash": "r"}) \
        == Done(p, "b", "r")
    old = Done.from_finished(p, {"output_hash": "b"})
    assert old == Done(p, "b", None) and old.key_hash == "b"

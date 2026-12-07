"""Export and the release check (export.py), on throwaway repos.

One experiment (the echo template over a 3-item task file) is built, run
and exported.  The release check must pass on the export as written, and
fail by name when the code given is another commit or a resolved config
was edited.  Expected values: file lists by hand, sha256 and output hashes
recorded before the export."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from support.gitrepos import commit, evalcore_repo, ws

from evalcore.build import CodeSpec
from evalcore.export import EXPORT_JSON, _leaks, check_release, export
from evalcore.registry import ConfigError
from evalcore.steps import FINISHED, Store


@pytest.fixture
def ran(tmp_path):
    repo = evalcore_repo(tmp_path)
    store, exp = tmp_path / "store", tmp_path / "evals" / "e"
    assert ws("new", str(exp), "--code", f"evalcore={repo}@HEAD", "--template",
              "evalcore", store=store, cwd=tmp_path).returncode == 0
    (exp / "tasks.jsonl").write_text("\n".join(
        json.dumps({"id": f"t{i}", "prompt": f"say {i}", "gold": i,
                    "grader": "numeric"}) for i in range(3)))
    p = ws("run", str(exp), store=store, cwd=tmp_path)
    assert p.returncode == 0, p.stderr
    return repo, Store(store.resolve()), exp


def test_export_holds_the_text_inputs_and_outputs(ran, tmp_path):
    _, store, exp = ran
    rec = export([exp], tmp_path / "out", store)
    out = tmp_path / "out" / "experiments" / "e"
    assert sorted(p.name for p in out.iterdir()) == [
        ".gitignore", "build.json", "configs", "resolved_configs",
        "steps.json", "tasks.jsonl"]
    assert rec["experiments"]["e"]["inputs"] == ["tasks.jsonl"]
    steps = json.loads((exp / "steps.json").read_text())
    for name, s in steps["echo"].items():
        entry = tmp_path / "out" / "store" / "steps" / store.entry(
            s["kind"], s["key"]).name
        fin = json.loads((entry / "FINISHED.json").read_text())
        assert rec["experiments"]["e"]["steps"]["echo"][name]["output_hash"] \
            == fin["output_hash"]
    # the analyse entry's links into the run entry still resolve (its
    # manifest), and its sink is its own file
    an = tmp_path / "out" / "store" / "steps" / store.entry(
        "evalcore.analyse", steps["echo"]["analyse"]["key"]).name
    man = an / "rows.jsonl.manifest.jsonl"
    assert man.is_symlink() and man.exists()
    assert (an / "rows.jsonl").is_file() and not (an / "rows.jsonl").is_symlink()


def test_export_leaves_no_machine_path(ran, tmp_path):
    _, store, exp = ran
    rec = export([exp], tmp_path / "out", store)
    assert _leaks(tmp_path / "out") == []
    assert rec["rewritten"]                # sidecars did hold paths
    text = (tmp_path / "out" / "store").rglob("rows.jsonl.config.json")
    assert any("${EVALCORE_STORE}" in p.read_text() for p in text)


def test_export_refuses_a_path_left_in_an_output(ran, tmp_path):
    _, store, exp = ran
    steps = json.loads((exp / "steps.json").read_text())
    run_entry = store.entry("evalcore.run", steps["echo"]["run"]["key"])
    (run_entry / "notes.txt").write_text(f"made in {Path.home()}/x\n")
    with pytest.raises(ConfigError, match=r"machine paths .*notes\.txt"):
        export([exp], tmp_path / "out", store)
    assert not (tmp_path / "out" / EXPORT_JSON).exists()


def test_export_with_cache_copies_each_rows_response(ran, tmp_path):
    _, store, exp = ran
    rec = export([exp], tmp_path / "out", store, with_cache=True)
    # the echo template sets no cache_dir, so there is nothing to copy
    assert rec["cache_entries"] == 0


def test_export_reads_a_sink_holding_a_crash_fragment(ran, tmp_path):
    """A run killed mid-write and resumed leaves a terminated fragment line
    in its finished sink.  The export goes through, and with --with-cache
    counts the line in EXPORT.json."""
    _, store, exp = ran
    steps = json.loads((exp / "steps.json").read_text())
    entry = store.entry("evalcore.run", steps["echo"]["run"]["key"])
    sink = entry / "rows.jsonl"
    first, *rest = sink.read_text().splitlines()
    sink.write_text("\n".join([first, '{"unit_id": "t9", "req', *rest]) + "\n")
    export([exp], tmp_path / "plain", store)
    rec = export([exp], tmp_path / "out", store, with_cache=True)
    assert rec["unreadable_lines"] == {f"{entry.name}/rows.jsonl": 1}


def test_release_check_passes_on_the_export(ran, tmp_path):
    repo, store, exp = ran
    export([exp], tmp_path / "out", store)
    problems = check_release(tmp_path / "out", [CodeSpec(f"evalcore={repo}@HEAD")],
                             tmp_path / "work", rerun=["analyse"])
    assert problems == []


def test_release_check_refuses_another_commit(ran, tmp_path):
    repo, store, exp = ran
    export([exp], tmp_path / "out", store)
    commit(repo, {"evalcore/extra.py": "X = 1\n"})
    problems = check_release(tmp_path / "out", [CodeSpec(f"evalcore={repo}@HEAD")],
                             tmp_path / "work")
    assert len(problems) == 1 and "the export pins" in problems[0]


def test_release_check_fails_on_an_edited_config(ran, tmp_path):
    repo, store, exp = ran
    export([exp], tmp_path / "out", store)
    cfg = next((tmp_path / "out" / "experiments" / "e" / "configs"
                ).glob("config.py"))
    cfg.write_text(cfg.read_text().replace('"workers": 1', '"workers": 1, '
                                           '"limit": 2'))
    problems = check_release(tmp_path / "out", [CodeSpec(f"evalcore={repo}@HEAD")],
                             tmp_path / "work")
    assert problems and all("echo/" in p or "dry run" in p for p in problems)


def test_rerun_names_must_be_steps_of_some_experiment(ran, tmp_path):
    repo, store, exp = ran
    export([exp], tmp_path / "out", store)
    with pytest.raises(ConfigError, match=r"--rerun \['summary'\]"):
        check_release(tmp_path / "out", [CodeSpec(f"evalcore={repo}@HEAD")],
                      tmp_path / "work", rerun=["analyse", "summary"])


def test_export_refuses_steps_made_from_an_older_config(ran, tmp_path):
    """A config edited and only dry-run: resolved_configs/ is new,
    steps.json still names the old outputs.  The export refuses."""
    _, store, exp = ran
    cfg = exp / "configs" / "config.py"
    cfg.write_text(cfg.read_text().replace('"workers": 1',
                                           '"workers": 1, "limit": 2'))
    assert ws("run", str(exp), "--dry-run", store=store.root,
              cwd=tmp_path).returncode == 0
    with pytest.raises(ConfigError, match=r"steps.json does not match .*"
                                          r"echo/run \(made from"):
        export([exp], tmp_path / "out", store)
    assert not (tmp_path / "out").exists()


def test_export_with_cache_reads_the_configs_cache_dir(ran, tmp_path):
    """options.cache_dir "responses" is <store>/responses: its entries for
    the exported rows are copied there, one per distinct request (3 items,
    one repeat).  cache_dir is not in the job hash, so the run is forced
    to fill the cache."""
    _, store, exp = ran
    cfg = exp / "configs" / "config.py"
    cfg.write_text(cfg.read_text().replace(
        '"workers": 1', '"workers": 1, "cache_dir": "responses"'))
    p = ws("run", str(exp), "--force", "run", store=store.root, cwd=tmp_path)
    assert p.returncode == 0, p.stderr
    rec = export([exp], tmp_path / "out", store, with_cache=True)
    assert rec["cache_dirs"] == ["responses"]
    assert rec["cache_entries"] == 3
    assert len(list((tmp_path / "out" / "store" / "responses"
                     ).rglob("*.json"))) == 3


def test_release_check_checks_every_experiment(ran, tmp_path):
    """The first experiment failing does not stop the second being
    checked: both edited configs are reported."""
    repo, store, exp = ran
    exp2 = exp.parent / "e2"
    assert ws("new", str(exp2), "--code", f"evalcore={repo}@HEAD",
              "--template", "evalcore", store=store.root,
              cwd=tmp_path).returncode == 0
    (exp2 / "tasks.jsonl").write_text((exp / "tasks.jsonl").read_text())
    assert ws("run", str(exp2), store=store.root, cwd=tmp_path).returncode == 0
    export([exp, exp2], tmp_path / "out", store)
    for name in ("e", "e2"):
        cfg = tmp_path / "out" / "experiments" / name / "configs" / "config.py"
        cfg.write_text(cfg.read_text().replace('"workers": 1', '"workers": 1, '
                                               '"limit": 2'))
    problems = check_release(tmp_path / "out", [CodeSpec(f"evalcore={repo}@HEAD")],
                             tmp_path / "work")
    assert {p.split(":")[0] for p in problems} == {"e", "e2"}


def _edit_step(out: Path, step: str,
               edit: Callable[[dict[str, Any]], object]) -> None:
    """Apply `edit` to the export's record of `step` in every config of
    experiment "e", and write the export back."""
    f = out / EXPORT_JSON
    rec = json.loads(f.read_text())
    for by_step in rec["experiments"]["e"]["steps"].values():
        edit(by_step[step])
    f.write_text(json.dumps(rec))


def _tamper(out: Path, step: str, field: str) -> None:
    """Replace the export's recorded `field` of every config's `step`."""
    _edit_step(out, step, lambda r: r.update({field: "0" * 64}))


def test_a_rerun_run_is_compared_by_its_rows_not_its_bytes(ran, tmp_path):
    """The export records a run's rows_hash beside its output_hash.  A rerun
    run is compared on rows_hash: with the recorded bytes hash made wrong
    the check still passes (bytes are not compared: a run with several
    workers writes its rows in another order), with the rows hash made
    wrong it fails and names it."""
    repo, store, exp = ran
    export([exp], tmp_path / "out", store)
    rec = json.loads((tmp_path / "out" / EXPORT_JSON).read_text())
    run = rec["experiments"]["e"]["steps"]["echo"]["run"]
    fin = store.finished(run["kind"], run["key"])
    assert run["rows_hash"] == fin["rows_hash"]
    code = [CodeSpec(f"evalcore={repo}@HEAD")]
    _tamper(tmp_path / "out", "run", "output_hash")
    assert check_release(tmp_path / "out", code, tmp_path / "w1",
                         rerun=["run"]) == []
    _tamper(tmp_path / "out", "run", "rows_hash")
    problems = check_release(tmp_path / "out", code, tmp_path / "w2",
                             rerun=["run"])
    assert len(problems) == 1 and "(rows_hash)" in problems[0]


def test_an_export_without_rows_hash_is_compared_by_bytes(ran, tmp_path):
    """An export made before rows_hash existed records none: its rerun run
    is compared by output_hash, as it was."""
    repo, store, exp = ran
    export([exp], tmp_path / "out", store)
    _edit_step(tmp_path / "out", "run", lambda r: r.pop("rows_hash"))
    code = [CodeSpec(f"evalcore={repo}@HEAD")]
    assert check_release(tmp_path / "out", code, tmp_path / "w1",
                         rerun=["run"]) == []
    _tamper(tmp_path / "out", "run", "output_hash")
    problems = check_release(tmp_path / "out", code, tmp_path / "w2",
                             rerun=["run"])
    assert len(problems) == 1 and "(output_hash)" in problems[0]


def test_a_run_finished_before_rows_hash_gets_one_at_export(ran, tmp_path):
    """A store entry finished before runs recorded a rows_hash (its
    FINISHED.json has none): the export computes it from the entry's sink,
    marks it so, and it is the hash the run recorded when it finished."""
    _, store, exp = ran
    export([exp], tmp_path / "a", store)
    run = json.loads((tmp_path / "a" / EXPORT_JSON).read_text()
                     )["experiments"]["e"]["steps"]["echo"]["run"]
    fin_path = store.entry(run["kind"], run["key"]) / FINISHED
    fin = json.loads(fin_path.read_text())
    recorded = fin.pop("rows_hash")
    fin_path.write_text(json.dumps(fin))
    export([exp], tmp_path / "b", store)
    old = json.loads((tmp_path / "b" / EXPORT_JSON).read_text()
                     )["experiments"]["e"]["steps"]["echo"]["run"]
    assert old["rows_hash"] == recorded
    assert old["rows_hash_from"] == "export"
    assert "rows_hash_from" not in run

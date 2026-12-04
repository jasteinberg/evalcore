"""Experiment directories as builds (build.py).

Every repo here is a throwaway git repo under tmp_path: the evalcore one
is a copy of this package's files, committed there, so no worktree is
ever registered in the checkout running the tests.  Expected values are
git's own (rev-parse), sha256 of files computed here, and hand-written
file lists."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import types
from pathlib import Path

import pytest
from support.gitrepos import (
    CONFIG,
    commit,
    evalcore_repo,
    git,
    make_repo,
    ws,
)

from evalcore.build import (
    CodeSpec,
    check_build,
    check_imports,
    install_configs,
    new_experiment,
    rebuild,
)
from evalcore.registry import ConfigError
from evalcore.steps import Store

DEFAULTS = "LATENCY = 0.0\n"


def template_repo(tmp_path: Path) -> Path:
    return make_repo(tmp_path / "repos" / "toy",
                     {"configs/config.py": CONFIG,
                      "configs/defaults/__init__.py": "",
                      "configs/defaults/backend.py": DEFAULTS,
                      "configs/__init__.py": ""})


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture
def made(tmp_path):
    repo = template_repo(tmp_path)
    store = Store(tmp_path / "store")
    exp = tmp_path / "evals" / "experiments" / "e1"
    build = new_experiment(exp, [CodeSpec(f"toy={repo}@HEAD")], "toy", store)
    return repo, store, exp, build


# ---- new ---------------------------------------------------------------------

def test_new_pins_the_commit_in_a_worktree(made):
    repo, store, exp, build = made
    head = git(repo, "rev-parse", "HEAD")
    c = build["code"]["toy"]
    assert c["commit"] == head
    assert c["tree"] == git(repo, "rev-parse", "HEAD^{tree}")
    assert c["worktree"] == f"code/toy-{head[:12]}"
    assert c["packages"] == ["toy"]
    tree = store.root / c["worktree"]
    assert git(tree, "rev-parse", "HEAD") == head
    assert (exp / "code" / "toy").resolve() == tree.resolve()
    assert not os.path.isabs(os.readlink(exp / "code" / "toy"))


def test_new_copies_the_template_and_records_it(made):
    repo, _, exp, _ = made
    copied = sorted(p.relative_to(exp / "configs").as_posix()
                    for p in (exp / "configs").rglob("*.py"))
    assert copied == ["__init__.py", "config.py", "defaults/__init__.py",
                      "defaults/backend.py"]
    source = json.loads((exp / "configs" / "SOURCE.json").read_text())
    assert source["template"] == "toy"
    assert source["commit"] == git(repo, "rev-parse", "HEAD")
    assert source["files"]["config.py"] == sha(repo / "configs" / "config.py")
    assert (exp / ".gitignore").read_text() == "code/\noutputs/\n"


def test_tracked_files_hold_no_machine_path(made, tmp_path):
    _, _, exp, _ = made
    for f in ("build.json", "configs/SOURCE.json"):
        assert str(tmp_path) not in (exp / f).read_text()


def test_new_refuses_an_existing_directory(made):
    repo, store, exp, _ = made
    with pytest.raises(ConfigError, match="exists"):
        new_experiment(exp, [CodeSpec(f"toy={repo}@HEAD")], "toy", store)


def test_new_refuses_uncommitted_changes_at_head(tmp_path):
    repo = template_repo(tmp_path)
    (repo / "toy" / "x.py").write_text("x = 1\n")
    with pytest.raises(ConfigError, match="uncommitted changes"):
        new_experiment(tmp_path / "e", [CodeSpec(f"toy={repo}@HEAD")], "toy",
                       Store(tmp_path / "store"))


def test_uncommitted_changes_outside_what_runs_do_not_block(tmp_path):
    """A README edit cannot change a run; an edit in the package or the
    config template can."""
    repo = template_repo(tmp_path)
    (repo / "README.md").write_text("draft\n")
    build = new_experiment(tmp_path / "e", [CodeSpec(f"toy={repo}@HEAD")],
                           "toy", Store(tmp_path / "store"))
    assert build["code"]["toy"]["commit"] == git(repo, "rev-parse", "HEAD")
    (repo / "configs" / "config.py").write_text(CONFIG + "# edit\n")
    with pytest.raises(ConfigError, match="uncommitted changes"):
        new_experiment(tmp_path / "e2", [CodeSpec(f"toy={repo}@HEAD")], "toy",
                       Store(tmp_path / "store"))


def test_an_older_commit_builds_though_the_tree_is_dirty(tmp_path):
    """The worktree is the commit, so the working copy's edits are not in
    the build and do not block it."""
    repo = template_repo(tmp_path)
    first = git(repo, "rev-parse", "HEAD")
    commit(repo, {"toy/y.py": "y = 1\n"})
    (repo / "toy" / "x.py").write_text("x = 1\n")
    build = new_experiment(tmp_path / "e", [CodeSpec(f"toy={repo}@{first}")],
                           "toy", Store(tmp_path / "store"))
    assert build["code"]["toy"]["commit"] == first


def test_template_must_be_a_code_name(tmp_path):
    repo = template_repo(tmp_path)
    with pytest.raises(ConfigError, match="not one of --code"):
        new_experiment(tmp_path / "e", [CodeSpec(f"toy={repo}@HEAD")], "other",
                       Store(tmp_path / "store"))


@pytest.mark.parametrize("text", ["toy", "toy=/x", "=/x@HEAD", "toy=/x@"])
def test_code_spec_must_be_name_repo_ref(text):
    with pytest.raises(ConfigError, match="NAME=REPO@REF"):
        CodeSpec(text)


def test_new_from_another_experiment_keeps_its_template_record(made, tmp_path):
    repo, store, exp, _ = made
    (exp / "configs" / "config.py").write_text(CONFIG + "# edited\n")
    exp2 = tmp_path / "evals" / "experiments" / "e2"
    new_experiment(exp2, [CodeSpec(f"toy={repo}@HEAD")], "toy", store,
                   from_dir=exp)
    assert (exp2 / "configs" / "config.py").read_text().endswith("# edited\n")
    source = json.loads((exp2 / "configs" / "SOURCE.json").read_text())
    assert source["copied_from"] == "e1"
    assert source["files"]["config.py"] == sha(repo / "configs" / "config.py")


def test_a_hooks_git_environment_does_not_redirect_the_build(tmp_path,
                                                            monkeypatch):
    """Inside a git hook, git exports GIT_INDEX_FILE=.git/index (relative)
    and may export GIT_DIR.  The build must still act on the repos it is
    given, and leave the repo those variables name untouched."""
    repo = template_repo(tmp_path)
    other = make_repo(tmp_path / "repos" / "other", {"a.py": ""}, "o")
    before = (other / ".git" / "index").read_bytes()
    monkeypatch.setenv("GIT_INDEX_FILE", ".git/index")
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    build = new_experiment(tmp_path / "e", [CodeSpec(f"toy={repo}@HEAD")],
                           "toy", Store(tmp_path / "store"))
    monkeypatch.delenv("GIT_INDEX_FILE")
    monkeypatch.delenv("GIT_DIR")
    assert build["code"]["toy"]["commit"] == git(repo, "rev-parse", "HEAD")
    assert (other / ".git" / "index").read_bytes() == before
    assert git(other, "worktree", "list").count("\n") == 0


def test_a_deleted_store_can_be_rebuilt(tmp_path):
    repo = template_repo(tmp_path)
    store = Store(tmp_path / "store")
    new_experiment(tmp_path / "e1", [CodeSpec(f"toy={repo}@HEAD")], "toy", store)
    shutil.rmtree(store.root)
    build = new_experiment(tmp_path / "e2", [CodeSpec(f"toy={repo}@HEAD")],
                           "toy", store)
    assert (store.root / build["code"]["toy"]["worktree"]).is_dir()


# ---- rebuild -----------------------------------------------------------------

def test_rebuild_repins_and_keeps_history(made):
    repo, store, exp, first = made
    new = commit(repo, {"toy/z.py": "z = 1\n"})
    build = rebuild(exp, [CodeSpec(f"toy={repo}@HEAD")], store)
    assert build["code"]["toy"]["commit"] == new
    assert [h["build_hash"] for h in build["history"]] == [first["build_hash"]]
    assert build["build_hash"] != first["build_hash"]
    assert (exp / "code" / "toy").resolve() == (
        store.root / f"code/toy-{new[:12]}").resolve()


def test_rebuild_refuses_an_unknown_repo(made):
    repo, store, exp, _ = made
    with pytest.raises(ConfigError, match=r"\['other'\] not in this build"):
        rebuild(exp, [CodeSpec(f"other={repo}@HEAD")], store)


def test_an_edit_to_a_root_package_blocks_when_src_also_exists(tmp_path):
    """Packages at the root and in src/: an uncommitted edit to the root
    package, with the ref at HEAD, is refused like any other."""
    repo = make_repo(tmp_path / "repos" / "toy",
                     {"configs/config.py": CONFIG, "configs/__init__.py": "",
                      "src/other/__init__.py": ""})
    (repo / "toy" / "x.py").write_text("x = 1\n")
    with pytest.raises(ConfigError, match="uncommitted changes"):
        new_experiment(tmp_path / "e", [CodeSpec(f"toy={repo}@HEAD")], "toy",
                       Store(tmp_path / "store"))


# ---- install-configs ---------------------------------------------------------

def test_install_replaces_unedited_files_and_copies_new_ones(made):
    repo, store, exp, _ = made
    commit(repo, {"configs/defaults/backend.py": "LATENCY = 0.5\n",
                  "configs/defaults/task.py": "N = 3\n"})
    rebuild(exp, [CodeSpec(f"toy={repo}@HEAD")], store)
    report = install_configs(exp, store)
    assert report["replaced"] == ["defaults/backend.py"]
    assert report["copied"] == ["defaults/task.py"]
    assert (exp / "configs/defaults/backend.py").read_text() == "LATENCY = 0.5\n"
    source = json.loads((exp / "configs" / "SOURCE.json").read_text())
    assert source["commit"] == git(repo, "rev-parse", "HEAD")


def test_install_refuses_an_edited_file_and_installs_nothing(made):
    repo, store, exp, _ = made
    (exp / "configs/defaults/backend.py").write_text("LATENCY = 9.0\n")
    commit(repo, {"configs/defaults/backend.py": "LATENCY = 0.5\n",
                  "configs/defaults/task.py": "N = 3\n"})
    rebuild(exp, [CodeSpec(f"toy={repo}@HEAD")], store)
    with pytest.raises(ConfigError, match=r"\['defaults/backend.py'\] edited"):
        install_configs(exp, store)
    assert (exp / "configs/defaults/backend.py").read_text() == "LATENCY = 9.0\n"
    assert not (exp / "configs/defaults/task.py").exists()


def test_config_py_is_never_replaced_without_force(made):
    """Even unedited, config.py is the experiment's own."""
    repo, store, exp, _ = made
    commit(repo, {"configs/config.py": CONFIG + "# new\n"})
    rebuild(exp, [CodeSpec(f"toy={repo}@HEAD")], store)
    with pytest.raises(ConfigError, match=r"\['config.py'\] edited"):
        install_configs(exp, store)


def test_an_edited_config_py_does_not_block_a_template_change_elsewhere(made):
    """The normal case: the experiment wrote its own config.py, and the
    template changed only a defaults file.  That file is replaced and
    config.py stays, with no refusal and no --force."""
    repo, store, exp, _ = made
    mine = CONFIG + "# this experiment's\n"
    (exp / "configs" / "config.py").write_text(mine)
    commit(repo, {"configs/defaults/backend.py": "LATENCY = 0.5\n"})
    rebuild(exp, [CodeSpec(f"toy={repo}@HEAD")], store)
    report = install_configs(exp, store)
    assert report["replaced"] == ["defaults/backend.py"]
    assert report["edited_here"] == ["config.py"]
    assert report["edited"] == []
    assert (exp / "configs" / "config.py").read_text() == mine
    assert (exp / "configs/defaults/backend.py").read_text() == "LATENCY = 0.5\n"


def test_an_edited_default_the_template_left_alone_is_kept(made):
    repo, store, exp, _ = made
    (exp / "configs/defaults/backend.py").write_text("LATENCY = 9.0\n")
    commit(repo, {"configs/defaults/task.py": "N = 3\n"})
    rebuild(exp, [CodeSpec(f"toy={repo}@HEAD")], store)
    report = install_configs(exp, store)
    assert report["edited_here"] == ["defaults/backend.py"]
    assert report["copied"] == ["defaults/task.py"]
    assert (exp / "configs/defaults/backend.py").read_text() == "LATENCY = 9.0\n"


def test_force_needs_the_experiment_committed(made, tmp_path):
    repo, store, exp, _ = made
    (exp / "configs/defaults/backend.py").write_text("LATENCY = 9.0\n")
    commit(repo, {"configs/defaults/backend.py": "LATENCY = 0.5\n"})
    rebuild(exp, [CodeSpec(f"toy={repo}@HEAD")], store)
    with pytest.raises(ConfigError, match=r"commit .* first"):
        install_configs(exp, store, force=True)
    evals = tmp_path / "evals"
    git(evals, "init", "-q")
    git(evals, "add", "-A")
    git(evals, "commit", "-q", "-m", "e1")
    report = install_configs(exp, store, force=True)
    assert report["edited"] == ["defaults/backend.py"]
    assert (exp / "configs/defaults/backend.py").read_text() == "LATENCY = 0.5\n"


def test_files_gone_from_the_template_are_kept(made):
    repo, store, exp, _ = made
    (exp / "configs" / "mine.py").write_text("MINE = 1\n")
    git(repo, "rm", "-q", "configs/defaults/backend.py")
    commit(repo, {})
    rebuild(exp, [CodeSpec(f"toy={repo}@HEAD")], store)
    report = install_configs(exp, store)
    assert report["kept"] == ["defaults/backend.py", "mine.py"]
    assert (exp / "configs/defaults/backend.py").exists()


# ---- checks ------------------------------------------------------------------

def test_an_untracked_module_in_the_worktree_is_refused(made):
    _, store, exp, build = made
    tree = store.root / build["code"]["toy"]["worktree"]
    (tree / "toy" / "extra.py").write_text("x = 1\n")
    with pytest.raises(ConfigError, match=r"has edits:\n\?\? toy/extra.py"):
        check_build(exp, store)


def test_bytecode_caches_in_the_worktree_are_not_edits(made):
    _, store, exp, build = made
    tree = store.root / build["code"]["toy"]["worktree"]
    (tree / "toy" / "__pycache__").mkdir()
    (tree / "toy" / "__pycache__" / "x.cpython-312.pyc").write_bytes(b"\0")
    assert check_build(exp, store) == build


def test_environment_changes_are_named():
    from evalcore.build import _environment_changes
    build = {"python": "3.11.9",
             "distributions": {"numpy": "1.26.4", "httpx": "0.27.0"}}
    env = {"python": "3.12.1",
           "distributions": {"numpy": "2.0.0", "torch": "2.5.0"}}
    assert _environment_changes(build, env) == [
        "python 3.11.9 -> 3.12.1", "-httpx 0.27.0", "numpy 1.26.4 -> 2.0.0",
        "+torch 2.5.0"]
    assert _environment_changes(build, build) == []


def test_a_changed_environment_is_refused_until_rebuilt(made):
    """build.json records an older numpy than the one running: ws run
    refuses, naming it.  `rebuild` with no repos records this environment
    and keeps the pins."""
    _, store, exp, build = made
    import numpy
    rec = json.loads((exp / "build.json").read_text())
    rec["distributions"]["numpy"] = "0.0.1"
    (exp / "build.json").write_text(json.dumps(rec))
    with pytest.raises(ConfigError,
                       match=rf"numpy 0.0.1 -> {numpy.__version__}.*ws rebuild"):
        check_build(exp, store)
    new = rebuild(exp, [], store)
    assert new["code"] == build["code"]
    assert [h["distributions"]["numpy"] for h in new["history"]] == ["0.0.1"]
    assert check_build(exp, store) == new


def test_an_edit_in_the_worktree_is_refused(made):
    _, store, exp, build = made
    (store.root / build["code"]["toy"]["worktree"] / "toy" / "__init__.py"
     ).write_text("edited = True\n")
    with pytest.raises(ConfigError, match="has edits"):
        check_build(exp, store)


def test_a_missing_worktree_is_refused(made):
    _, store, exp, build = made
    shutil.rmtree(store.root / build["code"]["toy"]["worktree"])
    with pytest.raises(ConfigError, match="no worktree"):
        check_build(exp, store)


def test_a_package_imported_from_elsewhere_is_refused(made, tmp_path):
    _, store, _, build = made
    tree = store.root / build["code"]["toy"]["worktree"]
    inside = types.SimpleNamespace(__file__=str(tree / "toy" / "__init__.py"))
    outside = types.SimpleNamespace(__file__=str(tmp_path / "toy" / "__init__.py"))
    check_imports(build, store, {"toy": inside})
    with pytest.raises(ConfigError, match=r"imports from .* not the build's"):
        check_imports(build, store, {"toy": outside})


# ---- end to end: ws run in a fresh process -------------------------------------

def test_ws_run_imports_the_build_and_reuses_outputs(tmp_path):
    repo = evalcore_repo(tmp_path)
    store, exp = tmp_path / "store", tmp_path / "evals" / "e"
    p = ws("new", str(exp), "--code", f"evalcore={repo}@HEAD", "--template",
           "evalcore", store=store, cwd=tmp_path)
    assert p.returncode == 0, p.stderr
    (exp / "tasks.jsonl").write_text("\n".join(
        json.dumps({"id": f"t{i}", "prompt": f"say {i}", "gold": i,
                    "grader": "numeric"}) for i in range(3)))

    p = ws("run", str(exp), "--dry-run", store=store, cwd=tmp_path)
    assert p.returncode == 0, p.stderr
    assert "configs: new ['echo']" in p.stdout
    lines = [ln.split() for ln in p.stdout.splitlines() if ln.startswith("echo ")]
    assert [ln[1] for ln in lines] == ["run", "analyse"]
    assert lines[0][3:5] == ["to", "run"] and lines[1][3] == "waits"
    assert not (exp / "outputs").exists()

    p = ws("run", str(exp), store=store, cwd=tmp_path)
    assert p.returncode == 0, p.stderr
    rows = (exp / "outputs" / "echo" / "run" / "rows.jsonl").read_text()
    assert len(rows.splitlines()) == 3
    fin = json.loads((exp / "outputs" / "echo" / "run" / "FINISHED.json"
                      ).read_text())
    # the run recorded the BUILD's evalcore, not the checkout running pytest
    assert fin["code"]["commit"] == git(repo, "rev-parse", "HEAD")

    p = ws("run", str(exp), store=store, cwd=tmp_path)
    assert p.returncode == 0, p.stderr
    assert [ln.split()[3] for ln in p.stdout.splitlines()
            if ln.startswith("echo ")] == ["done", "done"]


def test_ws_run_refuses_a_build_whose_package_imports_elsewhere(tmp_path):
    """A build naming a package the worktree does not hold first on the
    path: here the repo's package dir is renamed after pinning, so the
    child imports evalcore from the test environment instead."""
    repo = evalcore_repo(tmp_path)
    store, exp = tmp_path / "store", tmp_path / "evals" / "e"
    assert ws("new", str(exp), "--code", f"evalcore={repo}@HEAD", "--template",
              "evalcore", store=store, cwd=tmp_path).returncode == 0
    build = json.loads((exp / "build.json").read_text())
    build["code"]["evalcore"]["worktree"] = "code/elsewhere"
    tree = store / "code" / "elsewhere"
    git(repo, "worktree", "add", "-q", "--detach", str(tree),
        build["code"]["evalcore"]["commit"])
    git(tree, "mv", "evalcore", "evalcore_moved")
    git(tree, "commit", "-q", "-m", "moved")
    build["code"]["evalcore"]["commit"] = git(tree, "rev-parse", "HEAD")
    (exp / "build.json").write_text(json.dumps(build))
    p = ws("run", str(exp), "--dry-run", store=store, cwd=tmp_path)
    assert p.returncode != 0
    assert "not the build's worktree" in p.stderr


def test_ws_run_from_inside_a_checkout_still_imports_the_build(tmp_path):
    """`python -m` puts the working directory first on sys.path, so run
    from a checkout of evalcore the re-exec must not import that checkout."""
    repo = evalcore_repo(tmp_path)
    store, exp = tmp_path / "store", tmp_path / "evals" / "e"
    assert ws("new", str(exp), "--code", f"evalcore={repo}@HEAD", "--template",
              "evalcore", store=store, cwd=tmp_path).returncode == 0
    (exp / "tasks.jsonl").write_text(json.dumps(
        {"id": "t0", "prompt": "say 0", "gold": 0, "grader": "numeric"}))
    p = ws("run", str(exp), "--dry-run", store=store, cwd=repo)
    assert p.returncode == 0, p.stderr

"""Workspaces: config objects <-> dicts, resolving through from_config,
resolved directories and their index.

Expected values are hand-written dicts, the JSON route (`from_config` on
the equivalent dict, which predates the workspace), the blake2b of the
canonical JSON computed here with hashlib, or invariances."""

from __future__ import annotations

import hashlib
import json
import sys
import textwrap
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from evalcore import from_config
from evalcore.registry import ConfigError
from evalcore.workspace import (
    NONE_IS_SET,
    REQUIRED,
    build,
    canonical_json,
    current_configs,
    experiment_configs,
    from_dict,
    resolve,
    resolve_experiment,
    to_dict,
    write_resolved,
)

# ---- object <-> dict ---------------------------------------------------------


@dataclass(kw_only=True)
class Backend:
    type: str = "echo"
    latency: float | None = None


@dataclass(kw_only=True)
class Cfg:
    task: dict
    backend: Backend = field(default_factory=Backend)
    grid: dict = field(default_factory=dict)
    repeats: int = 1
    extra: list[Backend] | None = None


def test_to_dict_is_the_hand_written_dict():
    c = Cfg(task={"type": "arithmetic", "digits": 2},
            backend=Backend(latency=0.5), grid={"model": ("a", "b")},
            extra=[Backend(), Backend(type="x")])
    assert to_dict(c) == {
        "task": {"type": "arithmetic", "digits": 2},
        "backend": {"type": "echo", "latency": 0.5},
        "grid": {"model": ["a", "b"]}, "repeats": 1,
        "extra": [{"type": "echo"}, {"type": "x"}]}


def test_none_field_is_an_absent_key():
    assert "latency" not in to_dict(Backend())
    assert "extra" not in to_dict(Cfg(task={}))


@dataclass(kw_only=True)
class Served:
    type: str = "served"
    revision: str | None = field(default=REQUIRED, metadata=NONE_IS_SET)


def test_a_none_is_set_field_writes_null_and_reads_back():
    assert to_dict(Served(revision=None)) == {"type": "served",
                                               "revision": None}
    assert to_dict(Served(revision="abc")) == {"type": "served",
                                                "revision": "abc"}
    assert from_dict(Served, {"type": "served", "revision": None}) == \
        Served(revision=None)
    with pytest.raises(ConfigError, match="revision is REQUIRED"):
        to_dict(Served())
    with pytest.raises(ConfigError, match="NoneType"):
        to_dict(Cfg(task={"p": None}))


@pytest.mark.parametrize("obj,msg", [
    (Cfg(task={"type": REQUIRED}), r"task\.type is REQUIRED"),
    (Cfg(task={}, backend=Backend(type=REQUIRED)), r"backend\.type is REQUIRED"),
    (Cfg(task={}, grid={"m": [1, REQUIRED]}), r"grid\.m\[1\] is REQUIRED"),
    (Cfg(task={1: "x"}), "key 1 is not a string"),
    (Cfg(task={"p": Path("x")}), r"task\.p: PosixPath|task\.p: WindowsPath"),
])
def test_to_dict_refuses_by_dotted_path(obj, msg):
    with pytest.raises(ConfigError, match=msg):
        to_dict(obj)


def test_from_dict_inverts_to_dict():
    c = Cfg(task={"type": "a"}, backend=Backend(latency=1.0),
            extra=[Backend(type="y")])
    assert from_dict(Cfg, to_dict(c)) == c


@pytest.mark.parametrize("data,msg", [
    ({"task": {}, "repeat": 2}, r"Cfg: unknown keys \['repeat'\]"),
    ({"grid": {}}, r"Cfg: missing keys \['task'\]"),
    ({"task": {}, "backend": {"flavor": "x"}},
     r"Cfg\.backend: unknown keys \['flavor'\]"),
    ({"task": {}, "extra": [{"type": "e"}, {"bad": 1}]},
     r"Cfg\.extra\[1\]: unknown keys \['bad'\]"),
    ({"task": {}, "extra": {"type": "e"}}, "expected a list of tables"),
])
def test_from_dict_refuses_by_name(data, msg):
    with pytest.raises(ConfigError, match=msg):
        from_dict(Cfg, data)


# ---- resolve -----------------------------------------------------------------

def tasks_file(d: Path, n: int = 3, name: str = "tasks.jsonl") -> Path:
    p = d / name
    p.write_text("\n".join(json.dumps({"id": f"t{i}", "prompt": f"say {i}",
                                       "gold": i, "grader": "numeric"})
                           for i in range(n)))
    return p


def plain(ws: Path, **over) -> dict:
    """A config with a file task named relative to workspace `ws`."""
    if not (ws / "tasks.jsonl").exists():
        tasks_file(ws)
    c = {"task": {"type": "file", "path": "tasks.jsonl"},
         "backend": {"type": "echo"}, "grid": {"model": ["echo"]},
         "metric": "correct", "options": {"workers": 1}}
    c.update(over)
    return c


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_resolved_config_is_the_json_routes_with_paths_as_given(tmp_path):
    """Both routes give one config: the JSON route's resolved config, with
    no "out" and the task path as given (relative to the workspace)."""
    r = resolve("a", plain(tmp_path), tmp_path)
    json_route = from_config({**plain(tmp_path), "out": "elsewhere.jsonl"},
                             base=tmp_path)
    expect = {k: v for k, v in json_route.config.items() if k != "out"}
    expect["task"] = {**expect["task"], "path": "tasks.jsonl"}
    assert r.config == expect
    assert "out" not in r.config


def test_inputs_record_the_sha256_of_each_file_read(tmp_path):
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text('{"id": "d1", "text": "x"}\n')
    r = resolve("a", plain(tmp_path, task={"type": "file", "path": "tasks.jsonl",
                                           "corpus": "corpus.jsonl"}), tmp_path)
    assert r.config["inputs"] == {"task.path": sha256(tmp_path / "tasks.jsonl"),
                                  "task.corpus": sha256(corpus)}


def test_hash_is_blake2b_of_canonical_json(tmp_path):
    r = resolve("a", plain(tmp_path), tmp_path)
    text = json.dumps(r.config, sort_keys=True, separators=(",", ":"))
    assert r.hash == hashlib.blake2b(text.encode(), digest_size=16).hexdigest()[:8]


def test_hash_is_the_same_wherever_the_workspace_is(tmp_path):
    """No machine path enters: two workspaces in different directories,
    holding the same file, give the same hash."""
    a, b = tmp_path / "here", tmp_path / "there" / "deeper"
    a.mkdir()
    b.mkdir(parents=True)
    assert (resolve("x", plain(a), a).hash == resolve("x", plain(b), b).hash)


def test_hash_follows_the_input_content(tmp_path):
    before = resolve("a", plain(tmp_path), tmp_path).hash
    tasks_file(tmp_path, n=4)                       # same name, new content
    assert resolve("a", plain(tmp_path), tmp_path).hash != before


def test_hash_depends_on_content_not_name_or_key_order(tmp_path):
    a = resolve("a", plain(tmp_path), tmp_path)
    b = resolve("b", dict(reversed(list(plain(tmp_path).items()))), tmp_path)
    c = resolve("a", plain(tmp_path, repeats=2), tmp_path)
    assert a.hash == b.hash
    assert a.hash != c.hash


def test_a_default_written_out_is_the_same_config(tmp_path):
    """repeats 1 is the default: giving it explicitly is the same run."""
    assert (resolve("a", plain(tmp_path), tmp_path).hash
            == resolve("a", plain(tmp_path, repeats=1), tmp_path).hash)


def test_int_and_float_are_different_configs(tmp_path):
    """1 == 1.0 in Python, but not in the canonical JSON or the hash."""
    a = resolve("a", plain(tmp_path, backend={"type": "echo", "latency": 0}),
                tmp_path)
    b = resolve("a", plain(tmp_path, backend={"type": "echo", "latency": 0.0}),
                tmp_path)
    assert a.hash != b.hash


@pytest.mark.parametrize("name", ["", "-a", "a/b", "a b", "../a"])
def test_names_must_be_file_safe(tmp_path, name):
    with pytest.raises(ConfigError, match="file-safe"):
        resolve(name, plain(tmp_path), tmp_path)


def test_out_is_not_the_configs_to_set(tmp_path):
    with pytest.raises(ConfigError, match="sets 'out'"):
        resolve("a", plain(tmp_path, out="x.jsonl"), tmp_path)


def test_an_absolute_input_path_is_refused(tmp_path):
    cfg = plain(tmp_path, task={"type": "file",
                                "path": str(tmp_path / "tasks.jsonl")})
    with pytest.raises(ConfigError, match=r"\['task.path'\] absolute"):
        resolve("a", cfg, tmp_path)


def test_from_config_checks_a_resolved_object(tmp_path):
    with pytest.raises(ConfigError, match=r"options: unknown key\(s\) \['worker'\]"):
        resolve("a", plain(tmp_path, options={"worker": 1}), tmp_path)


def test_base_with_a_file_is_refused(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({**plain(tmp_path), "out": "x.jsonl"}))
    with pytest.raises(ConfigError, match="base is for a dict"):
        from_config(p, base=tmp_path)


# ---- inputs: from_config refuses a changed file ------------------------------

def test_build_rebuilds_the_resolved_config(tmp_path):
    r = resolve("a", plain(tmp_path), tmp_path)
    exp = build(tmp_path, r.config, tmp_path / "o" / "rows.jsonl")
    assert exp.config["inputs"] == r.config["inputs"]
    assert exp.config["task"]["path"] == str((tmp_path / "tasks.jsonl").resolve())


def test_an_input_changed_after_resolving_is_refused(tmp_path):
    r = resolve("a", plain(tmp_path), tmp_path)
    tasks_file(tmp_path, n=5)
    with pytest.raises(ConfigError, match=r"inputs: task\.path has sha256 .* "
                                          "the file changed"):
        build(tmp_path, r.config, "rows.jsonl")


def test_inputs_must_name_exactly_the_files_read(tmp_path):
    r = resolve("a", plain(tmp_path), tmp_path)
    cfg = {**r.config, "inputs": {**r.config["inputs"], "task.corpus": "0" * 64}}
    with pytest.raises(ConfigError, match=r"lists \['task.corpus', 'task.path'\]"):
        build(tmp_path, cfg, "rows.jsonl")


def test_json_route_records_inputs_and_is_a_fixed_point(tmp_path):
    """The resolved config written beside a sink still rebuilds itself."""
    first = from_config({**plain(tmp_path), "out": "r.jsonl"}, base=tmp_path)
    assert first.config["inputs"] == {"task.path": sha256(tmp_path / "tasks.jsonl")}
    assert from_config(first.config).config == first.config


def test_build_refuses_out_in_the_config(tmp_path):
    with pytest.raises(ConfigError, match="pass it as out"):
        build(tmp_path, {"out": "x"}, "y")


# ---- write_resolved and the index ------------------------------------------

def test_index_records_new_unchanged_changed_dropped(tmp_path):
    ws = tmp_path
    a1, b1 = resolve("a", plain(ws), ws), resolve("b", plain(ws), ws)
    a2 = resolve("a", plain(ws, repeats=3), ws)
    assert a1.hash != a2.hash

    assert write_resolved(ws, [a1, b1]) == {
        "new": ["a", "b"], "changed": [], "unchanged": [], "dropped": []}
    assert write_resolved(ws, [a1, b1]) == {
        "new": [], "changed": [], "unchanged": ["a", "b"], "dropped": []}
    assert write_resolved(ws, [a2]) == {
        "new": [], "changed": ["a"], "unchanged": [], "dropped": ["b"]}

    index = json.loads((ws / "resolved_configs" / "index.json").read_text())
    assert index == {"a": {"current": a2.hash, "history": [a1.hash, a2.hash]},
                     "b": {"history": [b1.hash]}}
    assert current_configs(ws) == {
        "a": ws / "resolved_configs" / f"a-{a2.hash}" / "config.json"}
    # going back to a1 reuses its directory and does not repeat its hash
    assert write_resolved(ws, [a1])["changed"] == ["a"]
    index = json.loads((ws / "resolved_configs" / "index.json").read_text())
    assert index["a"] == {"current": a1.hash, "history": [a1.hash, a2.hash]}


def test_written_file_is_the_canonical_json_and_rebuilds(tmp_path):
    ws = tmp_path
    r = resolve("a", plain(ws), ws)
    write_resolved(ws, [r])
    f = current_configs(ws)["a"]
    text = f.read_text()
    assert text == json.dumps(r.config, indent=2, sort_keys=True) + "\n"
    assert canonical_json(r.config) == text
    assert "/" not in json.loads(text)["task"]["path"]     # as given
    build(ws, json.loads(text), "rows.jsonl")              # and it rebuilds


def test_hand_edited_resolved_config_is_refused(tmp_path):
    ws = tmp_path
    r = resolve("a", plain(ws), ws)
    write_resolved(ws, [r])
    f = current_configs(ws)["a"]
    f.write_text(f.read_text().replace('"repeats": 1', '"repeats": 2'))
    with pytest.raises(ConfigError, match="edited by hand"):
        write_resolved(ws, [r])


def test_a_name_twice_is_refused(tmp_path):
    r = resolve("a", plain(tmp_path), tmp_path)
    with pytest.raises(ConfigError, match="given twice"):
        write_resolved(tmp_path, [r, r])


def test_current_configs_by_pattern(tmp_path):
    ws = tmp_path
    write_resolved(ws, [resolve(n, plain(ws), ws) for n in ("x1", "x2", "y")])
    assert sorted(current_configs(ws, "x*")) == ["x1", "x2"]


# ---- workspaces ----------------------------------------------------------------

DEFAULTS = '''
from dataclasses import dataclass, field


@dataclass(kw_only=True)
class Echo:
    type: str = "echo"
    latency: float = 0.0


def echo() -> Echo:
    return Echo()
'''

CONFIG = '''
from configs.defaults.backend import echo


def configs():
    out = {}
    for lat in LATENCIES:
        b = echo()
        b.latency = lat
        out[f"echo-{lat}"] = {
            "task": {"type": "file", "path": "tasks.jsonl"},
            "backend": b, "grid": {"model": ["echo"]}, "metric": "correct"}
    return out
'''


def workspace(root: Path, name: str, latencies: list[float]) -> Path:
    ws = root / name
    (ws / "configs" / "defaults").mkdir(parents=True)
    (ws / "configs" / "__init__.py").write_text("")
    (ws / "configs" / "defaults" / "__init__.py").write_text("")
    (ws / "configs" / "defaults" / "backend.py").write_text(DEFAULTS)
    (ws / "configs" / "config.py").write_text(
        f"LATENCIES = {latencies!r}\n" + textwrap.dedent(CONFIG))
    tasks_file(ws)
    return ws


def test_each_workspace_loads_its_own_copy(tmp_path):
    """Two workspaces, one package name: each import is its own file, and
    neither sys.path nor sys.modules keeps a trace."""
    path_before = list(sys.path)
    a = workspace(tmp_path, "a", [0.0])
    b = workspace(tmp_path, "b", [0.25, 0.5])
    assert sorted(experiment_configs(a)) == ["echo-0.0"]
    assert sorted(experiment_configs(b)) == ["echo-0.25", "echo-0.5"]
    assert sorted(experiment_configs(a)) == ["echo-0.0"]
    assert sys.path == path_before
    assert not [m for m in sys.modules if m == "configs"
                or m.startswith("configs.")]


def test_resolve_experiment_finds_inputs_in_the_workspace(tmp_path):
    ws = workspace(tmp_path, "a", [0.5, 0.25])
    rs = resolve_experiment(ws)
    assert [r.name for r in rs] == ["echo-0.25", "echo-0.5"]
    assert [r.config["backend"] for r in rs] == [
        {"type": "echo", "latency": 0.25}, {"type": "echo", "latency": 0.5}]
    assert {r.config["task"]["path"] for r in rs} == {"tasks.jsonl"}
    assert {r.config["inputs"]["task.path"] for r in rs} == {
        sha256(ws / "tasks.jsonl")}


def test_a_workspace_without_config_py_is_refused(tmp_path):
    with pytest.raises(ConfigError, match=r"no configs/config\.py"):
        experiment_configs(tmp_path)


def test_configs_must_return_a_mapping(tmp_path):
    ws = workspace(tmp_path, "a", [0.0])
    (ws / "configs" / "config.py").write_text("def configs():\n    return [1]\n")
    with pytest.raises(ConfigError, match=r"must return \{name: config\}"):
        experiment_configs(ws)


def test_an_absolute_cache_dir_is_refused(tmp_path):
    cfg = plain(tmp_path, options={"cache_dir": str(tmp_path / "cache")})
    with pytest.raises(ConfigError, match=r"\['options.cache_dir'\] absolute"):
        resolve("a", cfg, tmp_path)


STEPS_HOOK = '''
from evalcore.steps import ExperimentSteps


def configs():
    return {"x": {"task": {"type": "file", "path": "tasks.jsonl"},
                  "backend": {"type": "echo"}, "grid": {"model": ["echo"]}}}


def steps(exp_dir, resolved, store_root):
    run, _ = ExperimentSteps(exp_dir, resolved["x"]).steps()
    return {"x": [run]}
'''


def test_config_py_steps_replace_the_default_pair(tmp_path):
    from evalcore.steps import experiment_steps
    ws = workspace(tmp_path, "a", [0.0])
    default = experiment_steps(ws, resolve_experiment(ws))
    assert {n: [s.name for s in v] for n, v in default.items()} == {
        "echo-0.0": ["run", "analyse"]}
    (ws / "configs" / "config.py").write_text(STEPS_HOOK)
    own = experiment_steps(ws, resolve_experiment(ws))
    assert {n: [s.name for s in v] for n, v in own.items()} == {"x": ["run"]}


def test_no_configs_needs_steps(tmp_path):
    from evalcore.steps import experiment_steps
    ws = workspace(tmp_path, "a", [0.0])
    (ws / "configs" / "config.py").write_text("def configs():\n    return {}\n")
    with pytest.raises(ConfigError, match="defines no steps"):
        experiment_steps(ws, resolve_experiment(ws))

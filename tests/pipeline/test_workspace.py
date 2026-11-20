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
    REQUIRED,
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

def tasks_file(d: Path, n: int = 3) -> Path:
    p = d / "tasks.jsonl"
    p.write_text("\n".join(json.dumps({"id": f"t{i}", "prompt": f"say {i}",
                                       "gold": i, "grader": "numeric"})
                           for i in range(n)))
    return p


def plain(tmp_path: Path, **over) -> dict:
    c = {"task": {"type": "file", "path": str(tasks_file(tmp_path))},
         "backend": {"type": "echo"}, "grid": {"model": ["echo"]},
         "metric": "correct", "options": {"workers": 1}}
    c.update(over)
    return c


def test_resolved_config_is_the_json_routes_resolved_config(tmp_path):
    """Both routes give one config: the JSON route's resolved config, with
    only "out" differing."""
    r = resolve("a", plain(tmp_path))
    json_route = from_config({**plain(tmp_path), "out": "elsewhere.jsonl"})
    expect = {k: v for k, v in json_route.config.items() if k != "out"}
    assert {k: v for k, v in r.config.items() if k != "out"} == expect
    assert r.config["out"] == f"outputs/a-{r.hash}/rows.jsonl"


def test_hash_is_blake2b_of_canonical_json_without_out(tmp_path):
    r = resolve("a", plain(tmp_path))
    body = {k: v for k, v in r.config.items() if k != "out"}
    text = json.dumps(body, sort_keys=True, separators=(",", ":"))
    assert r.hash == hashlib.blake2b(text.encode(), digest_size=16).hexdigest()[:8]


def test_hash_depends_on_content_not_name_or_key_order(tmp_path):
    a = resolve("a", plain(tmp_path))
    b = resolve("b", dict(reversed(list(plain(tmp_path).items()))))
    c = resolve("a", plain(tmp_path, repeats=2))
    assert a.hash == b.hash
    assert a.hash != c.hash


def test_a_default_written_out_is_the_same_config(tmp_path):
    """repeats 1 is the default: giving it explicitly is the same run."""
    assert (resolve("a", plain(tmp_path)).hash
            == resolve("a", plain(tmp_path, repeats=1)).hash)


def test_int_and_float_are_different_configs(tmp_path):
    """1 == 1.0 in Python, but not in the canonical JSON or the hash."""
    a = resolve("a", plain(tmp_path, backend={"type": "echo", "latency": 0}))
    b = resolve("a", plain(tmp_path, backend={"type": "echo", "latency": 0.0}))
    assert a.hash != b.hash


@pytest.mark.parametrize("name", ["", "-a", "a/b", "a b", "../a"])
def test_names_must_be_file_safe(tmp_path, name):
    with pytest.raises(ConfigError, match="file-safe"):
        resolve(name, plain(tmp_path))


def test_out_is_the_workspaces_to_assign(tmp_path):
    with pytest.raises(ConfigError, match="sets 'out'"):
        resolve("a", plain(tmp_path, out="x.jsonl"))


def test_from_config_checks_a_resolved_object(tmp_path):
    with pytest.raises(ConfigError, match=r"options: unknown key\(s\) \['worker'\]"):
        resolve("a", plain(tmp_path, options={"worker": 1}))


def test_relative_inputs_are_found_against_base(tmp_path):
    d = tmp_path / "ws"
    d.mkdir()
    tasks_file(d)
    r = resolve("a", plain(tmp_path, task={"type": "file", "path": "tasks.jsonl"}),
                base=d)
    assert r.config["task"]["path"] == str((d / "tasks.jsonl").resolve())


def test_base_with_a_file_is_refused(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({**plain(tmp_path), "out": "x.jsonl"}))
    with pytest.raises(ConfigError, match="base is for a dict"):
        from_config(p, base=tmp_path)


# ---- write_resolved and the index ------------------------------------------

def test_index_records_new_unchanged_changed_dropped(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    a1, b1 = resolve("a", plain(tmp_path)), resolve("b", plain(tmp_path))
    a2 = resolve("a", plain(tmp_path, repeats=3))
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
    ws = tmp_path / "ws"
    ws.mkdir()
    r = resolve("a", plain(tmp_path))
    write_resolved(ws, [r])
    f = current_configs(ws)["a"]
    text = f.read_text()
    assert text == json.dumps(r.config, indent=2, sort_keys=True) + "\n"
    assert canonical_json(r.config) == text
    # the file is itself a config: it rebuilds the same resolved config
    again = from_config(f)
    assert again.config == r.config


def test_hand_edited_resolved_config_is_refused(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    r = resolve("a", plain(tmp_path))
    write_resolved(ws, [r])
    f = current_configs(ws)["a"]
    f.write_text(f.read_text().replace('"repeats": 1', '"repeats": 2'))
    with pytest.raises(ConfigError, match="edited by hand"):
        write_resolved(ws, [r])


def test_a_name_twice_is_refused(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    r = resolve("a", plain(tmp_path))
    with pytest.raises(ConfigError, match="given twice"):
        write_resolved(ws, [r, r])


def test_current_configs_by_pattern(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    write_resolved(ws, [resolve(n, plain(tmp_path)) for n in ("x1", "x2", "y")])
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
    assert {r.config["task"]["path"] for r in rs} == {
        str((ws / "tasks.jsonl").resolve())}


def test_a_workspace_without_config_py_is_refused(tmp_path):
    with pytest.raises(ConfigError, match=r"no configs/config\.py"):
        experiment_configs(tmp_path)


def test_configs_must_return_a_mapping(tmp_path):
    ws = workspace(tmp_path, "a", [0.0])
    (ws / "configs" / "config.py").write_text("def configs():\n    return [1]\n")
    with pytest.raises(ConfigError, match=r"must return \{name: config\}"):
        experiment_configs(ws)

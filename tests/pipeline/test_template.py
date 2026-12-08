"""The config template in configs/: its classes match the registry, and
its config.py resolves to the hand-written dict it stands for.

Template annotations change nothing in a resolved dict, so a class could
drift from its factory unnoticed; the schema test is what catches it."""

from __future__ import annotations

import dataclasses
import importlib
import shutil
import sys
from pathlib import Path

import pytest

from evalcore import from_config
from evalcore.registry import REGISTRIES, ConfigError
from evalcore.workspace import REQUIRED, experiment_configs, resolve

REPO = Path(__file__).resolve().parents[2]
KINDS = {"backends": "backend", "tasks": "task", "analyses": "analysis"}


def _purge() -> None:
    for m in [m for m in sys.modules if m == "configs" or m.startswith("configs.")]:
        del sys.modules[m]


@pytest.fixture
def defaults():
    _purge()
    sys.path.insert(0, str(REPO))
    try:
        yield {mod: importlib.import_module(f"configs.defaults.{mod}")
               for mod in KINDS}
    finally:
        sys.path.remove(str(REPO))
        _purge()


def classes(module) -> list[type]:
    return [c for c in vars(module).values()
            if isinstance(c, type) and dataclasses.is_dataclass(c)
            and c.__module__ == module.__name__]


def test_every_template_class_is_its_factorys_schema(defaults):
    checked = 0
    for mod, kind in KINDS.items():
        for cls in classes(defaults[mod]):
            fields = {f.name: f.default for f in dataclasses.fields(cls)}
            name = fields.pop("type")
            keys, _ = REGISTRIES[kind].schema(name)
            expect = {k: ("required" if v == "required" else v)
                      for k, v in keys.items()}
            got = {k: ("required" if v is REQUIRED else v)
                   for k, v in fields.items()}
            assert got == expect, f"{kind} {name} ({cls.__name__})"
            checked += 1
    assert checked == 7


def test_template_classes_are_keyword_only_and_have_real_annotations(defaults):
    """kw_only lets optional fields sit anywhere; string annotations would
    break once the loader purges the configs package."""
    for mod in KINDS:
        for cls in classes(defaults[mod]):
            for f in dataclasses.fields(cls):
                assert f.kw_only, f"{cls.__name__}.{f.name}"
                assert not isinstance(f.type, str), f"{cls.__name__}.{f.name}"


def test_the_template_config_resolves_to_the_dict_it_stands_for(tmp_path):
    ws = tmp_path / "ws"
    shutil.copytree(REPO / "configs", ws / "configs",
                    ignore=shutil.ignore_patterns("__pycache__"))
    (ws / "tasks.jsonl").write_text('{"id": "t0", "prompt": "say 0", '
                                    '"gold": 0, "grader": "numeric"}\n')
    objs = experiment_configs(ws)
    assert sorted(objs) == ["example"]
    with pytest.raises(ConfigError, match=r"example\.task\.path is REQUIRED"):
        resolve("example", objs["example"], ws)
    objs["example"]["task"].path = "tasks.jsonl"
    by_hand = {"task": {"type": "file", "path": "tasks.jsonl"},
               "backend": {"type": "echo"}, "grid": {"model": ["echo"]},
               "analyses": {"summary": {"type": "summary",
                                        "metric": "correct"}}}
    r = resolve("example", objs["example"], ws)
    json_route = from_config({**by_hand, "out": "x.jsonl"}, base=ws).config
    expect = {k: v for k, v in json_route.items() if k != "out"}
    expect["task"]["path"] = "tasks.jsonl"
    assert r.config == expect


def test_the_vllm_template_states_an_unpinned_revision(defaults):
    """revision=None is written as null and reaches the factory, which
    requires the key; left REQUIRED, the template is refused by name."""
    from evalcore.workspace import to_dict
    vllm = defaults["backends"].VLLM
    spec = to_dict(vllm(base_url="http://x:8000", revision=None,
                        prompt_answers=True))
    assert spec["revision"] is None
    be = REGISTRIES["backend"].build(spec)
    assert be.revision is None and be.prompt_answers
    with pytest.raises(ConfigError, match="revision is REQUIRED"):
        to_dict(vllm(base_url="http://x:8000"))

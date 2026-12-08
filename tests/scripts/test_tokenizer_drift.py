"""scripts/tokenizer_drift.py: which file changes count as tokenizer drift
(hand-built revisions), and that every pin is a full commit id."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[2] / "scripts" / "tokenizer_drift.py"
spec = importlib.util.spec_from_file_location("tokenizer_drift", PATH)
td = importlib.util.module_from_spec(spec)
spec.loader.exec_module(td)

PINNED = {"tokenizer.json": "t1", "tokenizer_config.json": "c1",
          "README.md": "r1", "model.safetensors": "w1",
          "original/tokenizer.model": "o1"}


@pytest.mark.parametrize("main,want", [
    (PINNED, []),                                              # same commit content
    ({**PINNED, "README.md": "r2", "model.safetensors": "w2"}, []),  # not read
    ({**PINNED, "original/tokenizer.model": "o2"}, []),        # not top level
    ({**PINNED, "tokenizer_config.json": "c2"}, ["tokenizer_config.json"]),
    ({**PINNED, "chat_template.jinja": "j1"}, ["chat_template.jinja"]),  # added
    ({k: v for k, v in PINNED.items() if k != "tokenizer.json"},
     ["tokenizer.json"]),                                      # removed
    ({**PINNED, "additional_chat_templates/tool_use.jinja": "x"},
     ["additional_chat_templates/tool_use.jinja"]),
    ({**PINNED, "config.json": "k1", "tokenizer.json": "t2"},
     ["config.json", "tokenizer.json"]),                       # sorted
])
def test_changed_tokenizer_files(main, want):
    assert td.changed_tokenizer_files(PINNED, main) == want


def test_every_pin_is_a_full_commit_id():
    pins = json.loads(td.PINS.read_text())
    assert pins and all(re.fullmatch(r"[0-9a-f]{40}", r) for r in pins.values())

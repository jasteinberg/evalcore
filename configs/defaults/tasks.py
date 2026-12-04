"""Specs for the tasks used most (file, arithmetic), with the factory's
defaults; any other registered task is a {"type": ...} dict.
No `from __future__ import annotations` (see backends.py)."""

from dataclasses import dataclass

from evalcore.workspace import REQUIRED


@dataclass(kw_only=True)
class FileTask:
    """Canonical JSONL (or foreign, with mapping); paths relative to the
    experiment directory."""
    type: str = "file"
    path: str = REQUIRED
    name: str | None = None
    mapping: dict | None = None
    corpus: str | None = None


@dataclass(kw_only=True)
class Arithmetic:
    """Generated n-digit arithmetic, scored by teacher forcing."""
    type: str = "arithmetic"
    digits: int = 2
    n_items: int = 1024
    n_shots: int = 4
    op: str = "+"
    seed: int = 0
    spaced: bool = False
    exclude_leaks: bool = True

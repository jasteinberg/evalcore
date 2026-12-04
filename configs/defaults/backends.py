"""Specs for the echo, http and hf backends, with the factory's defaults
(tests/pipeline/test_template.py pins each against the registry); any
other registered backend is a {"type": ...} dict.

A field set to None is left out of the resolved config, so it takes the
factory's default (which is None for every optional field here).

No `from __future__ import annotations` in this package: the workspace
loader needs real annotations (see evalcore/workspace.py)."""

from dataclasses import dataclass

from evalcore.workspace import REQUIRED


@dataclass(kw_only=True)
class Echo:
    """Reverses the prompt: offline plumbing checks."""
    type: str = "echo"
    latency: float = 0.0


@dataclass(kw_only=True)
class HTTP:
    """anthropic / openai / gemini; the API key from the environment.
    The model goes in default_params or in the grid."""
    type: str = "http"
    flavour: str = REQUIRED
    default_params: dict | None = None
    base_url: str | None = None
    timeout: float = 120.0


@dataclass(kw_only=True)
class HF:
    """A local transformers model."""
    type: str = "hf"
    model: str = REQUIRED
    revision: str | None = None
    dtype: str = "float32"
    device: str | None = None
    generate: bool = False
    default_params: dict | None = None


def echo() -> Echo:
    """A named default: a function returning a fresh object, so an
    override in one config cannot leak into another."""
    return Echo()

"""Specs for the echo, http, vllm and hf backends, with the factory's defaults
(tests/pipeline/test_template.py pins each against the registry); any
other registered backend is a {"type": ...} dict.

A field set to None is left out of the resolved config, so it takes the
factory's default (which is None for every optional field here).  The
exception is VLLM.revision (NONE_IS_SET): it is required, and None is
written as null, stating that the weights are fixed by their path.

No `from __future__ import annotations` in this package: the workspace
loader needs real annotations (see evalcore/workspace.py)."""

from dataclasses import dataclass, field

from evalcore.workspace import NONE_IS_SET, REQUIRED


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
    answer_top_k: int | None = None


@dataclass(kw_only=True)
class VLLM:
    """A vLLM server (`vllm serve`), keyed on the weights it serves and
    `revision`, not on its URL.  The model goes in default_params or in
    the grid.  The answers read: prompt_answers (exact) or answer_top_k
    (partial), not both."""
    type: str = "vllm"
    base_url: str = REQUIRED
    revision: str | None = field(default=REQUIRED, metadata=NONE_IS_SET)
    default_params: dict | None = None
    timeout: float = 120.0
    answer_top_k: int | None = None
    prompt_answers: bool = False
    open_prefix_check: str = "all"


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
    answer_top_k: int | None = None
    chat_template_kwargs: dict | None = None
    open_prefix_check: str = "all"


def echo() -> Echo:
    """A named default: a function returning a fresh object, so an
    override in one config cannot leak into another."""
    return Echo()

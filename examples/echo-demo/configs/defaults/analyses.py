"""Analysis specs, one class per registered analysis, with the factory's
defaults.  No `from __future__ import annotations` (see backends.py)."""

from dataclasses import dataclass

from evalcore.workspace import REQUIRED


@dataclass(kw_only=True)
class Summary:
    """The metric's mean per cell with a cluster-bootstrap interval."""
    type: str = "summary"
    metric: str = REQUIRED
    by: list[str] | None = None
    n_boot: int = 5000
    seed: int = 0
    alpha: float = 0.05
    method: str = "bca"
    label: str | None = None
    floor: dict | None = None
    higher_is_better: bool = True

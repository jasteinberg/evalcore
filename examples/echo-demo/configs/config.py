"""This experiment's configs: configs() returns {name: config}.

A config is what `from_config` reads, without "out" (the runner puts the
output in the store).  Components are the classes in defaults/, or plain
dicts {"type": ..., ...}.  Every value is computed here, in Python (a grid
as a loop, a variant as a function over finished objects), and what is
written to resolved_configs/ and run is the resolved dict.  Input files
are named relative to the experiment directory.

`python -m evalcore ws run <dir> --dry-run` resolves these and prints the
plan.  A field left REQUIRED is refused by name.
"""

from configs.defaults.analyses import Summary
from configs.defaults.backends import Echo
from configs.defaults.tasks import FileTask
from evalcore.workspace import REQUIRED


def configs() -> dict:
    return {
        "example": {
            "task": FileTask(path=REQUIRED),
            "backend": Echo(),
            "grid": {"model": ["echo"]},
            "analyses": {"summary": Summary(metric="correct")},
        },
    }

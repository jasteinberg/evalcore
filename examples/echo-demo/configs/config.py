from configs.defaults.analyses import Summary
from configs.defaults.backends import Echo
from configs.defaults.tasks import FileTask

LEVELS = (0.95, 0.80)            # interval levels: one config each


def config(level: float) -> dict:
    return {
        "task": FileTask(path="tasks.jsonl"),
        "backend": Echo(),
        "grid": {"model": ["echo"]},
        "repeats": 2,
        "analyses": {"summary": Summary(metric="correct",
                                        alpha=round(1 - level, 2))},
    }


def configs() -> dict:
    return {f"ci{round(100 * level)}": config(level) for level in LEVELS}

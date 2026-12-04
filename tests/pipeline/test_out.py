"""Where a run's outputs go: `out` names the sink (x.jsonl) or a
directory holding it, and --out on the command line replaces the
config's out.  Expected file lists are written by hand."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from support.gitrepos import clean_env

from evalcore import from_config
from evalcore.core.records import sink_path


def test_sink_path():
    assert sink_path("runs/x.jsonl") == Path("runs/x.jsonl")
    assert sink_path("runs/x") == Path("runs/x/rows.jsonl")
    assert sink_path("runs/x/") == Path("runs/x/rows.jsonl")
    assert sink_path("runs/x.v2") == Path("runs/x.v2/rows.jsonl")


def config(tmp_path: Path, out: str) -> Path:
    (tmp_path / "tasks.jsonl").write_text("\n".join(
        json.dumps({"id": f"t{i}", "prompt": f"say {i}",
                    "gold": i if i % 2 else i + 100, "grader": "numeric"})
        for i in range(24)) + "\n")       # 24 clusters, half correct
    path = tmp_path / "demo.json"
    path.write_text(json.dumps({
        "out": out, "task": {"type": "file", "path": "tasks.jsonl"},
        "backend": {"type": "echo"}, "grid": {"model": ["echo"]},
        "metric": "correct", "options": {"workers": 1}}))
    return path


def test_a_directory_out_holds_every_output(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    exp = from_config(config(tmp_path, "runs/demo/"))
    assert exp.out == Path("runs/demo/rows.jsonl")
    exp.run()
    # repo.patch is written only when the package's checkout is dirty
    names = sorted(p.name for p in (tmp_path / "runs" / "demo").iterdir()
                   if p.name != "rows.jsonl.repo.patch")
    assert names == ["rows.jsonl", "rows.jsonl.analysis",
                     "rows.jsonl.calibration.json", "rows.jsonl.config.json",
                     "rows.jsonl.done", "rows.jsonl.events.jsonl",
                     "rows.jsonl.manifest.jsonl", "rows.jsonl.run.json"]
    assert sorted(p.name for p in (tmp_path / "runs").iterdir()) == ["demo"]


def test_out_on_the_command_line_replaces_the_configs(tmp_path):
    cfg = config(tmp_path, "runs/from_config/")
    p = subprocess.run([sys.executable, "-m", "evalcore", "run", str(cfg),
                        "--out", "runs/given/"], cwd=tmp_path, env=clean_env(),
                       capture_output=True, text=True, timeout=300,
                       check=False)
    assert p.returncode == 0, p.stderr
    assert not (tmp_path / "runs" / "from_config").exists()
    resolved = json.loads((tmp_path / "runs" / "given" /
                           "rows.jsonl.config.json").read_text())
    assert resolved["out"] == "runs/given/"

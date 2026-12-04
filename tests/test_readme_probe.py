"""The README's probe example (the `<!-- probe example -->` block), run as
written on a tiny random-init Qwen2.  The expected value is the model's
own `output_hidden_states`, computed without any hook: block L's output
is hidden_states[L + 1] (hidden_states[0] is the embedding), at the last
prompt token.  Block 0 of two, so the value is not the final-norm
output that the last entry of hidden_states is in Qwen2."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from evalcore import (  # noqa: E402
    HFBackend,
    Item,
    Request,
    execute,
    grid,
    load_arrays,
    units,
)

REPO = Path(__file__).resolve().parents[1]
BLOCK = re.compile(r"<!-- probe example -->\n```python\n(.*?)```", re.DOTALL)


def _example():
    spec = importlib.util.spec_from_file_location(
        "probe_example", REPO / "examples" / "probe_example.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_readme_probe_reads_block_outputs_at_the_read_position(tmp_path):
    code = BLOCK.findall((REPO / "README.md").read_text())
    assert len(code) == 1
    ex = _example()
    model = ex.tiny_qwen()
    ns: dict = {}
    exec(code[0].replace("backend = HFBackend(model, tokenizer, ",
                         "# backend = HFBackend(model, tokenizer, "), ns)
    probe = ns["ResidAtRead"](layer=0)
    prompts = [[11, 12, 13], [20, 21, 22, 23, 24, 25]]   # two lengths: padding
    items = [Item(f"p{i}", {"ids": ids}) for i, ids in enumerate(prompts)]
    be = HFBackend(model, ex.TOKENIZER, device="cpu", probe=probe)
    out = tmp_path / "rows.jsonl"
    df = execute(units(grid({"m": ["tiny"]}), items), be,
                 lambda u: Request(u.id, [], {}, input_ids=u.item.payload["ids"],
                                   candidates=[5, 6]),
                 lambda u, r: {}, out, batch_size=2)
    assert len(df) == 2
    for _, row in df.iterrows():
        ids = prompts[int(row["item_id"][1:])]
        got = load_arrays(out, row["meta_arrays"])["resid"]
        with torch.no_grad():
            hs = model(torch.tensor([ids]), output_hidden_states=True
                       ).hidden_states
        want = hs[1][0, len(ids) - 1].float().numpy()
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)

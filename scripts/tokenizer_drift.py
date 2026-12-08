#!/usr/bin/env python3
"""Report pinned test tokenizers whose files changed on the Hub since the pin.

The tests read each Hugging Face tokenizer at a pinned commit
(tests/support/tokenizer_revisions.json), so an upstream change cannot
alter them.  This script compares, for each pin, the files a tokenizer is
built from (TOKENIZER_FILES) at the pinned commit and at the repository's
`main`, by their git blob ids.  A repository whose `main` moved without
touching those files is reported and not counted as drift.

    python scripts/tokenizer_drift.py            # report; exit 1 on drift
    python scripts/tokenizer_drift.py --write    # also move every pin whose
                                                 # main moved to main

After --write, run the tests (EVALCORE_TEST_HUB_DOWNLOADS=1 to fetch the new
revisions) and commit the pin file on its own, so the commit names what
changed upstream.  Needs huggingface_hub; reads metadata only, no token
(file metadata of a gated repository is public).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

PINS = (Path(__file__).resolve().parents[1] / "tests" / "support"
        / "tokenizer_revisions.json")

# Top-level files AutoTokenizer.from_pretrained may read: the tokenizer
# itself, its configuration and chat templates, and config.json (whose
# model_type chooses the tokenizer class)
TOKENIZER_FILES = frozenset({
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "added_tokens.json", "tokenizer.model", "spiece.model", "tekken.json",
    "vocab.json", "vocab.txt", "merges.txt", "chat_template.jinja",
    "chat_template.json", "config.json"})
TEMPLATE_DIR = "additional_chat_templates/"


def tokenizer_files(blobs: Mapping[str, str]) -> dict[str, str]:
    """The entries of `blobs` (repository path -> blob id) a tokenizer is
    built from."""
    return {f: b for f, b in blobs.items()
            if f in TOKENIZER_FILES or f.startswith(TEMPLATE_DIR)}


def changed_tokenizer_files(pinned: Mapping[str, str],
                            main: Mapping[str, str]) -> list[str]:
    """Tokenizer files added, removed or changed between two revisions,
    each given as repository path -> blob id, sorted."""
    a, b = tokenizer_files(pinned), tokenizer_files(main)
    return sorted(f for f in set(a) | set(b) if a.get(f) != b.get(f))


def blobs_at(api: Any, name: str, revision: str) -> tuple[str, dict[str, str]]:
    """The commit `revision` resolves to, and its files' blob ids."""
    info = api.model_info(name, revision=revision, files_metadata=True)
    return info.sha, {s.rfilename: s.blob_id for s in info.siblings}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write", action="store_true",
                    help="move every pin whose main moved to main")
    args = ap.parse_args(argv)
    from huggingface_hub import HfApi
    api = HfApi(token=False)
    pins: dict[str, str] = json.loads(PINS.read_text())
    drift, moved = 0, {}
    for name, pinned in sorted(pins.items()):
        head, main_blobs = blobs_at(api, name, "main")
        if head == pinned:
            print(f"current  {name}")
            continue
        moved[name] = head
        _, pinned_blobs = blobs_at(api, name, pinned)
        changed = changed_tokenizer_files(pinned_blobs, main_blobs)
        if changed:
            drift += 1
            print(f"DRIFT    {name} {pinned[:12]} -> {head[:12]}: {changed}")
        else:
            print(f"moved    {name} {pinned[:12]} -> {head[:12]} "
                  f"(no tokenizer file changed)")
    if args.write and moved:
        PINS.write_text(json.dumps({**pins, **moved}, indent=2,
                                   sort_keys=True) + "\n")
        print(f"wrote {len(moved)} pin(s) to {PINS.name}")
    return 1 if drift else 0


if __name__ == "__main__":
    sys.exit(main())

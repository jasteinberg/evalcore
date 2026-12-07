"""The rows an analysis reads (records.latest_rows) and their order-free
identity (records.rows_digest), which keys the steps downstream of a run.

Expected values: pandas' drop_duplicates(keep="last") for the kept rows
(an implementation independent of latest_rows, and the rule to_frame
applied before it), hand cases, and invariances (a permutation of the
rows leaves the digest, a changed value moves it)."""

from __future__ import annotations

import json
import random

import pandas as pd
import pytest

from evalcore.core.records import latest_rows, rows_digest, to_frame


def write(path, rows, extra=""):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows) + extra)
    return path


def test_latest_rows_by_hand():
    rows = [{"unit_id": "a", "v": 1}, {"unit_id": "b", "v": 2},
            {"unit_id": "a", "v": 3}]
    # a's last row is the third; b's row comes before it in the file
    assert latest_rows(rows) == [{"unit_id": "b", "v": 2},
                                 {"unit_id": "a", "v": 3}]


def test_latest_rows_is_pandas_keep_last():
    rng = random.Random(0)
    for _ in range(200):
        rows = [{"unit_id": rng.choice("abcde"), "i": i}
                for i in range(rng.randint(1, 12))]
        ref = (pd.DataFrame(rows).drop_duplicates(subset="unit_id",
                                                  keep="last")
               .to_dict("records"))
        assert latest_rows(rows) == ref


def test_to_frame_keeps_the_last_row_of_each_unit(tmp_path):
    rows = [{"unit_id": "a", "v": 1.0}, {"unit_id": "b", "v": 2.0},
            {"unit_id": "a", "v": 3.0}]
    df = to_frame(write(tmp_path / "rows.jsonl", rows))
    assert list(df["unit_id"]) == ["b", "a"] and list(df["v"]) == [2.0, 3.0]


def test_the_digest_ignores_the_order_of_distinct_units(tmp_path):
    rows = [{"unit_id": f"u{i}", "correct": i % 2, "text": "x" * i}
            for i in range(6)]
    a = rows_digest(write(tmp_path / "a.jsonl", rows))
    for seed in range(5):
        shuffled = rows[:]
        random.Random(seed).shuffle(shuffled)
        assert rows_digest(write(tmp_path / f"s{seed}.jsonl", shuffled)) == a


def test_the_digest_reads_which_row_of_a_unit_is_last(tmp_path):
    """A re-score supersedes a row: swapping the two rows of one unit
    changes the kept row, so the digest moves."""
    first, second = {"unit_id": "u", "v": 1}, {"unit_id": "u", "v": 2}
    assert (rows_digest(write(tmp_path / "a.jsonl", [first, second]))
            != rows_digest(write(tmp_path / "b.jsonl", [second, first])))
    # and a superseded row does not count
    assert (rows_digest(write(tmp_path / "c.jsonl", [first, second]))
            == rows_digest(write(tmp_path / "d.jsonl", [second])))


def test_the_digest_moves_with_a_value_and_skips_a_fragment(tmp_path):
    rows = [{"unit_id": "a", "v": 1}, {"unit_id": "b", "v": 2}]
    base = rows_digest(write(tmp_path / "a.jsonl", rows))
    assert rows_digest(write(tmp_path / "b.jsonl",
                             [rows[0], {"unit_id": "b", "v": 3}])) != base
    # the fragment a crash leaves mid-write: to_frame skips it, so does this
    frag = write(tmp_path / "c.jsonl", rows, extra='{"unit_id": "c", "v"')
    assert rows_digest(frag) == base
    with pytest.warns(RuntimeWarning, match="unreadable"):
        assert list(to_frame(frag)["unit_id"]) == ["a", "b"]

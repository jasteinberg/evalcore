"""The rows an analysis reads (records.latest_index, kept_lines) and their
order-free identity (records.rows_digest), which keys the steps downstream
of a run.

Expected values: the frame `to_frame` built before latest_index existed,
pd.DataFrame(rows).drop_duplicates(subset="unit_id", keep="last") (an
independent implementation: columns, their order and dtypes included),
hand cases, and invariances (a permutation of the rows leaves the digest,
a changed value moves it)."""

from __future__ import annotations

import json
import random

import pandas as pd
import pytest

from evalcore.core.records import kept_lines, latest_index, rows_digest, to_frame


def write(path, rows, extra=""):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows) + extra)
    return path


def old_frame(rows):
    """to_frame's frame as it was built before latest_index (18ae416)."""
    return (pd.DataFrame(rows).drop_duplicates(subset="unit_id", keep="last")
            .reset_index(drop=True))


def test_latest_index_by_hand():
    rows = [{"unit_id": "a", "v": 1}, {"unit_id": "b", "v": 2},
            {"unit_id": "a", "v": 3}]
    # a's last row is the third; b's row comes before it in the file
    assert latest_index(rows) == [1, 2]


def test_to_frame_is_the_frame_it_was(tmp_path):
    """Rows with different fields: a superseded row's field stays a column
    (all NaN), and columns, their order and dtypes are as before."""
    rng = random.Random(0)
    fields = ["correct", "parse_error", "score", "text"]
    for k in range(100):
        rows = []
        for i in range(rng.randint(1, 10)):
            r = {"unit_id": rng.choice("abcd"), "i": i}
            for f in rng.sample(fields, rng.randint(0, 3)):
                r[f] = rng.choice([True, 0.5, "x", None])
            rows.append(r)
        got = to_frame(write(tmp_path / f"{k}.jsonl", rows))
        ref = old_frame(rows)
        # to_frame then derives status and adds its own columns
        pd.testing.assert_frame_equal(got[list(ref.columns)], ref)


def test_a_superseded_rows_field_stays_a_column(tmp_path):
    rows = [{"unit_id": "a", "status": "unparsed", "parse_error": "no number"},
            {"unit_id": "a", "status": "ok", "correct": True}]
    df = to_frame(write(tmp_path / "r.jsonl", rows))
    assert "parse_error" in df.columns and df["parse_error"].isna().all()
    assert df["correct"].dtype == object        # as the whole file gives it


@pytest.mark.parametrize("rows", [[{"v": 1}, {"v": 2}],
                                  [{"unit_id": "a"}, [1, 2]]],
                         ids=["no unit_id", "not an object"])
def test_a_line_that_is_not_a_row_is_refused(tmp_path, rows):
    with pytest.raises(ValueError, match="is not a row"):
        latest_index(rows)
    with pytest.raises(ValueError, match="is not a row"):
        to_frame(write(tmp_path / "r.jsonl", rows))
    with pytest.raises(ValueError, match="is not a row"):
        rows_digest(write(tmp_path / "r.jsonl", rows))


def test_the_digest_ignores_the_order_of_distinct_units(tmp_path):
    rows = [{"unit_id": f"u{i}", "correct": i % 2, "text": "x" * i}
            for i in range(6)]
    a = rows_digest(write(tmp_path / "a.jsonl", rows))
    for seed in range(5):
        shuffled = rows[:]
        random.Random(seed).shuffle(shuffled)
        f = write(tmp_path / f"s{seed}.jsonl", shuffled)
        assert rows_digest(f) == a
        assert kept_lines(f) == kept_lines(tmp_path / "a.jsonl")


def test_the_digest_reads_which_row_of_a_unit_is_last(tmp_path):
    """A re-score supersedes a row: swapping the two rows of one unit
    changes the kept row, so the digest moves."""
    first, second = {"unit_id": "u", "v": 1}, {"unit_id": "u", "v": 2}
    assert (rows_digest(write(tmp_path / "a.jsonl", [first, second]))
            != rows_digest(write(tmp_path / "b.jsonl", [second, first])))
    # and a superseded row does not count
    assert (rows_digest(write(tmp_path / "c.jsonl", [first, second]))
            == rows_digest(write(tmp_path / "d.jsonl", [second])))


def test_kept_lines_are_the_kept_rows_in_canonical_form(tmp_path):
    rows = [{"unit_id": "b", "z": 1, "a": float("nan")},
            {"unit_id": "a", "v": 1}, {"unit_id": "a", "v": 2}]
    lines = kept_lines(write(tmp_path / "r.jsonl", rows))
    # keys sorted, lines sorted, a's superseded row gone, NaN kept
    assert lines == ['{"a":NaN,"unit_id":"b","z":1}', '{"unit_id":"a","v":2}']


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


def test_the_analysis_of_kept_lines_does_not_depend_on_the_write_order(
        tmp_path):
    """A float metric's within-cluster sums depend on the order they are
    taken in, so summarize on two orders of one sink differs in the last
    bit.  The analyse step reads `kept_lines` (steps._AnalyseStep), the
    rows in an order fixed by their content: its summary is the same bytes
    for every write order.  Seeded, so the first assertion (the test has
    something to catch) is deterministic."""
    from evalcore.evaluation.stats import summarize
    rng = random.Random(1)
    rows = [{"unit_id": f"u{i}", "cell": "a", "cluster": f"c{i % 40}",
             "v": rng.random() * 1e3 + 0.1} for i in range(120)]

    def summary(path):
        return summarize(to_frame(path), "v", ["cell"], n_boot=200
                         ).to_csv(index=False)

    raw, canon = set(), set()
    for seed in range(6):
        shuffled = rows[:]
        random.Random(seed).shuffle(shuffled)
        sink = write(tmp_path / f"s{seed}.jsonl", shuffled)
        raw.add(summary(sink))
        canonical = tmp_path / f"k{seed}.jsonl"
        canonical.write_text("".join(x + "\n" for x in kept_lines(sink)))
        canon.add(summary(canonical))
    assert len(raw) > 1
    assert len(canon) == 1

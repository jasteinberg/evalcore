"""The forced-choice law from sampled replies: the read that every model
allows, including those whose API returns no log probabilities."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any


def sampled_answer_law(replies: Sequence[str], answers: Sequence[str],
                       parse: Callable[[str], str | None]) -> dict[str, Any]:
    r"""The law over `answers` estimated from n sampled `replies` to one
    prompt, each parsed into an answer or None.  With c_a the replies
    parsed to a and m = sum_a c_a,

        counts[a] = c_a,   parsed_share = m / n,   law[a] = c_a / m,

    law None when m = 0.  parsed_share is the sampled counterpart of a
    forced read's answer_mass, and law of its answer_law; report it beside
    the law, as the mass is.

    What each estimates.  Replies sampled at temperature 1 with no top_p
    are draws from the model's distribution over replies, so c_a / n
    estimates the probability of a reply that `parse` maps to a.  The
    forced read (Request.answers) gives the probability of a reply that
    BEGINS with a's tokens.  The two agree only for a parser that reads
    the reply's first tokens: one that finds "4" in "The answer is 4"
    counts replies the forced read puts in its leakage.  At another
    temperature the samples are draws from another distribution and the
    two are not comparable.

    Uncertainty.  The replies are repeats of one prompt: one cluster.  The
    counts are multinomial given the prompt, so the standard error of
    law[a] is sqrt(law[a] (1 - law[a]) / m), and an interval over prompts
    goes through the cluster bootstrap with the prompt as the unit.

    `parse` must return an element of `answers` or None; anything else is
    an error, not a parse failure.  `answers` follows Request.answers: at
    least two distinct non-empty strings."""
    names = list(answers)
    if len(names) < 2 or len(set(names)) != len(names) \
            or not all(isinstance(a, str) and a for a in names):
        raise ValueError(f"answers must be at least two distinct non-empty "
                         f"strings, got {names!r}")
    if not replies:
        raise ValueError("no replies")
    counts = dict.fromkeys(names, 0)
    for r in replies:
        a = parse(r)
        if a is None:
            continue
        if a not in counts:
            raise ValueError(f"parse returned {a!r} for reply {r!r}, which is "
                             f"neither None nor one of {names!r}")
        counts[a] += 1
    m = sum(counts.values())
    return {"n": len(replies), "counts": [counts[a] for a in names],
            "n_parsed": m, "parsed_share": m / len(replies),
            "law": [counts[a] / m for a in names] if m else None}

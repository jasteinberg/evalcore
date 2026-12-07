"""Answers for a forced choice: `leading_space_forms` (each answer as the
class of its bare and space-led forms, for Request.answers) and
`sampled_answer_law` (the law from sampled replies: the read that every
model allows, including those whose API returns no log probabilities)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from ..core.backends.base import answer_forms, answers_problem


def leading_space_forms(answers: Sequence[str]) -> list[tuple[str, str]]:
    r"""Each answer as the class (a, " " + a): the reply "4" and the reply
    " 4" count as one answer.  Pass the result as Request.answers.

    Why.  The forced read gives P(the reply begins with a's tokens).  After
    the generation prompt some models begin "4" (Qwen, Llama 3) and others
    " 4" (Mistral's "▁4"); a base model continuing "Answer:" writes " 4".
    Read as "4" alone, one answer list measures the choice on some models
    and the formatting on others, and the space-led mass goes to the
    leakage.  The two forms begin with different tokens, so their events
    are disjoint and P(4) = P("4") + P(" 4") exactly (`answer_read`).  A
    parser that strips whitespace treats them as one answer in
    `sampled_answer_law` too.  Only whitespace is added: "four" or "4."
    would be a judgement of meaning.

    Refused: an answer that already begins with whitespace (its forms
    would not be the answer and its space-led variant)."""
    out = []
    for a in answers:
        if not isinstance(a, str) or not a or a[0].isspace():
            raise ValueError(f"leading_space_forms takes answers as non-empty "
                             f"strings with no leading whitespace, got {a!r}")
        out.append((a, " " + a))
    return out


def sampled_answer_law(replies: Sequence[str],
                       answers: Sequence[str | Sequence[str]],
                       parse: Callable[[str], str | None]) -> dict[str, Any]:
    r"""The law over `answers` estimated from n sampled `replies` to one
    prompt, each parsed into an answer or None.  An answer is a string or
    a class of forms, as in Request.answers; `parse` returns a form, and
    the reply counts for the answer whose class holds it.  With c_a the
    replies parsed to a and m = sum_a c_a,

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

    `parse` must return a form of `answers` or None; anything else is an
    error, not a parse failure.  `answers` is checked as Request.answers
    is (`answers_problem`)."""
    bad = answers_problem(answers)
    if bad is not None:
        raise ValueError(bad)
    classes = answer_forms(answers)
    owner = {f: k for k, c in enumerate(classes) for f in c}
    if not replies:
        raise ValueError("no replies")
    counts = [0] * len(classes)
    for r in replies:
        a = parse(r)
        if a is None:
            continue
        if a not in owner:
            raise ValueError(f"parse returned {a!r} for reply {r!r}, which is "
                             f"neither None nor a form of {list(answers)!r}")
        counts[owner[a]] += 1
    m = sum(counts)
    return {"n": len(replies), "counts": counts,
            "n_parsed": m, "parsed_share": m / len(replies),
            "law": [c / m for c in counts] if m else None}

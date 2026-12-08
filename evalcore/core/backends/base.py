"""Backends: the only part of the harness that knows how a model is called.

Contract.  A backend maps a list of `Request` to a list of `Response` of the
same length and order.  It may raise `Transient` (retry) or `Fatal` (do not).
It must NOT know about cells, items, clusters, or metrics.  Everything above
the backend layer is backend-agnostic, and that is what lets one core serve
both a rate-limited HTTP API and a local batched forward pass.

Batching is expressed by `complete_batch`.  The default maps `complete` over
the list.  An HTTP backend leaves that alone and gets its throughput from the
runner's thread pool.  A local HF backend overrides it and gets its
throughput from a real batched forward, with the runner at one worker.
"""

from __future__ import annotations

import math
import random
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..spec import digest


class Transient(RuntimeError):
    """A failure worth retrying: a rate limit, a timeout, a 5xx.
    `retry_after` is the delay the server asked for, in seconds, when it
    sent one.  The retry loop then waits at least that long instead of its
    own shorter backoff."""

    def __init__(self, msg: str = "", retry_after: float | None = None) -> None:
        super().__init__(msg)
        self.retry_after = retry_after


class Fatal(RuntimeError):
    """A failure that retrying will not fix: a bad request, an auth
    failure, a content filter."""


# Shapes that cross the backend boundary, named so signatures say what they
# carry.  A message is {"role", "content"} plus, for tool use, "tool_calls"
# or "tool_call_id"/"name"/"is_error".  A tool spec is {"name",
# "description", "parameters"}.  Provider JSON is whatever the API returns.
Message = Mapping[str, Any]
ToolSpec = Mapping[str, Any]
JSONDict = dict[str, Any]


@dataclass(frozen=True)
class Request:
    """One model call.  `target`, when set, asks for teacher-forced scoring
    of that continuation instead of a generation: the per-token log
    probability the model assigns to each target token given the prompt and
    the true prefix before it.  `input_ids` gives the prompt as token ids
    (for prompts built in token space, where text would not round-trip),
    and `candidates` asks for the next-token distribution restricted to a
    set of token ids.  These need a backend that reads logits
    (`supports_target`, i.e. `HFBackend`).  `answers` asks for the
    probability of each of a set of allowed replies: a forced-choice read,
    which needs `supports_answers` (HFBackend._answer_batch derives the
    read).  Each answer is a string, the text of the reply's first tokens
    and of any length in tokens (a leading space is part of it if wanted),
    or a class of such forms read as one answer ("4" and " 4":
    `leading_space_forms`, `answer_read`).

    `repeat` and `item_id` are the unit's repeat index and item, set by the
    runner, for a backend whose output depends on them (a sampled
    retriever, an agent whose tools read the unit: see Tool.uses_context).
    Neither is in `cache_key`: `request_key` adds the repeat itself, and the
    item through `Backend.key_context` only for a backend that reads it, so
    every other key is the same with or without these fields."""

    unit_id: str
    messages: Sequence[Mapping[str, Any]]
    params: Mapping[str, Any] = field(default_factory=dict)
    target: str | None = None
    tools: Sequence[Mapping[str, Any]] | None = None
    input_ids: Sequence[int] | None = None
    candidates: Sequence[int] | None = None
    answers: Sequence[str | Sequence[str]] | None = None
    repeat: int = 0
    item_id: str | None = None

    @property
    def cache_key(self) -> str:
        key: dict[str, Any] = {"m": [dict(x) for x in self.messages],
                               "p": dict(self.params)}
        if self.target is not None:      # absent, so existing keys still hold
            key["t"] = self.target
        if self.tools:
            key["tools"] = [dict(t) for t in self.tools]
        if self.input_ids is not None:
            key["ids"] = [int(i) for i in self.input_ids]
        if self.candidates is not None:
            key["cands"] = [int(i) for i in self.candidates]
        if self.answers is not None:
            if answers_problem(self.answers) is None:
                # a class of one form is keyed as the form: a plain string
                # and its one-form class have one key
                key["answers"] = [f[0] if len(f) == 1 else list(f)
                                  for f in answer_forms(self.answers)]
            else:
                # refused by every backend (an error row, never a call), so
                # the key only has to exist: planning keys every unit before
                # any refusal is read, and one bad unit must not stop a run
                key["answers"] = [str(a) for a in self.answers]
        return digest(key)


@dataclass
class Response:
    unit_id: str
    text: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    cached: bool = False

    @property
    def ok(self) -> bool:
        return self.error is None


# --- decode parameters ------------------------------------------------------
# Named explicitly because they change what the model emits, and therefore must
# be identical across any cells that will later be differenced.  A parameter a
# backend silently defaults is invisible in the run record and produces cells
# that look comparable and are not.
DECODE_KEYS = ("temperature", "top_p", "top_k", "max_tokens", "seed", "stop",
               "stop_sequences", "repetition_penalty")


def merge_params(default: Mapping[str, Any] | None,
                 params: Mapping[str, Any]) -> dict[str, Any]:
    """The request's params, with the backend's defaults for the keys the
    request does not set.  No other key is added."""
    return {**dict(default or {}), **dict(params)}


def decode_signature(params: Mapping[str, Any]) -> str:
    """Digest of the decode params (DECODE_KEYS) alone.  Equal digests show
    that a batch is homogeneous before it is run as one call."""
    return digest({k: params[k] for k in DECODE_KEYS if k in params})


def require(params: Mapping[str, Any], key: str, who: str) -> Any:
    """Fail loudly rather than substitute a provider-specific default.

    Anthropic requires max_tokens, OpenAI does not, and a local generate call
    has its own default length.  Left implicit, one spec run against three
    backends gets three different generation budgets and the comparison is
    meaningless."""
    if params.get(key) is None:
        raise Fatal(
            f"{who} requires '{key}': set it in the cell params or in the "
            f"backend's default_params. Refusing to substitute a default, "
            f"because a silent per-provider value makes cells incomparable.")
    return params[key]


def refuse_dropped(params: Mapping[str, Any], forwarded: Collection[str],
                   who: str) -> None:
    """Refuse a decode key that is set but would never reach the model.

    Such a key is in the cell params, so it moves the cell id and the cache
    key, while the request actually sent is identical: two cells that look
    different are the same cell, and a sweep over the key reads as a clean
    null result.  The key is refused rather than mapped to a guessed
    provider field: which fields a provider accepts is a fact to check
    against its current API reference.  The refusal names the key, so it
    can be added to the adapter once checked."""
    dropped = sorted(k for k in DECODE_KEYS
                     if params.get(k) is not None and k not in forwarded)
    if dropped:
        raise Fatal(
            f"{who} does not forward decode param(s) {dropped}: remove them "
            f"from the params sent to this backend, or teach the adapter to "
            f"send them.  Dropping them silently would make cells that "
            f"differ only in these keys identical requests.")


def unread_params(params: Mapping[str, Any], read: Collection[str]
                  ) -> list[str]:
    """The keys set in `params` (None counts as unset) outside `read`."""
    return sorted(k for k, v in params.items() if v is not None and k not in read)


def refuse_unread(params: Mapping[str, Any], read: Collection[str],
                  who: str) -> None:
    """Refuse any param the backend would not read (send, or compute with).

    `refuse_dropped` covers the decode keys, and this covers the rest.  Every
    key in the request params moves the cell id and the cache key, so a key
    nothing reads (a typo, a grid axis that belongs in the cell's tags, a
    provider field nobody mapped) makes cells that look different and are
    the same request.  None counts as unset, as in `refuse_dropped`."""
    refuse_dropped(params, read, who)
    unread = unread_params(params, read)
    if unread:
        raise Fatal(
            f"{who} does not use param(s) {unread}: it reads only "
            f"{sorted(read)}.  Remove them from the request params (a label "
            f"belongs in the cell's tags), or teach the backend to use them "
            f"once checked against the provider's API reference.")


class Backend:
    name = "base"
    # True only for backends that read logits and so can score a
    # Request.target by teacher forcing.  Anything else would ignore the
    # target and generate, and the row would look like a result.
    supports_target = False
    # True only for backends that can read the probability of each of
    # Request.answers (HFBackend).  Any other would generate a reply, and a
    # row without the read would look like one.
    supports_answers = False
    # how many top first tokens an answers read lists (HFBackend) or reads
    # from (HTTPBackend); None where the backend has no such setting
    answer_top_k: int | None = None
    # True only for backends whose adapter can send Request.tools and
    # return the model's calls in meta["tool_calls"].
    supports_tools = False

    def identity(self) -> dict[str, Any]:
        """Everything about this backend that can change a response without
        appearing in the request.  Part of the request key, so a sweep
        against another model, checkpoint or default budget can never be
        served this one's cache or resume onto its rows.

        Every backend must define it.  There is no default.  A default can
        only see what the base class knows (a name, `default_params`), so
        two configurations of a backend set in `__init__` (a model path, a
        revision, a temperature held as an attribute) would share keys.
        Return a JSON-serialisable dict of what determines the outputs.
        Leave out what does not (a timeout, an API key), or every change to
        it costs a full re-run.  Built-in backends start
        from `_base_identity()`."""
        raise TypeError(
            f"{type(self).__name__} must define identity(): return a "
            f"JSON-serialisable dict of what determines its outputs (model "
            f"path, revision, settings). It keys the cache and resume, so "
            f"without it two configurations would share results.")

    def _answer_identity(self) -> dict[str, Any]:
        """answer_top_k when set, since it changes what an answers read
        returns, and nothing when unset, so it adds no key then."""
        return ({"answer_top_k": self.answer_top_k}
                if self.answer_top_k is not None else {})

    def _base_identity(self) -> dict[str, Any]:
        """Name and merged-in default params: the part every backend has."""
        return {"backend": self.name,
                "default_params": dict(getattr(self, "default_params", {})
                                       or {})}

    def key_context(self, req: Request) -> dict[str, Any] | None:
        """The parts of the unit, beyond the request itself, that change this
        backend's response, or None.  `request_key` adds it to the key when
        it is not None, so a backend that returns None (every backend but an
        agent with context tools) keeps exactly the keys it had."""
        return None

    def refusal(self, req: Request) -> str | None:
        """Why this backend cannot serve `req` at all, or None.

        Checked before any call: by the runner for every request (a refusal
        becomes an error row, never a call), and by Experiment on every
        request at construction, so a task the backend cannot serve, even in
        part, fails before any spend.  A backend with requirements of its own
        extends this and calls super()."""
        name = type(self).__name__
        if req.tools and not self.supports_tools:
            return (f"{name} cannot send tools (supports_tools is False). "
                    f"Wrap a tool-capable backend in AgentBackend")
        if req.answers is not None:
            bad = _answers_refusal(req)
            if bad is not None:
                return bad
            if not self.supports_answers:
                return (f"{name} cannot read the probability of answers "
                        f"(supports_answers is False). Use a backend that "
                        f"reads logits, such as HFBackend")
        logit_only = [f for f, v in (("target", req.target),
                                     ("input_ids", req.input_ids),
                                     ("candidates", req.candidates))
                      if v is not None]
        if logit_only and not self.supports_target:
            return (f"{name} cannot teacher-force or score "
                    f"{', '.join(logit_only)} (supports_target is False). Use "
                    f"a backend that reads logits, such as HFBackend")
        return None

    def complete(self, req: Request) -> Response:
        raise NotImplementedError

    def complete_batch(self, reqs: Sequence[Request]) -> list[Response]:
        return [self.complete(r) for r in reqs]

    def close(self) -> None:
        pass


def answer_read(form_logp: Sequence[float | None],
                forms: Sequence[tuple[str, ...]]) -> dict[str, Any]:
    r"""The forced-choice read from log P(f) of each form f, in the order of
    the flattened `forms` (`answer_forms`): None for a form the backend
    could not read, never imputed.

    An answer a is a class of forms (one, or several such as "4" and
    " 4").  The events "the reply begins with f" are disjoint for distinct
    forms: on HFBackend each form is a token sequence and none is a proper
    prefix of another (`_answer_ids` refuses that), and on HTTPBackend
    each form is read only as one listed first token, matched exactly, so
    distinct forms are distinct tokens.  So

        log P(a) = log sum_{f in a} P(f),

    a log-sum-exp, None when any form of a is unread.  With every class of
    one form this is the identity and the meta is the read of the answers
    alone.  With some class of several, the meta adds `answer_forms` (the
    flat forms), `answer_class` (the answer each belongs to) and
    `answer_form_logp`.  Then, over the answers:

        answer_mass = sum_a P(a),   answer_leakage = 1 - answer_mass,
        answer_law[a] = P(a) / answer_mass,

    computed as a log-sum-exp in float64.  With every answer read,
    answer_complete is True.  With some unread it is False, answer_mass is
    the sum over the answers read (a lower bound on the mass, so
    answer_leakage is an upper bound), and answer_law is None: a law
    renormalised over the answers read is not the law over the answers.
    Raises Fatal when every answer was read and each has probability 0,
    where the law is undefined."""
    sizes = [len(f) for f in forms]
    if sum(sizes) != len(form_logp):
        raise ValueError(f"{len(form_logp)} log probabilities for "
                         f"{sum(sizes)} forms")
    logp: list[float | None] = []
    start = 0
    for n in sizes:
        part = form_logp[start:start + n]
        start += n
        logp.append(None if any(v is None for v in part)
                    else _logsumexp([float(v) for v in part if v is not None]))
    extra: dict[str, Any] = {}
    if any(n > 1 for n in sizes):
        extra = {"answer_forms": flat_forms(forms),
                 "answer_class": [k for k, n in enumerate(sizes)
                                  for _ in range(n)],
                 "answer_form_logp": list(form_logp)}
    return {**_class_read(logp), **extra}


def _logsumexp(v: Sequence[float]) -> float:
    top = max(v)
    if top == -math.inf:
        return -math.inf
    return top + math.log(math.fsum(math.exp(x - top) for x in v))


def _class_read(logp: Sequence[float | None]) -> dict[str, Any]:
    """`answer_read` over the answers, each log P(a) given or None."""
    read = [v for v in logp if v is not None]
    complete = len(read) == len(logp)
    top = max(read, default=-math.inf)
    if top == -math.inf:
        if complete:
            raise Fatal("every answer has probability 0")
        return {"answer_logp": list(logp), "answer_mass": 0.0,
                "answer_leakage": 1.0, "answer_law": None,
                "answer_complete": False}
    w = [math.exp(v - top) for v in read]
    z = math.fsum(w)
    mass = math.exp(top) * z
    return {"answer_logp": list(logp), "answer_mass": mass,
            "answer_leakage": 1.0 - mass,
            "answer_law": [x / z for x in w] if complete else None,
            "answer_complete": complete}


def answers_problem(answers: Any) -> str | None:
    """Why `answers` is not a set of allowed answers, or None.  Each answer
    is a non-empty string or a class of them (a list or tuple of forms
    that count as one answer, "4" and " 4").  Refused: a string (which
    would be read as its characters, "AB" as "A" and "B"), fewer than two
    answers, an empty class, a form that is not a non-empty string, and a
    form repeated anywhere.  The one check, for Request.answers and for
    `sampled_answer_law`."""
    if isinstance(answers, (str, bytes)):
        return (f"answers must be a sequence of strings, got the string "
                f"{answers!r}, which would be read as its characters")
    names = list(answers)
    if len(names) < 2:
        return f"answers has {len(names)} entries: a choice needs at least two"
    forms: list[Any] = []
    for a in names:
        if isinstance(a, (list, tuple)):
            if not a:
                return f"an answer is an empty class of forms: {names!r}"
            forms.extend(a)
        else:
            forms.append(a)
    if not all(isinstance(f, str) and f for f in forms):
        return (f"every answer must be a non-empty string or a list of them, "
                f"got {names!r}")
    if len(set(forms)) != len(forms):
        return f"answers contain repeats: {names!r}"
    return None


def open_prefix(messages: Sequence[Message]) -> bool:
    """Whether `messages` end in an assistant message with text and no tool
    calls: an answer prefix, which a backend that renders it open
    continues instead of answering after it."""
    if not messages:
        return False
    last = messages[-1]
    return (last.get("role") == "assistant" and not last.get("tool_calls")
            and isinstance(last.get("content"), str))


OPEN_PREFIX_CHECKS = ("all", "answers")


def valid_open_prefix_check(value: str) -> str:
    """Validate a backend's `open_prefix_check`: the requests on which an
    open prefix that ends in whitespace or is empty is refused
    (`open_prefix_problem`).  "all": every request.  "answers": answers
    reads only, so plain generation may continue such a prefix, rendered
    as each chat template renders it."""
    if value not in OPEN_PREFIX_CHECKS:
        raise ValueError(f"open_prefix_check must be one of "
                         f"{OPEN_PREFIX_CHECKS}, got {value!r}")
    return value


def checked_open_prefix_problem(req: Request, check: str) -> str | None:
    """`open_prefix_problem` of `req`'s messages on the requests `check`
    covers (`valid_open_prefix_check`), else None."""
    if check == "answers" and req.answers is None:
        return None
    return open_prefix_problem(req.messages)


def open_prefix_problem(messages: Sequence[Message]) -> str | None:
    """Why an open answer prefix cannot be rendered alike everywhere, or
    None: it ends in whitespace, which some chat templates keep (Qwen2.5,
    Qwen3) and others strip (Llama 3, Mistral, Gemma 3), so "Answer: "
    would be read differently by family; or it is empty, which renders the
    assistant header without the separator the generation prompt writes
    on some templates (Llama 3.1 drops its "\n\n").  The space between
    prefix and answer belongs to the answer's forms
    (`leading_space_forms`), and a request with nothing to prefix ends in
    the user turn."""
    if not open_prefix(messages):
        return None
    text = str(messages[-1]["content"])
    if not text:
        return ("the answer prefix is empty, which some chat templates "
                "render without the separator of their generation prompt: "
                "end the messages at the user turn instead")
    if text != text.rstrip():
        return (f"the answer prefix {text!r} ends in whitespace, which some "
                f"chat templates keep and others strip: end the prefix "
                f"without it and put the space in the answers "
                f"(leading_space_forms)")
    return None


def bos_problem(ids: Sequence[int], bos: int | None, adds_bos: bool
                ) -> str | None:
    """Why a templated prompt's BOS is wrong, or None.  `bos` is the BOS
    token id (None when there is none or it is unknown) and `adds_bos`
    whether the tokenizer adds it to plain text.  Refused: two BOS tokens
    at the start, and no BOS where the tokenizer adds one (the model was
    trained with it)."""
    if bos is None:
        return None
    if list(ids[:2]) == [bos, bos]:
        return "the rendered prompt begins with two BOS tokens"
    if adds_bos and list(ids[:1]) != [bos]:
        return ("the chat template writes no BOS, which the tokenizer adds "
                "to plain text: the model would read a prompt without the "
                "BOS it was trained with")
    return None


def proper_prefix_problem(names: Sequence[str],
                          seqs: Sequence[Sequence[int]]) -> str | None:
    """Why the forms `names`, with token ids `seqs`, cannot be read
    together, or None: one form's ids are a proper prefix of another's, so
    P(the reply begins with the shorter) would include the longer
    (stopping is not read)."""
    for i, s in enumerate(seqs):
        for j, u in enumerate(seqs):
            if i != j and len(s) < len(u) and list(u[:len(s)]) == list(s):
                return (f"answer {names[i]!r} {list(s)} is a proper prefix of "
                        f"answer {names[j]!r} {list(u)}: P({names[i]!r}) would "
                        f"include P({names[j]!r})")
    return None


def answer_forms(answers: Sequence[str | Sequence[str]]
                 ) -> list[tuple[str, ...]]:
    """Each answer as its class of forms: a string is a class of one.
    Assumes `answers_problem(answers)` is None."""
    return [(a,) if isinstance(a, str) else tuple(a) for a in answers]


def flat_forms(classes: Sequence[tuple[str, ...]]) -> list[str]:
    """Every form of `classes` (`answer_forms`), class by class: the order
    in which a backend reads the forms and `answer_read` takes their log
    probabilities."""
    return [f for c in classes for f in c]


def _answers_refusal(req: Request) -> str | None:
    """Why `req.answers` is not a forced choice on any backend, or None:
    combined with `target` or `candidates` (each asks for another read of
    the same position), or not a set of allowed answers (`answers_problem`)."""
    other = [f for f, v in (("target", req.target),
                            ("candidates", req.candidates)) if v is not None]
    if other:
        return f"answers cannot be combined with {', '.join(other)}"
    return answers_problem(req.answers)


def positive_int(name: str, value: Any) -> None:
    """Refuse `value` unless it is an int >= 1 (a bool is not)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an int >= 1, got {value!r}")


def checkpoint(model: Any) -> dict[str, Any]:
    """A local model's checkpoint: its path or hub id, and the snapshot
    loaded (a hub id keeps one name_or_path at every revision)."""
    return {"model": getattr(model, "name_or_path", None),
            "commit": getattr(getattr(model, "config", None), "_commit_hash",
                              None)}


def weight_dtypes(model: Any) -> str:
    """The dtypes of a local model's parameters, sorted and comma-joined
    ("torch.bfloat16", or several for a partly quantised model).  The
    dtype changes the outputs (bfloat16 keeps 8 mantissa bits to
    float32's 24), so it is part of an identity.  Every parameter counts:
    `model.dtype` names one, and a mixed-precision model would share
    cache entries with its full-precision twin.  A model without
    parameters is refused rather than given an identity that would let
    two precisions share entries."""
    dts = sorted({str(p.dtype) for p in model.parameters()}) if hasattr(
        model, "parameters") else []
    if not dts:
        raise ValueError(f"cannot tell the dtype of {type(model).__name__}: "
                         f"it has no parameters")
    return ",".join(dts)


def qualified_name(fn: Any) -> str:
    """`module.qualname` of a function or callable object, the identity of
    a backend or probe defined by one.  Editing the body keeps the name, so
    a changed function must be renamed (or versioned) to re-key."""
    return (f"{getattr(fn, '__module__', '?')}."
            f"{getattr(fn, '__qualname__', type(fn).__qualname__)}")


def filled(out: Sequence[Response | None]) -> list[Response]:
    """A response list built slot by slot, checked complete: every request
    has its response.  A missing one is a harness bug, reported by position
    rather than surfacing later as a mis-joined row."""
    missing = [i for i, r in enumerate(out) if r is None]
    if missing:
        raise AssertionError(f"internal: no response for request(s) {missing}")
    return [r for r in out if r is not None]


def request_key(req: Request, repeat: int, backend: Backend) -> str:
    r"""Content address of one model call as actually made.

        request_key = digest(request.cache_key, backend.identity(), repeat)

    `request.cache_key` covers the messages and params.  `identity()` covers
    what the backend merges in (a `model` or `max_tokens` set as a default
    is otherwise invisible).  The repeat index makes repeats distinct samples
    rather than one sample read back k times from the cache, which at
    temperature > 0 would set the within-cluster variance of repeats to 0
    and with it every rho, DEFF and n_eff computed from them.

    The cache is keyed on it, and every row records it, so resume can tell
    a finished unit from one whose prompt, item, backend defaults or repeat
    changed since its row was written.  `req.repeat`, when set (the runner
    sets it), must be this `repeat`: two disagreeing sources are refused."""
    if req.repeat not in (0, repeat):
        raise ValueError(f"request {req.unit_id} carries repeat={req.repeat} "
                         f"but is keyed with repeat={repeat}")
    key: dict[str, Any] = {"request": req.cache_key,
                           "backend": backend.identity(), "repeat": repeat}
    ctx = backend.key_context(req)
    if ctx is not None:                  # absent, so existing keys still hold
        key["context"] = ctx
    return digest(key)


def with_retries(fn: Callable[[Request], Response], req: Request,
                 attempts: int = 5, base: float = 1.0, cap: float = 30.0,
                 seed: int | None = None,
                 on_retry: Callable[..., None] | None = None) -> Response:
    """Exponential backoff with full jitter: sleep ~ U(0, min(cap, base 2^k)).

    Full jitter rather than fixed backoff because every worker hits the same
    429 at the same instant.  Deterministic sleeps re-synchronise the
    thundering herd on every retry, while U(0, .) spreads the retries uniformly
    over the window and is what actually drains a rate-limit queue."""
    return _retrying(lambda: fn(req),
                     lambda e: Response(req.unit_id, error=e),
                     seed if seed is not None else req.unit_id,
                     attempts, base, cap, on_retry)


def batch_with_retries(fn: Callable[[Sequence[Request]], list[Response]],
                       reqs: Sequence[Request], attempts: int = 5,
                       base: float = 1.0, cap: float = 30.0,
                       seed: int | None = None,
                       on_retry: Callable[..., None] | None = None
                       ) -> list[Response]:
    """`with_retries` for a whole batch: one policy for both paths.

    A batch is retried as a unit, since one generate() call or one batched
    request is what failed.  A terminal failure becomes one error row per
    request, with the same error prefixes as the single-request path.  It
    is never an exception out of the runner, which would turn a single 429
    into a dead sweep."""
    return _retrying(lambda: fn(reqs),
                     lambda e: [Response(r.unit_id, error=e) for r in reqs],
                     seed if seed is not None else
                     (reqs[0].unit_id if reqs else 0),
                     attempts, base, cap, on_retry)


# Longest server-requested wait honoured between attempts.  A server asking
# for longer (a daily quota) is not going to clear within a run.  Waiting
# would only hang the sweep, so the unit fails now, saying so.
MAX_SERVER_WAIT = 300.0


def _retrying(call: Callable[[], Any], fail: Callable[[str], Any],
              seed: Any, attempts: int, base: float, cap: float,
              on_retry: Callable[..., None] | None = None) -> Any:
    """`on_retry(attempt, wait_s, reason, server_wait_s)` is called before
    each sleep, so a retry leaves a record (the run's event log)."""
    rng = random.Random(seed)
    last = ""
    for k in range(attempts):
        try:
            return call()
        except Fatal as exc:
            return fail(f"fatal: {exc}")
        except Transient as exc:
            last = str(exc)
            if k == attempts - 1:
                break
            wait = rng.uniform(0, min(cap, base * 2 ** k))
            if exc.retry_after is not None:
                if exc.retry_after > MAX_SERVER_WAIT:
                    return fail(f"transient: server asks to wait "
                                f"{exc.retry_after:.0f}s (> {MAX_SERVER_WAIT:.0f}s"
                                f" cap): {last}")
                # at least what was asked, plus jitter so workers that hit
                # the same limit do not all return in the same instant
                wait = exc.retry_after + wait
            if on_retry is not None:
                on_retry(k + 1, wait, last, exc.retry_after)
            time.sleep(wait)
        except Exception as exc:  # noqa: BLE001 - an unknown failure is a row, not a crash
            return fail(f"{type(exc).__name__}: {exc}")
    return fail(f"transient x{attempts}: {last}")

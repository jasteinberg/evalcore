"""Local HuggingFace models: batched generation, forward passes, and
teacher-forced scoring of a target continuation."""

from __future__ import annotations

import inspect
import math
import re
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, TypeVar, cast

from ..hooks import check_counts, hooked
from ..spec import digest

if TYPE_CHECKING:
    import torch
    from transformers import DynamicCache, PreTrainedTokenizerBase

from .base import (
    DECODE_KEYS,
    Backend,
    Fatal,
    Request,
    Response,
    answer_forms,
    answer_read,
    bos_problem,
    checked_open_prefix_problem,
    checkpoint,
    decode_signature,
    filled,
    flat_forms,
    merge_params,
    open_prefix,
    positive_int,
    proper_prefix_problem,
    refuse_dropped,
    require,
    unread_params,
    valid_open_prefix_check,
    weight_dtypes,
)
from .probe import FunctionProbe, Probe

CHOICE_LENGTHS = 8
"""The most distinct prompt lengths in one candidates forward
(HFBackend._choice_batch)."""

_Row = TypeVar("_Row", bound=tuple)


def _length_groups(rows: Sequence[_Row]) -> list[list[_Row]]:
    """`rows` (whose element 1 is the prompt ids) in groups of at most
    CHOICE_LENGTHS distinct prompt lengths: the lengths sorted and cut into
    runs of adjacent lengths, so a group's padding is the spread of its own
    lengths.  Rows of one length stay in one group, in their order."""
    by_len: dict[int, list[_Row]] = {}
    for r in rows:
        by_len.setdefault(len(r[1]), []).append(r)
    lengths = sorted(by_len)
    return [[r for n in lengths[j:j + CHOICE_LENGTHS] for r in by_len[n]]
            for j in range(0, len(lengths), CHOICE_LENGTHS)]


class FormRefused(Fatal):
    """One answer form refused by a check of that form alone
    (`HFBackend._form_ids`)."""


class HFBackend(Backend):
    """Local HuggingFace forward passes, genuinely batched.

    `probe` (core/backends/probe.py) captures from inside each forward
    pass: its `collect(out, enc, reqs)` receives the raw model output, the
    tokenizer encoding and the requests, and returns one dict per request
    (`FunctionProbe(fn)` makes one from a plain function).  The layout of
    `enc` differs by path and under prefix reuse, and `_probing` documents
    it key by key.  Exactly one dict per request, or the batch fails with an
    error naming the probe.

    Everything model-specific (per-head attention shares over item spans,
    next-token distributions restricted to the in-context value set) lives
    in the probe, so the core never grows a dependency on torch.

    `prefix_cache=True` keeps the key/value caches of up to `prefix_slots`
    recent prompts and reuses the one sharing the longest token-id prefix
    with the next prompt, so a call costs O(new tokens) rather than
    O(prompt).  A sequential run whose prompt k contains prompts 1..k-1
    then costs O(n) prompt tokens in total instead of O(n^2).  Matching is
    on token ids, never on strings, because a shared string prefix need not
    tokenize to a shared id prefix at a BPE boundary.

    What a slot holds.  For a prompt x_0..x_{T-1} a slot stores the cache
    of x_0..x_{T-2} only: everything after the call is cropped back to
    T - 1 positions.  The read position is the last prompt token T - 1,
    and a probe may patch activations there (and at generated tokens).
    Under the causal mask a patch at position t changes the keys and
    values at t and later only, so the keys and values at positions
    < T - 1 are those of the unpatched model, whatever the probe did.
    Hence a stored prefix never contains a patched position or a generated
    token, and every call computes at least its last prompt token fresh: a
    prompt identical to a stored one reuses T - 1 positions.

    Which slot.  A call reuses the slot whose ids share the longest common
    prefix n with its prompt (on a tie, the most recently used one), and
    n = 0 means a full pass.  The new prompt's cache goes into the slot it
    extends when it extends one completely (that slot is superseded: any
    prompt matching it matches the new one at least as far), else into an
    empty slot, else over the least recently used.
    When the source slot is kept, its cache is copied before use, because
    a forward appends to a cache in place.  Each row's meta records
    `n_prefix_reused` (0 = full pass) and `prefix_slot` (the slot index
    0..K-1 it reused, None for a full pass).

    Memory.  A cache holds, per token, 2 (K and V) x n_layers x n_kv_heads
    x head_dim values: 2 x 36 x 2 x 128 x 2 bytes ~ 37 KB in bf16 for a
    36-layer model with 2 KV heads of dim 128.  The slots hold at most
    K x T_max tokens, plus one transient copy of up to T_max during a call
    that reuses a slot it keeps: (K + 1) x T_max x 37 KB, about 0.6 GB at
    K = 4 and T_max = 3000 for that model.

    Numbers under reuse depend on call history.  A reused and a full pass
    differ at rounding level (the attention and matmul sums run over a
    different split of the sequence), and which split point n a call gets
    depends on which prompts came before and on K.  That is why the flag
    and K enter `identity()`, and why `n_prefix_reused` in meta records the
    split of every row.  Two cases are refused rather than worked around:
    batch size > 1, and `target` requests (teacher forcing does not reuse
    prefixes).

    Sampling.  At temperature T > 0 each row draws from its own generator,
    never from torch's global one, so a row's sample is the same alone, in
    any batch, in any order and in any shard.  generate() runs greedy
    (do_sample=False) over the scores

        s_v = z_v / T + g_v,    g_v = -log(E_v),   E_v ~ Exp(1) iid,

    where z are the logits after generate()'s own processors (the
    repetition penalty).  -log E is a standard Gumbel variable, and for
    Gumbel noise P(argmax_v s_v = k) = exp(z_k/T) / sum_v exp(z_v/T)
    (the Gumbel-max theorem), so the argmax is an exact draw from
    softmax(z/T).  Each step draws one vector of V values per row from that
    row's generator, so row r's t-th draw does not depend on the other rows
    in its batch.  The generator is seeded by `sample_seed(req)`, a digest
    of the request (messages and params) and its repeat index: two requests
    with one request key draw the same sample, and repeats draw different
    ones.  A row's text can still move between batch shapes at the
    rounding level, as a greedy row's can, when two noised scores tie to
    within float error.

    With do_sample=False, generate() applies none of its sampling warpers,
    so a checkpoint's own top_k / top_p / min_p (Qwen2.5-Instruct ships
    top_k 20, top_p 0.8 in generation_config) never reach a sampled row:
    the distribution is softmax(z/T), as the request's params say.  Sampled
    rows made before this scheme drew from the global generator under those
    warpers.  `key_context` therefore marks a sampled request's key
    ({"sampler": "row-gumbel"}), so an old sampled row is a cache miss and
    is redrawn.  Greedy and scoring keys are unchanged."""

    name = "hf"
    supports_target = True
    supports_answers = True
    # the decode params `_run_batch` passes to generate(), kept in step with it
    GENERATE_KEYS = frozenset({"max_tokens", "temperature",
                               "repetition_penalty"})

    # model and tokenizer are None only in tests that stub the forward path
    def __init__(self, model: torch.nn.Module,
                 tokenizer: PreTrainedTokenizerBase,
                 device: Any = None,
                 output_attentions: bool = False, generate: bool = False,
                 default_params: Mapping[str, Any] | None = None,
                 probe: Probe | None = None,
                 prefix_cache: bool = False,
                 prefix_slots: int | None = None,
                 answer_top_k: int | None = None,
                 chat_template_kwargs: Mapping[str, Any] | None = None,
                 open_prefix_check: str = "all"
                 ) -> None:
        if prefix_cache and prefix_slots is None:
            raise ValueError(
                "prefix_cache=True needs prefix_slots (how many prompts' "
                "caches to keep): it decides which split point a call gets, "
                "so it has no default")
        if not prefix_cache and prefix_slots is not None:
            raise ValueError("prefix_slots is set but prefix_cache is off")
        if prefix_slots is not None:
            positive_int("prefix_slots", prefix_slots)
        if answer_top_k is not None:
            positive_int("answer_top_k", answer_top_k)
        self.open_prefix_check = valid_open_prefix_check(open_prefix_check)
        # how many of the most probable first reply tokens an answers read
        # lists in meta["answer_top"] (None: not listed)
        self.answer_top_k = answer_top_k
        self.model, self.tok = model, tokenizer
        self.probe, self.device = probe, device
        self.output_attentions, self.generate = output_attentions, generate
        self.default_params = dict(default_params or {})
        self.prefix_cache, self.prefix_slots = prefix_cache, prefix_slots
        self.chat_template_kwargs = dict(chat_template_kwargs or {})
        # per slot: (the cached token ids, their KV cache), or None if empty,
        # and the tick at which it was last used, for LRU eviction
        self._slots: list[tuple[list[int], DynamicCache] | None] = \
            [None] * (prefix_slots or 0)
        self._last_used: list[int] = [0] * (prefix_slots or 0)
        self._tick = 0
        self._prefix_lock = threading.Lock()
        self._prepare_tokenizer()
        # whether the tokenizer begins plain text with a BOS, read once by
        # the first templated prompt (`_prompt_refusal`)
        self._adds_bos: bool | None = None
        self._check_template()

    def identity(self) -> dict[str, Any]:
        # The checkpoint is named by its path AND the snapshot loaded: a hub
        # id keeps the same name_or_path at every revision (Pythia's step
        # axis), and only config._commit_hash tells them apart.  The probe
        # is named by its own identity, since what it captures is cached
        # alongside the text.
        return {**self._base_identity(), **checkpoint(self.model),
                # the same weights in bf16 and fp32 give different logits,
                # and a chat template decides the prompt the model reads,
                # but neither shows in the request
                "dtype": self._dtypes(),
                "chat_template": (digest(self.tok.chat_template)
                                  if self._templated() else None),
                "generate": self.generate,
                "output_attentions": self.output_attentions,
                "probe": None if self.probe is None else self.probe.identity(),
                # present only when the flag is on, so it adds no key when
                # off.  K comes with it, since K moves the split points
                **({"prefix_cache": True, "prefix_slots": self.prefix_slots}
                   if self.prefix_cache else {}),
                **self._answer_identity(),
                # the template's variables decide the prompt as its text
                # does; present only when set
                **({"chat_template_kwargs": self.chat_template_kwargs}
                   if self.chat_template_kwargs else {})}

    def refusal(self, req: Request) -> str | None:
        bad = (self._prompt_refusal(req) if req.input_ids is None else None) \
            or self._answers_setting_refusal(req)
        if bad is not None:
            return bad
        if self.prefix_cache and req.target is not None:
            return ("HFBackend(prefix_cache=True) does not teacher-force "
                    "targets. Score them with a backend without prefix_cache")
        if self.probe is None:
            # without a probe, no param outside DECODE_KEYS is read
            # (complete_batch checks those per path), so any other key (a
            # label such as the model's name, a typo) would move the cell
            # id while the forward pass stays the same.  A probe receives the
            # requests and may read such a key itself, so it is allowed then.
            unread = unread_params(merge_params(self.default_params,
                                                req.params), DECODE_KEYS)
            if unread:
                return (f"HFBackend without a probe reads no param {unread}: "
                        f"it uses only {sorted(DECODE_KEYS)}.  A label (the "
                        f"model's name, a condition) belongs in the cell's tags")
        return super().refusal(req)

    def _prepare_tokenizer(self) -> None:
        """Pin the two tokenizer settings this backend's index arithmetic assumes.

        Generated text is sliced off as `gen[:, prompt_len:]` and the forward path
        reads the final column, both of which are correct only when padding is on
        the LEFT.  Under right padding they return pad columns and shifted spans
        with no error raised.  Many instruct tokenizers also ship `pad_token=None`
        (Llama, Mistral), which silently changes what the truncation check below
        measures.  Falling back to eos is safe because pad columns are masked out
        of attention.  A None tokenizer is left alone: the batching logic is
        tested with a stub that never reaches the encode path.
        """
        if self.tok is None:
            return
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        if self.tok.pad_token_id is None:
            raise ValueError("tokenizer has neither pad_token nor eos_token")

    def _answers_setting_refusal(self, req: Request) -> str | None:
        """Why this backend's settings cannot read `req.answers`, or None."""
        if req.answers is None:
            return None
        if req.input_ids is not None:
            return ("HFBackend reads answers tokenised jointly with the "
                    "rendered prompt and checked at the join, as a target "
                    "is, which input_ids cannot be. Give the prompt as "
                    "messages")
        if self.prefix_cache:
            return ("HFBackend(prefix_cache=True) does not read answers: "
                    "the read can take several forward rows per request, "
                    "and prefix reuse feeds one. Read answers with a "
                    "backend without prefix_cache")
        return None

    # apply_chat_template arguments the backend sets itself
    _RESERVED_TEMPLATE_KEYS = frozenset({
        "conversation", "messages", "tokenize", "add_generation_prompt",
        "continue_final_message", "return_tensors", "return_dict"})

    def _check_template(self) -> None:
        """Refuse, at construction, a chat template setting that would make
        the prompt differ from what the request key says.

        `chat_template_kwargs` are passed to the template as variables
        (Qwen3's enable_thinking, Llama's date_string).  A name the template
        never reads is ignored by Jinja without an error, so a misspelt one
        would leave the default in force: each name must occur in the
        template's source.

        A template that calls strftime_now writes the day of the run into
        the prompt (Llama 3.2: "Today Date: 07 Dec 2026"), while the request
        key holds the messages only.  A run on another day would read
        another prompt and still be served this day's cache.  Such a
        template is refused unless the date it writes is pinned: each format
        it passes to strftime_now is applied to today's date, and two probe
        prompts (a user message, and a system and a user message, where the
        template accepts a system message) must not contain the result
        except inside a value of chat_template_kwargs (a date pinned to
        today is pinned).  A template that writes the date only on some
        other branch (with tools, say) is not caught."""
        if self.tok is None:
            return
        if not self._templated():
            if self.chat_template_kwargs:
                raise ValueError("chat_template_kwargs is set but the "
                                 "tokenizer has no chat template")
            return
        src = str(self.tok.chat_template)
        reserved = sorted(set(self.chat_template_kwargs)
                          & self._RESERVED_TEMPLATE_KEYS)
        if reserved:
            raise ValueError(f"chat_template_kwargs sets {reserved}, which "
                             f"HFBackend sets itself")
        unread = sorted(k for k in self.chat_template_kwargs
                        if not re.search(rf"\b{re.escape(k)}\b", src))
        if unread:
            raise ValueError(f"chat_template_kwargs {unread} do not occur in "
                             f"the chat template, which would ignore them")
        if "strftime_now" not in src:
            return
        import datetime

        from jinja2 import TemplateError
        fmts = re.findall(r"strftime_now\(\s*[\"']([^\"']+)[\"']\s*\)", src)
        today = [datetime.datetime.now().strftime(f) for f in fmts]
        pinned = " ".join(str(v) for v in self.chat_template_kwargs.values())
        user = {"role": "user", "content": "x"}
        probes = [self._render(Request("template-check", [user]))]
        try:
            probes.append(self._render(Request("template-check", [
                {"role": "system", "content": "s"}, user])))
        except TemplateError:
            pass                    # no system role: the user probe stands
        dated = [d for d in today if d not in pinned
                 and any(d in probe for probe in probes)]
        if dated or not fmts:
            raise ValueError(
                f"the chat template writes today's date into the prompt "
                f"(strftime_now{': ' + repr(dated[0]) if dated else ''}), "
                f"which the request key does not hold, so a run on another "
                f"day would read another prompt from the same cache.  Pin "
                f"it through chat_template_kwargs, as the template reads it "
                f"(Llama 3.2: {{'date_string': '26 Jul 2024'}})")

    def _prompt_refusal(self, req: Request) -> str | None:
        """Why the rendered prompt of `req` cannot be fed, or None.

        A chat template that rejects the messages (Gemma 2's "System role
        not supported", Mistral's alternating user/assistant roles) raises
        a Jinja TemplateError: that is a refusal before any call, never a
        rewritten conversation.  And the BOS: where the tokenizer adds a
        BOS to plain text, a templated prompt must begin with exactly one,
        since `_encode` adds none to templated text and the model was
        trained with one."""
        if not self._templated():
            return None
        from jinja2 import TemplateError
        prefix = self._open_prefix(req)
        problem = (checked_open_prefix_problem(req, self.open_prefix_check)
                   if prefix else None)
        if problem is not None:
            return problem
        try:
            ids = self._prompt(req)[1]
        except TemplateError as exc:
            return f"the chat template refuses these messages: {exc}"
        except ValueError as exc:
            if not prefix:
                raise
            # transformers cannot find the prefix in the rendered text: the
            # template rewrote it (Qwen3 removes a <think> block)
            return f"the chat template does not keep the answer prefix: {exc}"
        return self._bos_refusal(ids)

    def _bos_refusal(self, ids: Sequence[int]) -> str | None:
        """Why a templated prompt's BOS is wrong, or None
        (`_prompt_refusal`)."""
        bos = self.tok.bos_token_id
        if bos is None:
            return None
        if self._adds_bos is None:
            self._adds_bos = list(self.tok("x", add_special_tokens=True)
                                  ["input_ids"])[:1] == [bos]
        return bos_problem(ids, bos, self._adds_bos)

    def complete(self, req: Request) -> Response:
        """A single request is a batch of one.  `execute` calls this whenever
        batch_size == 1.  Without this override the base class would raise
        NotImplementedError and every unit would become an error row."""
        return self.complete_batch([req])[0]

    def _sampled(self, req: Request) -> bool:
        """Whether `req` is a sampled generation: generate on, a plain
        prompt (no target, no candidates, no answers) and temperature > 0."""
        if not self.generate or req.target is not None \
                or req.candidates is not None or req.answers is not None:
            return False
        p = merge_params(self.default_params, req.params)
        return bool(p.get("temperature", 0.0) > 0)

    def key_context(self, req: Request) -> dict[str, Any] | None:
        """A sampled request is drawn by the per-row sampler (class
        docstring, "Sampling"), and a request ending in an assistant message
        is rendered as an open prefix (`_render`), so their keys say so.
        Every other request has no context."""
        ctx: dict[str, Any] = {}
        if self._sampled(req):
            ctx["sampler"] = "row-gumbel"
        if self._open_prefix(req):
            # the key names the open rendering, so no row rendered
            # otherwise is served for it
            ctx["assistant_prefix"] = "open"
        return ctx or None

    @staticmethod
    def sample_seed(req: Request) -> int:
        """The seed of `req`'s generator: 63 bits of
        digest(request.cache_key, repeat).  A function of the request and
        its repeat alone, so neither the batch nor the shard moves it."""
        return int(digest({"request": req.cache_key, "repeat": req.repeat},
                          n=8), 16) >> 1

    def _device(self) -> Any:
        """Where inputs go: `device` if given, else wherever the model
        already is.  Never a guess such as "cuda if available": the backend
        does not move the model, so a guessed device that differs from the
        model's fails, and with device_map="auto" (offloading) the model's
        own `device` is the one its first layer expects."""
        if self.device is not None:
            return self.device
        dev = getattr(self.model, "device", None)
        if dev is None:
            try:
                dev = next(self.model.parameters()).device
            except (AttributeError, StopIteration):
                dev = "cpu"
        return dev

    @contextmanager
    def _probing(self, enc: Any, reqs: Sequence[Request],
                 calls_known: bool = True) -> Iterator[SimpleNamespace]:
        """Around one forward pass: start the probe, install its hooks, and
        afterwards check the hook counts and collect one dict per request
        into `holder.extras`.  Set `holder.out` to the model output inside
        the block.  Without a probe this is a no-op.

        What `enc` holds (the probe's `start` and `collect` both get it).
        Positions in `enc` are always FULL-prompt positions, with or without
        prefix reuse:

            input_ids        the full sequence, cached positions included:
                             the prompt (generation, plain forward,
                             candidates), prompt + target (targets), or
                             prompt + answer tokens (answers, one row per
                             node of the answers' prefix tree)
            attention_mask   the same width, covering cached + fed positions,
                             so mask.sum(1) is the full prompt length, and
                             on the target and answers paths the prompt
                             and its continuation
            padding_side     "left" for generation and plain forward,
                             "right" for candidates and targets
            last             (candidates, answers) per row, the read
                             position: the final real position for
                             candidates, the last prompt token for answers
            n_prompt         (targets, answers) per row, the number of
                             prompt tokens (an answers row continues past
                             the prompt with answer tokens)
            n_prefix_reused  per row, how many leading positions came from
                             a cached prefix and were NOT fed (0 without
                             prefix_cache, and on the target path)

        The read position is the last real prompt token: `last[k]` when
        right-padded, the final column when left-padded.  Under reuse the
        batch is one unpadded row, so the final column is real.

        What the hooks see.  The first forward is fed only positions
        n_prefix_reused .. T-1, so every hooked module sees a sequence axis
        of T - n_prefix_reused there, and full position p sits at index
        p - n_prefix_reused (the read position at the last index).  Later
        forwards inside generate() see one new token each.  `out` likewise
        covers the fed positions only (logits, hidden states, and attention
        weights, which have the fed positions as queries and all T as keys).
        On the candidates path lm_head is applied only at the kept positions
        (`logits_to_keep`), one per row, with or without reuse.  On the
        answers path it is applied at the union of the positions the
        forward's rows read, so `out.logits[k, j]` is the j-th of those,
        not position j: a probe reads logits there through the column map
        of `_kept_forward`, or not at all.

        A patch is safe under reuse only at the read position or later
        (generated tokens): `_reusing` stores positions < T - 1, which a
        patch at T - 1 cannot reach under the causal mask.  A probe that
        writes to an earlier fed position would leave it in a stored prefix
        and reach later calls.  This backend cannot detect such a write, so
        a probe must not make one."""
        holder = SimpleNamespace(out=None, extras=[{} for _ in reqs])
        if self.probe is None:
            yield holder
            return
        self.probe.start(enc, reqs)
        hk = self.probe.hooks()
        with hooked(self.model, hk, pre=self.probe.pre,
                    with_kwargs=self.probe.with_kwargs) as counts:
            yield holder
        if hk and calls_known and self.probe.calls_per_forward is not None:
            check_counts(counts, self.probe.calls_per_forward)
        extras = list(self.probe.collect(holder.out, enc, reqs))
        if len(extras) != len(reqs):
            what = (f"FunctionProbe({getattr(self.probe.fn, '__name__', '?')})"
                    if isinstance(self.probe, FunctionProbe)
                    else type(self.probe).__name__)
            raise ValueError(
                f"{what} returned {len(extras)} dicts for {len(reqs)} "
                f"requests, but it must return exactly one per request")
        holder.extras = extras

    @contextmanager
    def _reusing(self, model_in: Mapping[str, Any], feed_tail: bool
                 ) -> Iterator[tuple[dict[str, Any], int, int | None]]:
        """The model inputs for one forward (or generate) call, how many
        leading positions come from a cached prefix, and the slot they came
        from (None for a full pass).

        Without prefix_cache: `model_in` unchanged, 0 reused.  With it (one
        unpadded row of ids x_0..x_{T-1}): n = the longest common prefix
        with any slot's ids, capped at T - 1 so the read position T - 1 is
        always fed.  That slot's cache, cropped to n, is passed under the
        name the model's forward takes (`_cache_kwarg`).  The attention
        mask still covers all T positions, and positions continue from n
        (the model derives them from the cache length).  `feed_tail` feeds
        x_n..x_{T-1} only, for a plain forward, while generate() takes the
        full ids and skips the cached part itself.  The call fills the
        cache in place, so afterwards it is cropped to T - 1 (dropping the
        read position, which a probe may have patched, and any generated
        tokens) and stored.  The class docstring says which slot it goes
        to.  If the call raises, nothing
        is stored, and a slot consumed by the call stays empty: a
        half-written cache is never reused."""
        if not self.prefix_cache:
            yield dict(model_in), 0, None
            return
        import copy

        from transformers import DynamicCache
        unsliced = set(model_in) - {"input_ids", "attention_mask"}
        if unsliced:
            raise Fatal(f"prefix_cache cannot slice inputs {sorted(unsliced)}")
        ids = [int(t) for t in model_in["input_ids"][0].tolist()]
        with self._prefix_lock:
            src, n = self._best_slot(ids)
            stored = None if src is None else self._slots[src]
            dst: int
            if src is not None and stored is not None \
                    and n == len(stored[0]):
                dst = src                    # the new prompt supersedes it
            elif None in self._slots:
                dst = self._slots.index(None)
            else:
                dst = min(range(len(self._slots)),
                          key=self._last_used.__getitem__)
            if src is None or stored is None:
                cache = DynamicCache()
            else:
                if src == dst:
                    cache = stored[1]        # consumed: emptied until stored
                    self._slots[dst] = None
                else:
                    cache = copy.deepcopy(stored[1])     # the source slot stays
                _crop(cache, n)
                self._touch(src)
            fed = {**model_in, self._cache_kwarg(): cache}
            if feed_tail:
                fed["input_ids"] = model_in["input_ids"][:, n:]
            yield fed, n, src
            if len(ids) > 1:
                _crop(cache, len(ids) - 1)
                self._slots[dst] = (ids[:-1], cache)
                self._touch(dst)

    def _cache_kwarg(self) -> str:
        """The name under which the model takes a key/value cache:
        `cache` where its forward names that parameter (transformers 5,
        which deprecates `past_key_values` and removes it in 5.40 for
        forward and 6.0 for generate), else `past_key_values` (4.x).  Read
        from the signature, as `logits_to_keep` is, and used for generate()
        too, which passes the cache on to forward.  A forward that names
        neither is refused rather than given one through **kwargs."""
        params = inspect.signature(self.model.forward).parameters
        for name in ("cache", "past_key_values"):
            if name in params:
                return name
        # a forward taking the cache only through **kwargs could drop it
        # unread, and the fed tail would then be computed without its prefix
        raise Fatal("prefix_cache needs a model whose forward names its "
                    "key/value cache parameter (cache or past_key_values); "
                    f"{type(self.model).__name__}.forward names neither")

    def _best_slot(self, ids: Sequence[int]) -> tuple[int | None, int]:
        """The slot sharing the longest token prefix with `ids` (ties: the
        most recently used) and that length capped at len(ids) - 1, or
        (None, 0) when no slot shares even the first token."""
        best: tuple[int, int, int] | None = None     # (n, last used, slot)
        for k, s in enumerate(self._slots):
            if s is None:
                continue
            n = min(_common_prefix(s[0], ids), len(ids) - 1)
            if n > 0 and (best is None or (n, self._last_used[k]) > best[:2]):
                best = (n, self._last_used[k], k)
        return (None, 0) if best is None else (best[2], best[0])

    def _touch(self, k: int) -> None:
        self._tick += 1
        self._last_used[k] = self._tick

    def _dtypes(self) -> str | None:
        """The parameter dtypes, sorted and comma-joined ("torch.bfloat16",
        or several for a partly quantised model).  None for the stub models
        some tests pass as `model=None`."""
        if self.model is None:
            return None
        return weight_dtypes(self.model)

    def _eos_ids(self) -> set[int]:
        """Token ids that end a generation: the tokenizer's eos and every id
        in the checkpoint's generation_config.eos_token_id (an int or a list:
        Llama 3 instruct stops on <|eot_id|> as well as <|end_of_text|>).
        generate() stops on the latter, so the truncation check reads it
        too.  A model without a generation_config (a test stub) has only
        the tokenizer's."""
        ids = {self.tok.eos_token_id} if self.tok.eos_token_id is not None \
            else set()
        cfg = getattr(self.model, "generation_config", None)
        extra = None if cfg is None else cfg.eos_token_id
        if extra is not None:
            ids |= set(extra) if isinstance(extra, (list, tuple)) else {extra}
        return {int(i) for i in ids}

    def _templated(self) -> bool:
        return bool(getattr(self.tok, "chat_template", None))

    def _encode(self, text: str) -> list[int]:
        """Token ids of rendered text.  A chat template already writes the
        special tokens it wants (Llama's emits BOS itself), so templated text
        is encoded WITHOUT adding them again, while plain text gets the
        tokenizer's own (Pythia adds none)."""
        return list(self.tok(text, add_special_tokens=not self._templated())
                    ["input_ids"])

    def prompt_ids(self, req: Request) -> list[int]:
        """The token ids this backend feeds as `req`'s prompt: `input_ids`
        when given, else the rendered messages encoded (`_prompt`).  For a
        caller that builds token-space prompts which must extend exactly the
        prompt a rendered request reads (input_ids = prompt_ids(req) +
        more)."""
        if req.input_ids is not None:
            return [int(i) for i in req.input_ids]
        return self._prompt(req)[1]

    def _prompt(self, req: Request) -> tuple[str, list[int]]:
        """The rendered prompt and its token ids: the one rendering and
        encoding every path uses."""
        text = self._render(req)
        return text, self._encode(text)

    def _open_prefix(self, req: Request) -> bool:
        """Whether `req` ends in an assistant message rendered as an open
        answer prefix (`_render`)."""
        return self._templated() and open_prefix(req.messages)

    def _render(self, req: Request) -> str:
        """The prompt as text.  Messages ending in an assistant message
        are an answer prefix (`_open_prefix`): the template opens the
        assistant turn, writes the message and leaves the turn open
        (continue_final_message), so the reply continues the prefix.
        Rendered as a finished turn, the prefix would be closed and a new,
        empty assistant turn opened after it, and the model would answer
        after its own finished message.

        A prefix ending in whitespace, or empty, is refused
        (`_prompt_refusal`, `open_prefix_problem`): some templates keep
        the whitespace (Qwen2.5, Qwen3) and others strip it (Llama 3,
        Mistral, Gemma 3), so "Answer: " would be read differently by
        family.  The space between prefix and answer belongs to the
        answer's forms (`leading_space_forms`).  The refusal covers every
        request, or with open_prefix_check="answers" answers reads only."""
        if self._templated():
            msgs = [dict(m) for m in req.messages]
            # a request ending in a user turn gets the generation prompt
            open_turn: dict[str, Any] = (
                {"add_generation_prompt": False,
                 "continue_final_message": True}
                if self._open_prefix(req) else {"add_generation_prompt": True})
            # tokenize=False returns the rendered string
            return cast(str, self.tok.apply_chat_template(
                msgs, tokenize=False, **open_turn,
                **self.chat_template_kwargs))
        return "\n\n".join(m["content"] for m in req.messages)

    def complete_batch(self, reqs: Sequence[Request]) -> list[Response]:
        """A batch shares one generate() call, so it must share one set of
        decode params.  Mixed batches are split and run as separate groups
        rather than silently taking the first request's settings.  Otherwise
        a grid that varies temperature or max_tokens contaminates every cell
        whose requests happen to land behind another cell's in a batch.

        Requests with a `target` are teacher-force scored (`_score_batch`),
        requests with `candidates` get the restricted next-token
        distribution (`_choice_batch`) and requests with `answers` the
        probability of each answer (`_answer_batch`), whatever `generate`
        says.  A batch mixing kinds is split by kind the same way."""
        # answers first: that path refuses answers combined with a target
        # or candidates, which either other path would serve ignoring them
        kinds = ["answers" if r.answers is not None
                 else "target" if r.target is not None
                 else "choice" if r.candidates is not None else "plain"
                 for r in reqs]
        if self.prefix_cache:
            if len(reqs) > 1:
                raise Fatal(f"prefix_cache reuses one cached prompt per call: "
                            f"run with batch_size=1 (got {len(reqs)} requests)")
            if kinds[0] == "target":
                raise Fatal(cast(str, self.refusal(reqs[0])))
        if len(set(kinds)) > 1:
            return _by_group(reqs, kinds, self.complete_batch)
        if kinds[0] == "target":
            return self._score_batch(reqs)
        if kinds[0] == "choice":
            return self._choice_batch(reqs)
        if kinds[0] == "answers":
            return self._answer_batch(reqs)
        def prepare(r: Request) -> str | None:
            """The request's decode signature, which is its batch group.  A
            plain forward reads the logits once and does not sample, so on
            that path a decode param would move the cell id and the cache
            key without changing what is computed."""
            if not self.generate:
                refuse_dropped(r.params, frozenset(),
                               "HFBackend forward (generate=False)")
                return None
            p = merge_params(self.default_params, r.params)
            refuse_dropped(p, self.GENERATE_KEYS, "HFBackend.generate")
            return decode_signature(p)

        # refused per request, as on the scoring paths, so one bad request
        # never fails its batch
        out, ok = self._prepared(reqs, prepare)
        idx = [i for i, _ in ok]
        for j, resp in zip(idx, _by_group([reqs[i] for i in idx],
                                          [sig for _, sig in ok],
                                          self._run_batch), strict=True):
            out[j] = resp
        return filled(out)

    def _target_ids(self, req: Request) -> tuple[list[int], int]:
        """Token ids of prompt + target, and the number of prompt tokens.

        Tokenised JOINTLY, then checked: the joint ids must begin with the
        prompt's own ids.  Otherwise a merge straddles the join ("wor" +
        "ld" -> "world") and no token sequence scores the target alone, so
        the request is refused rather than silently scoring a merged token
        or a shifted span.  The usual convention (prompt ending in "=",
        target starting with a space) always passes, because byte-level
        BPE merges never cross a space-led boundary of this kind, and the check
        is what makes that a guarantee instead of an assumption."""
        prompt, p_ids = self._prompt(req)
        assert req.target is not None, "_target_ids needs a target"
        if not p_ids:
            raise Fatal("teacher forcing needs a non-empty prompt: the first "
                        "target token is predicted from the token before it")
        return (p_ids + self._continuation_ids(prompt, p_ids, req.target,
                                               "target"), len(p_ids))

    def _continuation_ids(self, prompt: str, p_ids: Sequence[int], text: str,
                          what: str) -> list[int]:
        """The token ids of `text` after `prompt` (whose ids are `p_ids`):
        prompt + text tokenised jointly, refused unless the joint ids begin
        with the prompt's own and add at least one (_target_ids says why)."""
        ids = self._encode(prompt + text)
        if ids[:len(p_ids)] != list(p_ids) or len(ids) == len(p_ids):
            raise Fatal(
                f"{what} {text!r} does not begin on a token boundary "
                f"after the prompt: prompt + {what} tokenises across the "
                f"join.  Move the boundary (e.g. end the prompt before a "
                f"space and start the {what} with it).")
        return ids[len(p_ids):]

    def _answer_ids(self, req: Request) -> tuple[list[int], list[list[int]]]:
        """The prompt's token ids and each form's, in the order of the
        flattened classes (`answer_forms`): an answer given as a string is
        its one form.  "Answer" below means a form.

        Each answer is tokenised jointly with the prompt and checked at the
        join (`_continuation_ids`), the rule a target follows, so an
        answer's ids are those a target of the same text is scored on.
        Refused: an empty prompt, an answer whose ids do not decode back to
        its text after the prompt, and an answer whose ids are a proper
        prefix of another's (its probability would include the longer one's,
        since stopping is not read).

        The decode is in context (`_pieces`).  A SentencePiece token decoded
        alone loses its leading space (Mistral's "▁A" decodes as "A"), so
        " A" would be refused although it is one token there.  The refusal
        that remains is real: Phi-4-mini's <|assistant|> strips the
        whitespace after it, so " A" and "A" encode to one token and " A"
        cannot be read.  A character written in several byte tokens (an
        emoji on Llama 3 or Mistral) decodes whole once its last byte is
        in."""
        prompt, p_ids = self._prompt(req)
        if not p_ids:
            raise Fatal("an answers read needs a non-empty prompt")
        names = flat_forms(answer_forms(req.answers or ()))
        seqs = [self._form_ids(prompt, p_ids, a) for a in names]
        problem = proper_prefix_problem(names, seqs)
        if problem is not None:
            raise Fatal(problem)
        return p_ids, seqs

    def _form_ids(self, prompt: str, p_ids: Sequence[int], form: str
                  ) -> list[int]:
        """The token ids of one answer form after the prompt, or
        FormRefused: off a token boundary (`_continuation_ids`), or ids that
        do not decode back to the form in context (`_pieces`, including a
        decode that rewrites the prompt's text).  The checks of one form
        alone, for the read (`_answer_ids`) and for `boundary_forms`."""
        try:
            seq = self._continuation_ids(prompt, p_ids, form, "answer")
            back = "".join(self._pieces(p_ids, seq))
        except Fatal as e:
            raise FormRefused(str(e)) from e
        if back != form:
            raise FormRefused(f"answer {form!r} tokenises to {seq}, which "
                              f"decodes back as {back!r}")
        return seq

    def boundary_forms(self, req: Request
                       ) -> tuple[list[tuple[str, ...]], list[tuple[str, str]]]:
        """`req.answers` as classes (`answer_forms`) kept to the forms the
        answers read accepts after `req`'s rendered prompt, and each form
        dropped with the reason.  Pass the classes as Request.answers in
        place of `req.answers`: the request's key then names exactly the
        forms read.

        A form is refused by the read when it does not begin on a token
        boundary after the prompt or does not decode back to its text
        (`_form_ids`).  After "Answer:" a bare "A" merges with the colon on
        Qwen2.5, Qwen3 and Llama 3 (":A" is one token there) while " A"
        begins on a boundary.

        Forms are dropped by position, the same in every class.  Every
        class must have the same number of forms, written in the same
        pattern at each position (as `leading_space_forms` and
        `wrapped_forms` write them: bare, space-led, ...).  When the form
        at position i of any class is refused, position i is dropped from
        every class.  Why: dropping only the refused forms would give the
        classes different ways of writing the answer.  On Qwen2.5 ":G" is
        not one token, so G would keep its bare form while A loses it, and
        P(G) would hold the mass of a reply with no space after the colon
        while that mass of A goes to the leakage, biasing the law toward G
        by the model's no-space propensity.  Dropped by position, every
        class is read in the same patterns.  The check across forms (none a
        proper prefix of another) is left to the read, since it depends on
        the forms kept.

        Raises Fatal when `req` is refused (`refusal`), has no answers, or
        renders to an empty prompt; when a form is refused and the classes
        differ in size (no position to drop); and when every position is
        dropped, naming why each form was."""
        if req.answers is None:
            raise Fatal("boundary_forms needs a request with answers")
        bad = self.refusal(req)
        if bad is not None:
            raise Fatal(bad)
        prompt, p_ids = self._prompt(req)
        if not p_ids:
            raise Fatal("an answers read needs a non-empty prompt")
        classes = answer_forms(req.answers)
        why: dict[tuple[int, int], str] = {}
        for k, cls in enumerate(classes):
            for i, f in enumerate(cls):
                try:
                    self._form_ids(prompt, p_ids, f)
                except FormRefused as e:
                    why[(k, i)] = str(e)
        if not why:
            return classes, []
        sizes = {len(c) for c in classes}
        if len(sizes) > 1:
            raise Fatal(f"forms {sorted(classes[k][i] for k, i in why)} are "
                        f"refused after this prompt, and the classes differ "
                        f"in size {[len(c) for c in classes]}, so they cannot "
                        f"be dropped by position in every class: "
                        + "; ".join(why.values()))
        gone = sorted({i for _, i in why})
        if len(gone) == sizes.pop():
            raise Fatal("no position of the forms is read in every class "
                        "after this prompt: " + "; ".join(why.values()))
        dropped: list[tuple[str, str]] = []
        for i in gone:
            first = min(k for k, j in why if j == i)
            for k, cls in enumerate(classes):
                dropped.append((cls[i], why.get(
                    (k, i), f"position {i} is dropped in every class: "
                            f"{why[(first, i)]}")))
        kept = [tuple(f for i, f in enumerate(cls) if i not in gone)
                for cls in classes]
        return kept, dropped

    def _pieces(self, p_ids: Sequence[int], seq: Sequence[int]) -> list[str]:
        """The text each token of `seq` adds after the prompt `p_ids`:
        text(j + 1) minus text(j), with text(k) = decode(prompt + seq[:k])
        less any trailing U+FFFD.  A byte token that leaves a character
        incomplete decodes to U+FFFD, so it adds "" and the token completing
        the character adds all of it."""
        def text(k: int) -> str:
            return self.tok.decode([*p_ids, *seq[:k]]).rstrip("\ufffd")

        out, prev = [], text(0)
        for j in range(len(seq)):
            cur = text(j + 1)
            if not cur.startswith(prev):
                raise Fatal(f"decoding the prompt with answer tokens "
                            f"{list(seq[:j + 1])} rewrites the prompt's text")
            out.append(cur[len(prev):])
            prev = cur
        return out

    def _prepared(self, reqs: Sequence[Request],
                  prepare: Callable[[Request], Any]
                  ) -> tuple[list[Response | None], list[tuple[int, Any]]]:
        """Run `prepare` on each request.  One that raises Fatal becomes an
        error response, the others are returned with their index, so one
        bad request never fails its batch."""
        out: list[Response | None] = [None] * len(reqs)
        rows = []
        for i, r in enumerate(reqs):
            try:
                rows.append((i, prepare(r)))
            except Fatal as exc:
                out[i] = Response(r.unit_id, error=f"fatal: {exc}")
        return out, rows

    def _right_padded(self, seqs: Sequence[Sequence[int]]) -> dict[str, Any]:
        """input_ids and attention_mask for sequences padded on the RIGHT, on
        the model's device.  Under a causal mask no real token attends to a
        later pad, so each row's logits are those of its unpadded run."""
        import torch
        width = max(len(s) for s in seqs)
        pad = self.tok.pad_token_id if self.tok is not None else 0
        ids = torch.full((len(seqs), width), pad, dtype=torch.long)
        mask = torch.zeros((len(seqs), width), dtype=torch.long)
        for k, s in enumerate(seqs):
            ids[k, :len(s)] = torch.tensor(list(s), dtype=torch.long)
            mask[k, :len(s)] = 1
        dev = self._device()
        return {"input_ids": ids.to(dev), "attention_mask": mask.to(dev)}

    def _choice_batch(self, reqs: Sequence[Request]) -> list[Response]:
        r"""Next-token log probabilities of each request's `candidates`.

        The prompt is `input_ids` if given (built in token space), else the
        rendered messages.  At its last position, with z the logits and
        p = softmax(z) over the FULL vocabulary:

            cand_logp_i = log p[c_i],      cand_mass = sum_i p[c_i],
            leakage = 1 - cand_mass,       top1_id = argmax_v z_v,
            top1_cand_index = i if top1_id = c_i, else -1.

        Probabilities are NOT renormalised over the set: leakage stays a
        separate number, and a scorer that wants the conditional
        distribution divides by cand_mass itself.

        Forwards by length (`_length_groups`): a right-padded forward keeps
        the logits at the union of its rows' last positions
        (`logits_to_keep`, `_kept_forward`), rows x L x V for L distinct
        lengths.  One forward over B prompts of distinct lengths would keep
        B x B x V: 2 GB at B = 64 and V = 262k in bf16.  A forward per
        length keeps rows x 1 x V but runs B forwards of one row each when
        the lengths are distinct, as real prompts' are.  Groups of at most
        CHOICE_LENGTHS = 8 adjacent lengths bound the logits at rows x 8 x V
        (270 MB at B = 64) and keep B / 8 rows per forward at worst.  Which
        group a row falls in moves its numbers at rounding level only, as
        the batch size does."""

        def prepare(r: Request) -> tuple[list[int], list[int]]:
            refuse_dropped(r.params, frozenset(), "HFBackend candidate scoring")
            cands = [int(c) for c in (r.candidates or ())]
            if not cands:
                raise Fatal("candidates is empty")
            if len(set(cands)) != len(cands):
                raise Fatal("candidates contain duplicates")
            ids = self.prompt_ids(r)
            if not ids:
                raise Fatal("empty prompt")
            return ids, cands

        out, prepared = self._prepared(reqs, prepare)
        for group in _length_groups([(i, ids, cands)
                                     for i, (ids, cands) in prepared]):
            self._choice_forward(group, reqs, out)
        return filled(out)

    def _choice_forward(self, rows: Sequence[tuple[int, list[int], list[int]]],
                        reqs: Sequence[Request],
                        out: list[Response | None]) -> None:
        """One right-padded forward over `rows` (request index, prompt ids,
        candidates), at most CHOICE_LENGTHS distinct lengths, filling `out`
        at each request's index (`_choice_batch`)."""
        import torch
        model_in = self._right_padded([ids for _, ids, _ in rows])
        dev = model_in["input_ids"].device
        last = [len(ids) - 1 for _, ids, _ in rows]
        t0 = time.perf_counter()
        with torch.no_grad(), \
                self._reusing(model_in, feed_tail=True) as (fed, n_reused,
                                                            slot), \
                self._probing({**model_in, "padding_side": "right",
                               "last": last,
                               "n_prefix_reused": [n_reused] * len(rows)},
                              [reqs[i] for i, _, _ in rows]) as probed:
            # positions within what is fed: the uncached tail under reuse
            model_out, kept = self._kept_forward(
                fed, sorted({pos - n_reused for pos in last}), dev)
            col = {pos + n_reused: j for pos, j in kept.items()}
            probed.out = model_out
        dt = time.perf_counter() - t0
        extras = probed.extras
        logits = model_out.logits
        vocab = logits.shape[-1]
        for k, (i, _, cands) in enumerate(rows):
            if max(cands) >= vocab or min(cands) < 0:
                out[i] = Response(reqs[i].unit_id, error=(
                    f"fatal: candidate id outside the vocabulary (0..{vocab - 1})"))
                continue
            lsm = logits[k, col[last[k]]].float().log_softmax(-1).cpu()
            c = torch.tensor(cands, dtype=torch.long)
            clp = lsm[c]
            top = int(lsm.argmax())
            out[i] = Response(reqs[i].unit_id, text=None, meta={
                **extras[k],
                "cand_ids": cands, "cand_logp": clp.tolist(),
                "cand_mass": float(clp.exp().sum()),
                "leakage": float(1.0 - clp.exp().sum()),
                "top1_id": top,
                "top1_cand_index": cands.index(top) if top in cands else -1,
                "n_prompt": len(rows[k][1]), "truncated": False,
                "latency_s": dt / len(rows), "backend": "hf",
                **self._reuse_meta(n_reused, slot)})

    def _kept_forward(self, fed: Mapping[str, Any], keep: Sequence[int],
                      dev: Any) -> tuple[Any, dict[int, int]]:
        """One forward over `fed` that materialises the logits at the
        positions `keep` (of the fed sequence) only, and the logits column
        of each kept position.

        Whether the forward takes `logits_to_keep` is read from its
        signature, and only a named parameter counts: a forward that accepts
        it through **kwargs and ignores it would return full logits, read
        here at the wrong columns.  A forward without the parameter returns
        full logits.  Either way the logits' length is checked against what
        was asked for."""
        import torch
        if "logits_to_keep" in inspect.signature(
                self.model.forward).parameters:
            model_out = self.model(
                **fed, output_attentions=self.output_attentions,
                logits_to_keep=torch.tensor(list(keep), device=dev))
            col = {pos: j for j, pos in enumerate(keep)}
            width = len(keep)
        else:
            model_out = self.model(**fed,
                                   output_attentions=self.output_attentions)
            col = {pos: pos for pos in keep}
            width = fed["input_ids"].shape[1]
        if model_out.logits.shape[1] != width:
            raise RuntimeError(
                f"the model returned logits at {model_out.logits.shape[1]} "
                f"positions, expected {width}: its forward does not "
                f"honour logits_to_keep as declared")
        return model_out, col

    def _answer_batch(self, reqs: Sequence[Request]) -> list[Response]:
        r"""The probability of each of a request's `answers`.

        A form f is the token sequence t_1..t_m (`_answer_ids`); an answer
        given as a string is its one form.  With p the softmax over the FULL
        vocabulary,

            log P(f)       = sum_j log p(t_j | prompt, t_<j),
            answer_logp[a] = log P(a) = log sum_{f in a} P(f),
            answer_mass    = sum_a P(a),     answer_leakage = 1 - answer_mass,
            answer_law[a]  = P(a) / answer_mass

        (`answer_read`).  `answer_ids` and `answer_tokens` list the forms,
        and with some class of several forms `answer_form_logp` holds each
        log P(f).  Below, "answer" is a form where the text reads so.

        P(a) is the probability that the reply, written token by token,
        BEGINS with a's tokens.  Two things are outside it.  Stopping: "4"
        counts whatever follows it, as a single-token candidates read does,
        which is why an answer that is a proper prefix of another is refused.
        Other tokenisations: only the one `_answer_ids` gives is read, so a
        model that writes "10" as "1", "0" on a tokenizer that has a "10"
        token puts that mass in the leakage.  answer_mass is reported with
        every read because the law alone hides it: a model that puts 3 % on
        the allowed answers and begins its reply otherwise still has a law
        summing to 1.  answer_complete is True: every answer is read here
        (`answer_read` holds the arithmetic, shared with HTTPBackend's
        partial read).

        Forward rows.  The factor p(t_j | prompt, t_<j) is the logit at
        position P - 1 + j of any sequence that begins with the prompt (P
        tokens) followed by t_<j.  So a row prompt + a[:-1] serves every
        factor of a, and a row prompt + n serves every answer whose a[:-1]
        is a prefix of n.  The rows run are the maximal nodes
        {a[:-1]} under the prefix order (`_answer_rows`): the numbers 4..16
        take one row on a tokenizer that writes 10..16 as "1" and a digit
        (prompt + "1") and one on a tokenizer with a token for each (the
        prompt).

        One forward per row length (`_answer_logsoftmax`).  A row of length
        L whose deepest answer has d tokens reads positions L - d .. L - 1,
        so rows of one length need no padding and keep at most D + 1
        positions, D the deepest answer: rows x (D + 1) x V logits per
        forward.  One right-padded forward over rows of different lengths
        would keep the union of their positions, about B^2 V for B prompts
        of distinct lengths (2 GB at B = 64 and Gemma's V = 262k in bf16).
        The log-softmax is taken in fp32, the sums and the normalisation in
        float64.

        `answer_top` (with answer_top_k = k set on the backend) lists the k
        most probable first reply tokens: ids, the text each adds after the
        prompt (`_pieces`; "" for a byte that completes no character), and
        log p."""

        def prepare(r: Request) -> tuple[list[int], list[list[int]]]:
            why = self.refusal(r)
            if why is not None:
                raise Fatal(why)
            refuse_dropped(r.params, frozenset(), "HFBackend answers read")
            return self._answer_ids(r)

        out, prepared = self._prepared(reqs, prepare)
        if not prepared:
            return filled(out)
        flat, plan, reads = _answer_plan(prepared)
        row_req: dict[int, Request] = {}
        row_n_prompt: dict[int, int] = {}
        for i, p_ids, _, rows, _ in plan:
            for f in rows:
                row_req[f], row_n_prompt[f] = reqs[i], len(p_ids)
        t0 = time.perf_counter()
        lsm, row_extras = self._answer_logsoftmax(flat, reads, row_req,
                                                  row_n_prompt)
        dt = time.perf_counter() - t0
        for i, p_ids, seqs, rows, n_rows in plan:
            n_p = len(p_ids)
            logp = [math.fsum(float(lsm[(f, n_p - 1 + j)][t])
                              for j, t in enumerate(s))
                    for s, f in zip(seqs, rows, strict=True)]
            try:
                read = answer_read(logp, answer_forms(reqs[i].answers or ()))
            except Fatal as exc:
                out[i] = Response(reqs[i].unit_id, error=f"fatal: {exc}")
                continue
            meta: dict[str, Any] = {
                **row_extras[min(rows)],
                **read, "answer_ids": seqs,
                "answer_tokens": [self._pieces(p_ids, s) for s in seqs],
                "answer_rows": n_rows,
                "n_prompt": n_p, "truncated": False,
                "latency_s": dt / len(plan), "backend": "hf"}
            if self.answer_top_k is not None:
                meta["answer_top"] = self._answer_top(
                    p_ids, lsm[(rows[0], n_p - 1)])
            out[i] = Response(reqs[i].unit_id, text=None, meta=meta)
        return filled(out)

    def _answer_logsoftmax(self, flat: Sequence[Sequence[int]],
                           reads: Sequence[tuple[int, int]],
                           row_req: Mapping[int, Request],
                           row_n_prompt: Mapping[int, int]
                           ) -> tuple[dict[tuple[int, int], Any],
                                      dict[int, dict[str, Any]]]:
        """log softmax (fp32, on the CPU) at each (row, position) in
        `reads`, one forward per row length (`_answer_batch`, "One forward
        per row length"), and the probe's dict for each row.

        With a probe, every forward of the read runs under it
        (`_probing`), with one entry per row: the row's request (a request
        with several rows appears once per row), `last` = `n_prompt` - 1,
        the read position, which every row of a request holds with the
        same prefix, and `n_prompt` = the prompt length (a row continues
        past the prompt with answer tokens).  A patch at the read position
        then enters every factor of every form.  The request keeps the
        dict of its first row (`_answer_batch`): a capture at the read
        position sees the same prefix in each row."""
        import torch
        needed: dict[int, set[int]] = {}
        for f, pos in reads:
            needed.setdefault(f, set()).add(pos)
        by_len: dict[int, list[int]] = {}
        for f in sorted(needed):
            by_len.setdefault(len(flat[f]), []).append(f)
        out: dict[tuple[int, int], Any] = {}
        extras: dict[int, dict[str, Any]] = {}
        for fs in by_len.values():
            model_in = self._right_padded([flat[f] for f in fs])  # no pads
            n_prompt = [row_n_prompt[f] for f in fs]
            with torch.no_grad(), \
                    self._probing({**model_in, "padding_side": "right",
                                   "last": [n - 1 for n in n_prompt],
                                   "n_prompt": n_prompt,
                                   "n_prefix_reused": [0] * len(fs)},
                                  [row_req[f] for f in fs]) as probed:
                model_out, col = self._kept_forward(
                    model_in, sorted(set().union(*(needed[f] for f in fs))),
                    model_in["input_ids"].device)
                probed.out = model_out
            for k, f in enumerate(fs):
                extras[f] = probed.extras[k]
                for pos in needed[f]:
                    out[(f, pos)] = (model_out.logits[k, col[pos]].float()
                                     .log_softmax(-1).cpu())
        return out, extras

    def _answer_top(self, p_ids: Sequence[int], first: Any) -> dict[str, Any]:
        """The answer_top_k most probable first reply tokens, from the
        log-softmax `first` at the last prompt position."""
        vals, ids = first.topk(min(int(self.answer_top_k or 0),
                                   first.shape[-1]))
        return {"ids": ids.tolist(),
                "tokens": ["".join(self._pieces(p_ids, [t]))
                           for t in ids.tolist()],
                "logp": vals.tolist()}

    def _reuse_meta(self, n_reused: int, slot: int | None) -> dict[str, Any]:
        return ({"n_prefix_reused": n_reused, "prefix_slot": slot}
                if self.prefix_cache else {})

    def _score_batch(self, reqs: Sequence[Request]) -> list[Response]:
        r"""Teacher-forced log probabilities of each request's target.

        For a sequence x_0..x_{n-1} whose last n - P tokens are the target,
        the model's logits at position t predict x_{t+1}, so target token j
        (at index P + j) is scored from position P + j - 1:

            logp_j = log softmax(z_{P+j-1})[x_{P+j}],
            argmax_ok_j = [argmax z_{P+j-1} = x_{P+j}],
            em_tf = all_j argmax_ok_j.

        Padding is on the RIGHT here, unlike generation: under a causal mask
        no real token attends to a later pad, so each sequence's logits are
        those of its unpadded run and positions need no correction.  The
        log-softmax is taken in fp32 whatever the model's dtype.

        A request that fails its own checks (decode params, token boundary)
        becomes an error response, and the rest of the batch is still scored."""
        import torch

        def prepare(r: Request) -> tuple[list[int], int]:
            if r.input_ids is not None:
                raise Fatal("a target with input_ids cannot be checked for a "
                            "token boundary. Give the prompt as messages, or "
                            "score the continuation as candidates")
            # the request's own params only: a generate backend's decode
            # defaults are not part of a scoring request
            refuse_dropped(r.params, frozenset(),
                           "HFBackend teacher-forced scoring")
            return self._target_ids(r)

        out, prepared = self._prepared(reqs, prepare)
        if not prepared:
            return filled(out)
        seqs = [(i, ids, n_prompt) for i, (ids, n_prompt) in prepared]
        model_in = self._right_padded([ids for _, ids, _ in seqs])
        enc = {**model_in, "padding_side": "right",
               "n_prompt": [n_prompt for _, _, n_prompt in seqs],
               "n_prefix_reused": [0] * len(seqs)}
        t0 = time.perf_counter()
        batch_reqs = [reqs[i] for i, _, _ in seqs]
        with torch.no_grad(), self._probing(enc, batch_reqs) as probed:
            model_out = self.model(**model_in,
                                   output_attentions=self.output_attentions)
            probed.out = model_out
        dt = time.perf_counter() - t0
        logits = model_out.logits
        extras = probed.extras
        for k, (i, ids, n_prompt) in enumerate(seqs):
            n = len(ids)
            lsm = logits[k, n_prompt - 1:n - 1].float().log_softmax(-1).cpu()
            tgt = torch.tensor(ids[n_prompt:], dtype=torch.long)
            logp = lsm.gather(-1, tgt[:, None])[:, 0]
            ok = lsm.argmax(-1) == tgt
            out[i] = Response(reqs[i].unit_id, text=None, meta={
                **extras[k],
                "target_ids": tgt.tolist(),
                "target_tokens": [self.tok.decode([t]) for t in tgt.tolist()],
                "logp": logp.tolist(), "argmax_ok": ok.tolist(),
                "n_target": n - n_prompt, "sum_logp": float(logp.sum()),
                "em_tf": bool(ok.all()), "truncated": False,
                "latency_s": dt / len(seqs), "backend": "hf"})
        return filled(out)

    def _run_batch(self, reqs: Sequence[Request]) -> list[Response]:
        import torch
        if self.generate:
            # one generate() call decodes every row at reqs[0]'s params, so a
            # mixed batch must never get here: complete_batch splits it first
            sigs = {decode_signature(merge_params(self.default_params, r.params))
                    for r in reqs}
            if len(sigs) > 1:
                raise AssertionError(
                    f"internal: _run_batch got {len(sigs)} decode signatures, but "
                    f"mixed batches must be split by complete_batch")
        prompts = [self._render(r) for r in reqs]
        enc = self.tok(prompts, return_tensors="pt", padding=True,
                       add_special_tokens=not self._templated()
                       ).to(self._device())
        t0 = time.perf_counter()
        # generate() runs one forward per new token, so the per-forward call
        # count is not known in advance and is not checked there
        with torch.no_grad(), \
                self._reusing(enc, feed_tail=not self.generate) as (
                    fed, n_reused, slot), \
                self._probing({**enc, "padding_side": "left",
                               "n_prefix_reused": [n_reused] * len(reqs)},
                              reqs, calls_known=not self.generate) as probed:
            texts: list[str | None]
            if self.generate:
                p = merge_params(self.default_params, reqs[0].params)
                budget = int(require(p, "max_tokens", "HFBackend.generate"))
                # repetition_penalty is passed explicitly because checkpoints ship
                # their own (Qwen2.5-Instruct: 1.1) in generation_config.  Left to
                # the checkpoint, do_sample=False returns the argmax of PENALIZED
                # logits: a greedy decode that disagrees with the model's own
                # logits and with any other harness scoring the same items.
                # generate() is a transformers method, unknown to torch's types
                # sampled rows: greedy over z/T + Gumbel noise from each
                # row's own generator (class docstring, "Sampling")
                temperature = float(p.get("temperature", 0.0))
                seeds = ([self.sample_seed(r) for r in reqs]
                         if temperature > 0 else None)
                extra: dict[str, Any] = (
                    {"logits_processor": _row_gumbel(seeds, temperature)}
                    if seeds is not None else {})
                gen = cast(Any, self.model).generate(
                    **fed, max_new_tokens=budget, do_sample=False,
                    temperature=1.0,
                    repetition_penalty=p.get("repetition_penalty", 1.0),
                    **extra)
                new = gen[:, enc["input_ids"].shape[1]:]
                texts = list(self.tok.batch_decode(
                    new, skip_special_tokens=True))
                # Cut, not finished: the row used the whole budget without
                # emitting a stop token.  generate() fills a finished row
                # with pad after its eos, so a row holding any eos or pad id
                # stopped on its own.  That includes a row whose eos landed
                # in the last budget slot, which a count of non-pad tokens
                # would call cut whenever pad != eos.
                stop = self._eos_ids() | (
                    {int(self.tok.pad_token_id)}
                    if self.tok.pad_token_id is not None else set())
                cut = [new.shape[1] >= budget
                       and not any(int(t) in stop for t in row) for row in new]
                out = None
            else:
                out = self.model(**fed, output_attentions=self.output_attentions)
                texts = [None] * len(reqs)
                cut = [False] * len(reqs)
                seeds = None
            probed.out = out
        dt = time.perf_counter() - t0
        extras = probed.extras
        seed_meta: list[dict[str, Any]] = (
            [{"sample_seed": sd} for sd in seeds] if seeds is not None
            else [{} for _ in reqs])
        return [Response(r.unit_id, text=t,
                         meta={**e, "latency_s": dt / len(reqs), "backend": "hf",
                               "truncated": c, **sm,
                               **self._reuse_meta(n_reused, slot)})
                for r, t, e, c, sm in zip(reqs, texts, extras, cut, seed_meta,
                                          strict=True)]


def _row_gumbel(seeds: Sequence[int], temperature: float) -> Any:
    """A LogitsProcessorList whose one processor returns, for row r,
    scores_r / T - log(E_r), with E_r ~ Exp(1) drawn from row r's own CPU
    generator (seeded `seeds[r]`), one vector of V values per step.  Greedy
    decoding over these scores samples softmax(scores / T) (HFBackend
    docstring, "Sampling").  E is clamped to the smallest normal float32,
    since E = 0 would give an infinite score; a token already at -inf (a
    processor masked it) stays at -inf."""
    import torch
    from transformers import LogitsProcessor, LogitsProcessorList

    gens = [torch.Generator(device="cpu").manual_seed(int(sd)) for sd in seeds]
    tiny = torch.finfo(torch.float32).tiny

    class RowGumbel(LogitsProcessor):
        def __call__(self, input_ids: torch.LongTensor,
                     scores: torch.FloatTensor) -> torch.FloatTensor:
            if scores.shape[0] != len(gens):
                raise AssertionError(f"internal: {scores.shape[0]} score rows "
                                     f"for {len(gens)} row generators")
            v = scores.shape[-1]
            e = torch.stack([torch.empty(v, dtype=torch.float32)
                             .exponential_(generator=g) for g in gens])
            noise = -torch.log(e.clamp_min(tiny))
            return cast(torch.FloatTensor, scores / temperature
                        + noise.to(device=scores.device, dtype=scores.dtype))

    return LogitsProcessorList([RowGumbel()])


def _crop(cache: Any, n: int) -> None:
    """Cut `cache` to its first n positions.  The call is written so that
    every supported transformers version reads it the same way: a negative
    count of positions
    to drop (5.x refuses a positive length, and 4.x reads crop(0) as "keep
    nothing"), and no call when there is nothing to drop."""
    drop = cache.get_seq_length() - n
    if drop < 0:
        raise ValueError(f"cannot crop a cache of {cache.get_seq_length()} "
                         f"positions to {n}")
    if drop:
        cache.crop(-drop)


def _by_group(reqs: Sequence[Request], keys: Sequence[Any],
              run: Callable[[Sequence[Request]], list[Response]]
              ) -> list[Response]:
    """`run` once per distinct key, on that key's requests in their original
    order, with the responses put back in place."""
    out: list[Response | None] = [None] * len(reqs)
    for key in dict.fromkeys(keys):
        idx = [i for i, k in enumerate(keys) if k == key]
        for j, resp in zip(idx, run([reqs[i] for i in idx]), strict=True):
            out[j] = resp
    return filled(out)


# per request: its index, prompt ids, answer ids, each answer's row in the
# flat list, and the number of rows it took
AnswerPlan = list[tuple[int, list[int], list[list[int]], list[int], int]]


def _answer_plan(prepared: Sequence[tuple[int, tuple[list[int],
                                                     list[list[int]]]]]
                 ) -> tuple[list[list[int]], AnswerPlan, list[tuple[int, int]]]:
    """The rows of every request in one flat list (`_answer_rows`), the
    plan, and each (row, position) a read needs: P - 1 + j for token j of
    each answer, P the prompt length."""
    flat: list[list[int]] = []
    plan: AnswerPlan = []
    for i, (p_ids, seqs) in prepared:
        nodes, which = _answer_rows(seqs)
        first = len(flat)
        flat.extend([*p_ids, *n] for n in nodes)
        plan.append((i, p_ids, seqs, [first + w for w in which], len(nodes)))
    reads = sorted({(f, len(p) - 1 + j) for _, p, seqs, rows, _ in plan
                    for s, f in zip(seqs, rows, strict=True)
                    for j in range(len(s))})
    return flat, plan, reads


def _answer_rows(seqs: Sequence[Sequence[int]]
                 ) -> tuple[list[list[int]], list[int]]:
    """The rows an answers read runs after the prompt, and the row of each
    answer.  The rows are the maximal elements of {a[:-1]} under the
    prefix order (HFBackend._answer_batch, "Forward rows"), longest first,
    and an answer's row is the first that begins with its a[:-1]."""
    nodes = sorted({tuple(s[:-1]) for s in seqs}, key=len, reverse=True)
    rows: list[tuple[int, ...]] = []
    for n in nodes:
        if not any(r[:len(n)] == n for r in rows):
            rows.append(n)
    which = [next(k for k, r in enumerate(rows)
                  if r[:len(s) - 1] == tuple(s[:-1])) for s in seqs]
    return [list(r) for r in rows], which


def _common_prefix(a: Sequence[int], b: Sequence[int]) -> int:
    """Length of the longest common prefix of two token-id sequences."""
    n = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        n += 1
    return n

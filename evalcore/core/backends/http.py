"""Chat-completions backends over raw httpx, one adapter per provider."""

from __future__ import annotations

import json
import math
import os
import threading
import time
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import httpx

from .base import (
    Backend,
    Fatal,
    JSONDict,
    Message,
    Request,
    Response,
    ToolSpec,
    Transient,
    answer_forms,
    answer_read,
    bos_problem,
    checked_open_prefix_problem,
    flat_forms,
    merge_params,
    open_prefix,
    positive_int,
    proper_prefix_problem,
    refuse_unread,
    require,
    valid_open_prefix_check,
)

# --- HTTP chat backends -----------------------------------------------------
# Raw httpx rather than a vendor SDK: a vendored copy has to be readable and
# runnable by someone who did not set up this environment, and adapters of a
# few dozen lines each are cheaper to audit than a pinned SDK.
#
# Messages arrive in the harness's neutral form (core/tools.py):
#   {"role": "system" | "user" | "assistant", "content": str}
#   {"role": "assistant", "content": str | None, "tool_calls": [...]}
#   {"role": "tool", "tool_call_id", "name", "content", "is_error"?}
# and model tool calls leave as meta["tool_calls"] = [{"id", "name",
# "arguments"}].  Wire formats were written against each provider's
# reference (2 Oct 2026), and calls are detected by their presence in the
# response, never by a finish-reason value.  Arguments that are not valid
# JSON are passed on as the raw string, so the tool refuses them as a
# model-side ToolInputError rather than the harness guessing.
#
# A provider may attach opaque data to a model turn that must come back
# verbatim: Gemini's `thoughtSignature` on functionCall parts (a missing
# one is a 400, found in a live run), Anthropic's thinking blocks.  The
# parser keeps the turn as meta["raw_turn"] = {flavour: raw}, the agent
# carries it on the assistant message, and the adapter of the SAME flavour
# echoes it unchanged instead of rebuilding the turn.


def _runs(messages: Sequence[Message]) -> list[tuple[str, Any]]:
    """Group consecutive tool messages: providers want all results of one
    assistant turn together."""
    out: list[tuple[str, Any]] = []
    buf: list[Message] = []
    for m in messages:
        if m["role"] == "tool":
            buf.append(m)
            continue
        if buf:
            out.append(("tool", buf))
            buf = []
        out.append((m["role"], m))
    if buf:
        out.append(("tool", buf))
    return out


def _json_args(raw: Any) -> Any:
    if isinstance(raw, Mapping):
        return dict(raw)
    try:
        val = json.loads(raw)
    except (TypeError, ValueError):
        return raw
    return val if isinstance(val, Mapping) else raw


def _split_system(messages: Sequence[Message]
                  ) -> tuple[str | None, list[tuple[str, Any]]]:
    """The system messages joined (None if there are none), and the rest
    grouped by `_runs`: Anthropic and Gemini take the system prompt as a
    separate field."""
    sys_msgs = [m["content"] for m in messages if m["role"] == "system"]
    rest = _runs([m for m in messages if m["role"] != "system"])
    return ("\n\n".join(sys_msgs) if sys_msgs else None), rest


def _args_object(call: Mapping[str, Any]) -> Any:
    """A call's arguments as the object Anthropic and Gemini require.  A raw
    string (arguments that were not valid JSON) is sent as {}."""
    return call["arguments"] if isinstance(call["arguments"], Mapping) else {}


def _gemini_id(call_id: Any) -> dict[str, Any]:
    """{"id": call_id} for an id the API issued, {} for a local
    "gemini-<k>" id, which must never be sent back."""
    return {} if str(call_id).startswith("gemini-") else {"id": call_id}


def _forced_tool(params: Mapping[str, Any], tools: Sequence[ToolSpec] | None,
                 who: str) -> str | None:
    """The tool the model must call, from params["tool_choice"] (a tool
    name), or None.  A forced call is how a structured answer is asked for
    (a judge's verdict): left to the model's choice, a reply in prose
    instead would be a parse failure on some rows only.  A name that is
    not among the request's tools is refused, since no reply could
    satisfy it."""
    name = params.get("tool_choice")
    if name is None:
        return None
    names = [t["name"] for t in tools or []]
    if name not in names:
        raise Fatal(f"{who}: tool_choice {name!r} is not one of the "
                    f"request's tools {names}")
    return str(name)


# each adapter sends exactly these params.  The forwarding code below reads
# the same sets, so the refusal and the body cannot drift apart
ANTHROPIC_SENT = frozenset({"max_tokens", "temperature", "top_p",
                            "stop_sequences", "tool_choice"})
OPENAI_SENT = frozenset({"temperature", "top_p", "seed", "logprobs",
                         "top_logprobs", "stop", "max_tokens", "tool_choice"})
GEMINI_SENT = frozenset({"temperature", "top_p", "max_tokens", "stop",
                         "tool_choice"})
# vLLM's OpenAI-compatible server also reads its own sampling params
VLLM_SENT = OPENAI_SENT | {"top_k", "min_p", "repetition_penalty"}


def _anthropic_adapter(model: str, messages: Sequence[Message],
                       params: Mapping[str, Any],
                       tools: Sequence[ToolSpec] | None = None
                       ) -> tuple[str, JSONDict]:
    refuse_unread(params, ANTHROPIC_SENT, "anthropic adapter")
    system, runs = _split_system(messages)
    msgs: list[JSONDict] = []
    for role, m in runs:
        if role == "tool":
            # one user message, tool_result blocks first (the API requires it)
            msgs.append({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": t["tool_call_id"],
                 "content": t["content"], **({"is_error": True}
                                             if t.get("is_error") else {})}
                for t in m]})
        elif role == "assistant" and (m.get("raw_turn") or {}).get("anthropic"):
            msgs.append({"role": "assistant",
                         "content": m["raw_turn"]["anthropic"]})
        elif role == "assistant" and m.get("tool_calls"):
            blocks = ([{"type": "text", "text": m["content"]}]
                      if m.get("content") else [])
            blocks += [{"type": "tool_use", "id": c["id"], "name": c["name"],
                        "input": _args_object(c)} for c in m["tool_calls"]]
            msgs.append({"role": "assistant", "content": blocks})
        else:
            msgs.append({"role": m["role"], "content": m["content"]})
    body = {"model": model,
            "max_tokens": require(params, "max_tokens", "anthropic"),
            "messages": msgs}
    if system is not None:
        body["system"] = system
    if tools:
        body["tools"] = [{"name": t["name"], "description": t["description"],
                          "input_schema": t["parameters"]} for t in tools]
    forced = _forced_tool(params, tools, "anthropic adapter")
    if forced is not None:
        body["tool_choice"] = {"type": "tool", "name": forced}
    body |= {k: params[k] for k in sorted(ANTHROPIC_SENT
                                          - {"max_tokens", "tool_choice"})
             if k in params}
    return "/v1/messages", body


def _anthropic_parse(js: Mapping[str, Any]) -> tuple[str, JSONDict]:
    blocks = js.get("content", [])
    text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
    calls = [{"id": b["id"], "name": b["name"], "arguments": b.get("input", {})}
             for b in blocks if b.get("type") == "tool_use"]
    u = js.get("usage", {})
    meta = {"in_tokens": u.get("input_tokens"),
            "out_tokens": u.get("output_tokens"),
            "stop_reason": js.get("stop_reason"),
            "truncated": js.get("stop_reason") == "max_tokens"}
    if calls:
        meta["tool_calls"] = calls
        meta["raw_turn"] = {"anthropic": blocks}
    return text, meta


def _openai_adapter(model: str, messages: Sequence[Message],
                    params: Mapping[str, Any],
                    tools: Sequence[ToolSpec] | None = None
                    ) -> tuple[str, JSONDict]:
    return _chat_completions(model, messages, params, tools, OPENAI_SENT,
                             "max_completion_tokens", "openai adapter")


def _vllm_adapter(model: str, messages: Sequence[Message],
                  params: Mapping[str, Any],
                  tools: Sequence[ToolSpec] | None = None
                  ) -> tuple[str, JSONDict]:
    """OpenAI Chat Completions as vLLM serves it, with its extra sampling
    params.  The budget goes as `max_tokens`, which every vLLM release
    reads (`max_completion_tokens` only the newer ones)."""
    return _chat_completions(model, messages, params, tools, VLLM_SENT,
                             "max_tokens", "vllm adapter")


def _chat_completions(model: str, messages: Sequence[Message],
                      params: Mapping[str, Any],
                      tools: Sequence[ToolSpec] | None, sent: frozenset[str],
                      budget: str, who: str) -> tuple[str, JSONDict]:
    refuse_unread(params, sent, who)
    msgs: list[JSONDict] = []
    for m in messages:
        if m["role"] == "tool":
            msgs.append({"role": "tool", "tool_call_id": m["tool_call_id"],
                         "content": m["content"]})
        elif m["role"] == "assistant" and m.get("tool_calls"):
            msgs.append({"role": "assistant", "content": m.get("content"),
                         "tool_calls": [
                             {"id": c["id"], "type": "function",
                              "function": {"name": c["name"],
                                           "arguments": c["arguments"]
                                           if isinstance(c["arguments"], str)
                                           else json.dumps(c["arguments"])}}
                             for c in m["tool_calls"]]})
        else:
            msgs.append({"role": m["role"], "content": m["content"]})
    body: JSONDict = {"model": model, "messages": msgs}
    if tools:
        body["tools"] = [{"type": "function",
                          "function": {"name": t["name"],
                                       "description": t["description"],
                                       "parameters": t["parameters"]}}
                         for t in tools]
    forced = _forced_tool(params, tools, who)
    if forced is not None:
        body["tool_choice"] = {"type": "function",
                               "function": {"name": forced}}
    body |= {k: params[k] for k in sorted(sent - {"max_tokens", "tool_choice"})
             if k in params}
    # OpenAI: `max_tokens` is deprecated in Chat Completions and rejected by
    # newer models (found live, 2 Oct).  `max_completion_tokens` replaces
    # it.  It also counts reasoning tokens, so on a reasoning model a small
    # budget can be spent before any visible text, and the row is then
    # `truncated`.
    if "max_tokens" in params:
        body[budget] = params["max_tokens"]
    return "/v1/chat/completions", body


def _openai_parse(js: Mapping[str, Any]) -> tuple[str | None, JSONDict]:
    ch = js["choices"][0]
    msg = ch.get("message", {})
    u = js.get("usage", {})
    meta = {"in_tokens": u.get("prompt_tokens"),
            "out_tokens": u.get("completion_tokens"),     # reasoning included
            "thinking_tokens": (u.get("completion_tokens_details") or {}
                                ).get("reasoning_tokens"),
            "stop_reason": ch.get("finish_reason"),
            "truncated": ch.get("finish_reason") == "length",
            "logprobs": ch.get("logprobs")}
    calls = [{"id": c["id"], "name": c["function"]["name"],
              "arguments": _json_args(c["function"].get("arguments"))}
             for c in msg.get("tool_calls") or [] if c.get("type") == "function"]
    if calls:
        meta["tool_calls"] = calls
    return msg.get("content", ""), meta


def _gemini_adapter(model: str, messages: Sequence[Message],
                    params: Mapping[str, Any],
                    tools: Sequence[ToolSpec] | None = None
                    ) -> tuple[str, JSONDict]:
    refuse_unread(params, GEMINI_SENT, "gemini adapter")
    system, runs = _split_system(messages)
    contents: list[JSONDict] = []
    for role, m in runs:
        if role == "tool":
            # function responses go back in a user turn, and `response`
            # must be an object, so the text is wrapped
            contents.append({"role": "user", "parts": [
                {"functionResponse": {
                    "name": t["name"],
                    "response": {"error" if t.get("is_error") else "result":
                                 t["content"]},
                    **_gemini_id(t["tool_call_id"])}}
                for t in m]})
        elif role == "assistant" and (m.get("raw_turn") or {}).get("gemini"):
            contents.append({"role": "model", "parts": m["raw_turn"]["gemini"]})
        elif role == "assistant":
            parts = [{"text": m["content"]}] if m.get("content") else []
            parts += [{"functionCall": {"name": c["name"],
                                        "args": _args_object(c),
                                        **_gemini_id(c["id"])}}
                      for c in m.get("tool_calls") or []]
            contents.append({"role": "model", "parts": parts})
        else:
            contents.append({"role": "user", "parts": [{"text": m["content"]}]})
    body: JSONDict = {"contents": contents}
    if system is not None:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    if tools:
        body["tools"] = [{"functionDeclarations": [
            {"name": t["name"], "description": t["description"],
             "parameters": t["parameters"]} for t in tools]}]
    forced = _forced_tool(params, tools, "gemini adapter")
    if forced is not None:
        body["toolConfig"] = {"functionCallingConfig": {
            "mode": "ANY", "allowedFunctionNames": [forced]}}
    gc ={dst: params[src] for src, dst in (
        ("temperature", "temperature"), ("top_p", "topP"),
        ("max_tokens", "maxOutputTokens"), ("stop", "stopSequences"))
        if src in params}
    if gc:
        body["generationConfig"] = gc
    return f"/v1beta/models/{model}:generateContent", body


def _gemini_out(u: Mapping[str, Any]) -> int | None:
    """Billed output tokens.  Gemini reports thinking apart from the reply
    (thoughtsTokenCount next to candidatesTokenCount) and bills both, while
    Anthropic's output_tokens and OpenAI's completion_tokens already include
    thinking.  Summing here gives out_tokens one meaning on every provider:
    what the call's output is billed as."""
    parts = [u.get("candidatesTokenCount"), u.get("thoughtsTokenCount")]
    if all(x is None for x in parts):
        return None
    return sum(x for x in parts if x is not None)


def _gemini_parse(js: Mapping[str, Any]) -> tuple[str, JSONDict]:
    # A blocked prompt is answered 200 with promptFeedback.blockReason and
    # no candidates.  Read as a reply it would be an ok row with text "",
    # i.e. a wrong answer.  It is a refusal of the request, and fatal because
    # resending the same prompt is blocked the same way.
    if not js.get("candidates"):
        reason = (js.get("promptFeedback") or {}).get("blockReason")
        raise Fatal(f"gemini blocked the prompt (blockReason={reason})"
                    if reason else "gemini reply has no candidates")
    cands = js["candidates"]
    parts = cands[0].get("content", {}).get("parts", [])
    u = js.get("usageMetadata", {})
    # the reference marks functionCall.id optional.  A call without one gets
    # a local id that is never sent back to the API
    calls = [{"id": p["functionCall"].get("id") or f"gemini-{k}",
              "name": p["functionCall"]["name"],
              "arguments": p["functionCall"].get("args", {})}
             for k, p in enumerate(parts) if "functionCall" in p]
    meta = {"in_tokens": u.get("promptTokenCount"),
            "out_tokens": _gemini_out(u),
            "thinking_tokens": u.get("thoughtsTokenCount"),
            "stop_reason": cands[0].get("finishReason"),
            "truncated": cands[0].get("finishReason") == "MAX_TOKENS"}
    if calls:
        meta["tool_calls"] = calls
        meta["raw_turn"] = {"gemini": parts}
    return "".join(p.get("text", "") for p in parts), meta


RATE_LIMIT_CUES = ("ratelimit", "rate-limit", "quota", "retry-after")


def _error_text(r: httpx.Response) -> str:
    """The provider's own error: status, message and a bounded dump of its
    details.  The details are where the actionable part lives (which quota,
    which field).  A 200-character cut lost them in the first live run."""
    try:
        err = r.json().get("error")
    except ValueError:
        err = None
    if not isinstance(err, Mapping):
        return f"HTTP {r.status_code}: {r.text[:2000]}"
    head = " ".join(str(err[k]) for k in ("status", "type") if err.get(k))
    out = f"HTTP {r.status_code}: {head + ': ' if head else ''}{err.get('message', '')}"
    if err.get("details"):
        out += f" | details: {json.dumps(err['details'])[:1500]}"
    return out


def _retry_after(r: httpx.Response) -> float | None:
    """Seconds the server asked to wait: the standard Retry-After header
    (seconds form), or a google.rpc.RetryInfo `retryDelay` such as "37s" in
    the error details.  The RetryInfo form follows Google's published
    error model, but it has not yet been seen in a live run."""
    h = r.headers.get("retry-after")
    if h:
        try:
            return float(h)
        except ValueError:
            pass                      # an HTTP-date: fall back to backoff
    try:
        details = r.json().get("error", {}).get("details", [])
    except (ValueError, AttributeError):
        return None
    for d in details if isinstance(details, list) else []:
        delay = d.get("retryDelay") if isinstance(d, Mapping) else None
        if isinstance(delay, str) and delay.endswith("s"):
            try:
                return float(delay[:-1])
            except ValueError:
                return None
    return None


# the flavours whose replies carry the top log probabilities of each
# generated token (logprobs, top_logprobs): an answers read is possible there
TOP_LOGPROB_FLAVOURS = frozenset({"openai", "vllm"})

ADAPTERS = {"anthropic": (_anthropic_adapter, _anthropic_parse),
            "openai": (_openai_adapter, _openai_parse),
            "gemini": (_gemini_adapter, _gemini_parse),
            "vllm": (_vllm_adapter, _openai_parse)}


# Per provider: the environment variable holding the API key, the API's
# base URL (a vLLM server has none: its URL is given), and how the key is
# sent.  Read-only: shared by every backend and embedder.
API_KEY_ENV = MappingProxyType({"anthropic": "ANTHROPIC_API_KEY",
                                "openai": "OPENAI_API_KEY",
                                "gemini": "GEMINI_API_KEY",
                                "vllm": "VLLM_API_KEY"})
BASE_URLS = MappingProxyType({"anthropic": "https://api.anthropic.com",
                              "openai": "https://api.openai.com",
                              "gemini": "https://generativelanguage.googleapis.com"})


def auth_headers(flavour: str, key: str) -> dict[str, str]:
    """The headers that carry API key `key` to provider `flavour`."""
    if flavour == "anthropic":
        return {"x-api-key": key, "anthropic-version": "2023-06-01"}
    if flavour == "gemini":
        return {"x-goog-api-key": key}
    return {"authorization": f"Bearer {key}"}


class HTTPBackend(Backend):
    """Thread-safe chat-completions client.  Classifies 408/409/429/5xx and
    transport errors as Transient and everything else as Fatal, so the retry
    policy is decided once here rather than at each call site.

    `answer_top_k = k` turns on a partial read of `Request.answers` for the
    flavours whose replies carry top log probabilities (openai, vllm):
    `_answers_call` documents it.  It is off by default, and refused for the
    other flavours."""

    name = "http"
    supports_tools = True
    BASES = BASE_URLS
    ENV = API_KEY_ENV

    def __init__(self, flavour: str = "anthropic", api_key: str | None = None,
                 base_url: str | None = None, timeout: float = 120.0,
                 extra_headers: Mapping[str, str] | None = None,
                 default_params: Mapping[str, Any] | None = None,
                 answer_top_k: int | None = None) -> None:
        import httpx
        if flavour not in ADAPTERS:
            raise ValueError(f"flavour must be one of {sorted(ADAPTERS)}")
        if flavour == "vllm" and self.name != "vllm":
            raise ValueError("flavour 'vllm' is VLLMBackend's: it keys on the "
                             "weights served, not on the URL")
        env = self.ENV[flavour]
        key = api_key or os.environ.get(env)
        headers = {"content-type": "application/json"}
        if flavour == "vllm":
            # a vLLM server started without --api-key reads no key
            if key:
                headers |= auth_headers(flavour, key)
        elif not key:
            raise Fatal(f"no API key: set ${env}")
        else:
            headers |= auth_headers(flavour, key)
        headers |= dict(extra_headers or {})
        self.flavour = flavour
        if answer_top_k is not None:
            if flavour not in TOP_LOGPROB_FLAVOURS:
                raise ValueError(f"answer_top_k needs top log probabilities, "
                                 f"which only {sorted(TOP_LOGPROB_FLAVOURS)} "
                                 f"return; the {flavour} adapter reads none")
            positive_int("answer_top_k", answer_top_k)
        self.answer_top_k = answer_top_k
        self.supports_answers = answer_top_k is not None
        if base_url is None and flavour not in self.BASES:
            raise ValueError(f"flavour {flavour!r} needs a base_url")
        self.base_url = base_url or self.BASES[flavour]
        self.default_params = dict(default_params or {})
        self.adapt, self.parse = ADAPTERS[flavour]
        # rate-limit headers of the latest response, verbatim, for
        # calibration, replaced (not merged) on every response
        self.last_rate_limits: dict[str, str] = {}
        self._client_args: dict[str, Any] = {
            "base_url": self.base_url, "headers": headers, "timeout": timeout}
        self._client_lock = threading.Lock()
        self.client = httpx.Client(**self._client_args)

    def _http(self) -> Any:
        """The client, reopened if `close` closed it: `execute` closes its
        backend at the end, and the same backend may run again in this
        process (a retry of the error rows, a notebook re-run, several
        shards in one loop).  Without the reopen, every later call would
        fail."""
        import httpx
        with self._client_lock:
            if self.client.is_closed:
                self.client = httpx.Client(**self._client_args)
            return self.client

    def identity(self) -> dict[str, Any]:
        # extra_headers are left out on purpose: they carry auth and
        # tracing, and keying on them would re-run a sweep for a new key.
        return {**self._base_identity(), "flavour": self.flavour,
                "base_url": self.base_url, **self._answer_identity()}

    def refusal(self, req: Request) -> str | None:
        base = super().refusal(req)
        if base is not None or req.answers is None:
            return base
        extra = sorted(set(req.params) - {"model"})
        if extra:
            return (f"an answers read sends its own params; the request sets "
                    f"{extra} (only 'model' is read)")
        if req.tools:
            return "an answers read sends no tools"
        return None

    def _post(self, path: str, body: JSONDict) -> tuple[Any, float]:
        """POST `body`, record the rate-limit headers, classify errors;
        the reply's JSON and the latency."""
        import httpx
        t0 = time.perf_counter()
        try:
            r = self._http().post(path, json=body)
        except httpx.HTTPError as exc:
            raise Transient(f"transport: {exc}") from exc
        dt = time.perf_counter() - t0
        self.last_rate_limits = {k: v for k, v in r.headers.items()
                                 if any(c in k.lower() for c in RATE_LIMIT_CUES)}
        _raise_for_status(r)
        return r.json(), dt

    def complete(self, req: Request) -> Response:
        if req.answers is not None:
            return self._answers_call(req)
        params = merge_params(self.default_params, req.params)
        model = require(params, "model", self.flavour)
        params.pop("model")
        path, body = self.adapt(model, req.messages, params, req.tools)
        js, dt = self._post(path, body)
        text, meta = self.parse(js)
        return Response(req.unit_id, text=text,
                        meta={**meta, "latency_s": dt, "backend": self.flavour,
                              "model": model})

    def _answers_call(self, req: Request) -> Response:
        r"""A partial forced-choice read from the provider's top-k log
        probabilities of the first reply token.

        One call with max_tokens = 1, logprobs on and top_logprobs = k.
        A form f (an answer given as a string is its one form) is read when
        exactly one of the k listed tokens has text f: then log P(f) is that
        token's log probability, the probability that the reply begins with
        that token.  Otherwise it is None, never imputed, and so is the
        answer whose class holds f (`answer_read`).  Below, "answer" means
        a form.  An answer longer than one token is never read this way,
        whatever its first token, nor is a one-token answer outside the top
        k.  Two answers are two distinct first tokens, so their events are
        disjoint even when one text is a prefix of the other ("1", "10"):
        "1" counts every reply that begins with the token "1", whatever
        follows, as HFBackend's read does.  A provider whose tokenizer
        splits a differently from how a model would write it puts that mass
        outside the read, as HFBackend's read does.  `answer_read` gives
        mass, leakage and law; with any answer unread the mass is a lower
        bound and the law None.  `answer_top` lists the k tokens and their
        log p: the k-th is an upper bound on the first-token log p of every
        token not listed.

        The call samples at temperature 1 with every truncation off (top_p
        1; on vLLM also top_k -1, min_p 0 and repetition_penalty 1, which a
        vLLM server would otherwise fill from the model's generation_config:
        Qwen ships top_k 20, top_p 0.8).  There the log probabilities a
        provider reports before and after its sampling transforms coincide
        (vLLM can report either; OpenAI does not say which): both are
        log softmax(z).  vLLM reads top_k -1 as off in every release (0 in
        the newer ones too).  The sampled token itself is not used.  Only
        `model` is read from the request params, and the backend's defaults
        (a generation budget) do not apply."""
        assert self.answer_top_k is not None, "refusal() checks this"
        model = require(merge_params(self.default_params, req.params),
                        "model", self.flavour)
        sent: dict[str, Any] = {
            "max_tokens": 1, "temperature": 1.0, "top_p": 1.0,
            "logprobs": True, "top_logprobs": self.answer_top_k}
        if self.flavour == "vllm":
            sent |= {"top_k": -1, "min_p": 0.0, "repetition_penalty": 1.0}
        path, body = self.adapt(model, req.messages, sent, None)
        js, dt = self._post(path, body)
        _, meta = self.parse(js)
        content = (meta.get("logprobs") or {}).get("content") or []
        if not content or not content[0].get("top_logprobs"):
            raise Fatal("the reply has no top_logprobs for its first token")
        top = content[0]["top_logprobs"]
        logp: list[float | None] = []
        forms = answer_forms(req.answers or ())
        for a in flat_forms(forms):
            hits = [float(t["logprob"]) for t in top if t["token"] == a]
            if len(hits) > 1:
                raise Fatal(f"{len(hits)} of the top tokens have the text of "
                            f"answer {a!r}")
            logp.append(hits[0] if hits else None)
        return Response(req.unit_id, text=None, meta={
            **answer_read(logp, forms),
            "answer_top": {"tokens": [t["token"] for t in top],
                           "logp": [float(t["logprob"]) for t in top]},
            "in_tokens": meta.get("in_tokens"), "truncated": False,
            "latency_s": dt, "backend": self.flavour, "model": model})

    def close(self) -> None:
        self.client.close()


class VLLMBackend(HTTPBackend):
    """A model served by vLLM's OpenAI-compatible server (`vllm serve`).

    The request key holds what is served, not where.  A cluster gives the
    server a new address on every launch (a pod IP, a node name), and
    keying on the URL would discard the cache each time.  The identity is
    instead the server's own account of its models (`GET /v1/models`: each
    served name, the weights it was loaded from, its context length), read
    once when `identity()` is first called, which `execute` does before
    touching any file.  An unreachable server is refused there.

    `revision` names the weights' revision (a git commit of the model
    repository, a checkpoint step).  vLLM does not report it, so two
    revisions of one repository have one identity unless `revision` is
    given.  It
    has no default: pass None to state that the weights are fixed by their
    path alone.

    Greedy decoding is not bitwise reproducible across runs: vLLM batches
    concurrent requests together, and the kernels' reduction order depends
    on the batch.  The cache makes the first response canonical.

    An answer prefix.  Messages ending in an assistant message
    (`open_prefix`) are sent with continue_final_message true and
    add_generation_prompt false, so the server renders the final message
    open and the reply continues it, as HFBackend renders it.  A prefix
    that ends in whitespace or is empty is refused (`open_prefix_problem`)
    on every request, or with open_prefix_check="answers" on answers reads
    only, and the request's key says the prefix was open (`key_context`).

    `prompt_answers=True` reads `Request.answers` exactly, from prompt log
    probabilities (`_prompt_answers_call`), in place of the partial top-k
    read of `answer_top_k`; the two are exclusive.

    Measured on vLLM 0.11.0, CPU build (macOS arm64), Qwen2.5-0.5B-Instruct
    in float32, 8 Dec 2026: the prompt log probabilities agree with a
    direct transformers forward to 1.1e-4.  With prefix caching on (the
    default), the generated token's values do not: identical requests gave
    log P(" B") = -0.83, then -1.28, against -0.75 from the forward.  With
    --no-enable-prefix-caching they agreed exactly and repeated.  The
    `answer_top_k` read and the log probabilities of generated text use
    those values, so on such a server they need prefix caching off."""

    name = "vllm"

    def __init__(self, base_url: str, *, revision: str | None,
                 api_key: str | None = None, timeout: float = 120.0,
                 extra_headers: Mapping[str, str] | None = None,
                 default_params: Mapping[str, Any] | None = None,
                 answer_top_k: int | None = None,
                 prompt_answers: bool = False,
                 open_prefix_check: str = "all") -> None:
        if prompt_answers and answer_top_k is not None:
            raise ValueError("prompt_answers reads every answer exactly, "
                             "answer_top_k partially: give one")
        super().__init__("vllm", api_key=api_key, base_url=base_url,
                         timeout=timeout, extra_headers=extra_headers,
                         default_params=default_params,
                         answer_top_k=answer_top_k)
        self.revision = revision
        self.prompt_answers = prompt_answers
        self.open_prefix_check = valid_open_prefix_check(open_prefix_check)
        self.supports_answers = prompt_answers or answer_top_k is not None
        self._served: list[dict[str, Any]] | None = None
        self._bos: dict[str, int | None] = {}
        chat = self.adapt

        def adapt(model: str, messages: Sequence[Message],
                  params: Mapping[str, Any],
                  tools: Sequence[ToolSpec] | None = None
                  ) -> tuple[str, JSONDict]:
            path, body = chat(model, messages, params, tools)
            return path, {**body, **_open_flags(messages)}

        self.adapt = adapt

    def served(self) -> list[dict[str, Any]]:
        """The server's models (`GET /v1/models`), read once: name, the
        weights it loaded (`root`), the base of an adapter (`parent`) and
        the context length, sorted by name."""
        import httpx
        with self._client_lock:
            if self._served is not None:
                return self._served
        try:
            r = self._http().get("/v1/models")
        except httpx.HTTPError as exc:
            raise Fatal(f"vLLM server at {self.base_url} unreachable: "
                        f"{exc}") from exc
        _raise_for_status(r)
        models = sorted(({"id": m["id"], "root": m.get("root"),
                          "parent": m.get("parent"),
                          "max_model_len": m.get("max_model_len")}
                         for m in r.json()["data"]), key=lambda m: m["id"])
        if not models:
            raise Fatal(f"vLLM server at {self.base_url} serves no model")
        with self._client_lock:
            self._served = models
        return models

    def identity(self) -> dict[str, Any]:
        return {**self._base_identity(), "served": self.served(),
                "revision": self.revision, **self._answer_identity(),
                **({"prompt_answers": True} if self.prompt_answers else {})}

    def key_context(self, req: Request) -> dict[str, Any] | None:
        """A request ending in an assistant message is sent as an open
        prefix, so its key says so (as HFBackend's)."""
        return ({"assistant_prefix": "open"} if open_prefix(req.messages)
                else None)

    def refusal(self, req: Request) -> str | None:
        base = super().refusal(req) or checked_open_prefix_problem(
            req, self.open_prefix_check)
        if base is not None:
            return base
        model = merge_params(self.default_params, req.params).get("model")
        names = [m["id"] for m in self.served()]
        if model not in names:
            return f"model {model!r} is not served here (serving {names})"
        return None

    def complete(self, req: Request) -> Response:
        if req.answers is not None and self.prompt_answers:
            return self._prompt_answers_call(req)
        return super().complete(req)

    def _prompt_answers_call(self, req: Request) -> Response:
        r"""The forced-choice read of `req.answers` from the server's prompt
        log probabilities: exact, over the full vocabulary, for answers of
        any length, as HFBackend's read.

        1. The prompt's token ids: POST /tokenize with the messages, the
           server's own chat template (the open prefix as in `adapt`), no
           special tokens beyond the template's.
        2. The prompt's text: POST /detokenize of those ids.
        3. Each form f (an answer given as a string is its one form): POST
           /tokenize of text + f with no special tokens added.  Refused
           unless those ids begin with the prompt's and add at least one
           (f begins on a token boundary), and unless POST /detokenize of
           them gives text + f back.  These are HFBackend's per-form
           checks (`_form_ids`), on the server's tokenizer.  Refused also
           when one form's ids are a proper prefix of another's
           (`proper_prefix_problem`).
        4. One POST /v1/completions with every prompt + f as token ids,
           max_tokens 1 and prompt_logprobs 0: at each prompt position
           vLLM returns the log probability of the token actually there
           (and its rank).  Then

               log P(f) = sum_j log p(f_j | prompt, f_<j)

           over f's positions, and `answer_read` gives log P(a), the mass,
           the leakage and the law.

        The prompt's BOS is checked as HFBackend checks it (`bos_problem`),
        with the BOS learnt from the tokenizer (`_added_bos`): a tokenizer
        that adds none to plain text has no BOS to check.

        Prompt log probabilities skip the sampling processors (vLLM's
        logprobs_mode docs: raw and processed modes yield identical
        prompt log probabilities), so they are log softmax of the model's
        logits whatever the sampling params.  A server started with
        --logprobs-mode raw_logits or processed_logits returns logits
        instead.  The same call asks for the generated token's top
        log probabilities, and the read is refused unless they sum to at
        most 1 (`_check_log_probabilities`), and unless every answer
        token's value is at most 0.  The sampled token is not used.  Only
        `model` is read from the request params.

        Cost.  Per request: two /tokenize calls once per model (the BOS),
        then 2 + 2F calls for F forms, in series, and F prompts in the
        completions call, each prefilled in full.  HFBackend runs one row
        per maximal node of the forms' prefix tree instead.  Measure the
        time per request before a large sweep."""
        model = require(merge_params(self.default_params, req.params),
                        "model", self.flavour)
        _, chat = self.adapt(model, req.messages, {}, None)
        t0 = time.perf_counter()
        tok, _ = self._post("/tokenize", {
            "model": model, "messages": chat["messages"],
            **_open_flags(req.messages), "add_special_tokens": False})
        p_ids = [int(t) for t in tok["tokens"]]
        if not p_ids:
            raise Fatal("an answers read needs a non-empty prompt")
        bos = self._added_bos(model)
        problem = bos_problem(p_ids, bos, bos is not None)
        if problem is not None:
            raise Fatal(problem)
        text = self._detokenize(model, p_ids)
        names = flat_forms(answer_forms(req.answers or ()))
        n = len(p_ids)
        seqs = []
        for f in names:
            js, _ = self._post("/tokenize", {
                "model": model, "prompt": text + f,
                "add_special_tokens": False})
            ids = [int(t) for t in js["tokens"]]
            if ids[:n] != p_ids or len(ids) == n:
                raise Fatal(f"answer {f!r} does not begin on a token boundary "
                            f"after the prompt: prompt + answer tokenises "
                            f"across the join")
            back = self._detokenize(model, ids)
            if back != text + f:
                raise Fatal(f"answer {f!r} tokenises to {ids[n:]}, which "
                            f"decodes back as {back[len(text):]!r}")
            seqs.append(ids[n:])
        problem = proper_prefix_problem(names, seqs)
        if problem is not None:
            raise Fatal(problem)
        js, _ = self._post("/v1/completions", {
            "model": model, "prompt": [p_ids + s for s in seqs],
            "max_tokens": 1, "temperature": 1.0, "prompt_logprobs": 0,
            "logprobs": LOGPROB_CHECK_K})
        choices = sorted(js["choices"], key=lambda c: c["index"])
        if [c["index"] for c in choices] != list(range(len(seqs))):
            raise Fatal(f"{len(choices)} choices for {len(seqs)} prompts")
        logp: list[float | None] = []
        for f, s, c in zip(names, seqs, choices, strict=True):
            _check_log_probabilities(f, c)
            plp = c.get("prompt_logprobs")
            if plp is None or len(plp) != n + len(s):
                raise Fatal(f"answer {f!r}: no prompt log probabilities for "
                            f"its {n + len(s)} prompt tokens")
            terms = []
            for j, t in enumerate(s):
                entry = (plp[n + j] or {}).get(str(t))
                if entry is None:
                    raise Fatal(f"answer {f!r}: the server did not report "
                                f"token {t} at position {n + j}")
                lp = float(entry["logprob"])
                if lp > 0:
                    raise Fatal(f"answer {f!r}: prompt log probability {lp} "
                                f"> 0 is a logit; start the server with the "
                                f"default --logprobs-mode")
                terms.append(lp)
            logp.append(math.fsum(terms))
        dt = time.perf_counter() - t0
        return Response(req.unit_id, text=None, meta={
            **answer_read(logp, answer_forms(req.answers or ())),
            "answer_ids": seqs, "n_prompt": n, "truncated": False,
            "latency_s": dt, "backend": self.flavour, "model": model})

    def _added_bos(self, model: str) -> int | None:
        """The token the server's tokenizer adds before plain text (its
        BOS), or None when it adds none: /tokenize of "x" with and without
        special tokens, read once per model."""
        with self._client_lock:
            if model in self._bos:
                return self._bos[model]
        ids = {}
        for special in (True, False):
            js, _ = self._post("/tokenize", {"model": model, "prompt": "x",
                                             "add_special_tokens": special})
            ids[special] = [int(t) for t in js["tokens"]]
        added = ids[True][:len(ids[True]) - len(ids[False])]
        if ids[True][len(added):] != ids[False] or len(added) > 1:
            raise Fatal(f"the tokenizer's special tokens around plain text "
                        f"are not one leading BOS: {ids[True]} with, "
                        f"{ids[False]} without")
        bos = added[0] if added else None
        with self._client_lock:
            self._bos[model] = bos
        return bos

    def _detokenize(self, model: str, ids: Sequence[int]) -> str:
        js, _ = self._post("/detokenize", {"model": model, "tokens": list(ids)})
        return str(js["prompt"])


# top log probabilities of the one generated token that the answers read
# asks for, to check that the server reports log probabilities
LOGPROB_CHECK_K = 5


def _check_log_probabilities(form: str, choice: Mapping[str, Any]) -> None:
    """Refuse a reply whose values are not log probabilities.  A server
    started with --logprobs-mode raw_logits or processed_logits returns
    logits in their place.  The generated token's top LOGPROB_CHECK_K
    values must satisfy sum exp <= 1, which log probabilities do and
    logits, whose largest is typically well above 0, do not."""
    lp = choice.get("logprobs") or {}
    tops = lp.get("top_logprobs") or []
    if not tops or not tops[0]:
        raise Fatal(f"answer {form!r}: no top log probabilities for the "
                    f"generated token, so the reply cannot be checked to "
                    f"hold log probabilities")
    vals = [float(v) for v in tops[0].values()]
    top = max(vals)
    total = top + math.log(math.fsum(math.exp(v - top) for v in vals))
    if total > 1e-6:
        raise Fatal(f"answer {form!r}: the generated token's top values sum "
                    f"to exp({total:.3g}) > 1, so they are logits, not log "
                    f"probabilities; start the server with the default "
                    f"--logprobs-mode")


def _open_flags(messages: Sequence[Message]) -> JSONDict:
    """vLLM's chat-template flags: an open prefix (`open_prefix`) continues
    the final message (continue_final_message, without the generation
    prompt, which vLLM refuses together with it)."""
    return ({"add_generation_prompt": False, "continue_final_message": True}
            if open_prefix(messages) else {})


def _raise_for_status(r: Any) -> None:
    """408, 409, 429 and 5xx are worth retrying (Transient, honouring
    Retry-After).  Any other 4xx is the request's fault (Fatal)."""
    if r.status_code in (408, 409, 429) or r.status_code >= 500:
        raise Transient(_error_text(r), retry_after=_retry_after(r))
    if r.status_code >= 400:
        raise Fatal(_error_text(r))

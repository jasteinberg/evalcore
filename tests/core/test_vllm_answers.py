"""VLLMBackend: an open answer prefix, and the exact answers read from
prompt log probabilities, against a scripted vLLM server.

The script's tokenizer writes one token per character (id = ord(c)), each
chat marker as one token, and the merge ":A" as one token (so a bare "A"
after "Answer:" is off a token boundary).  Its template renders a user turn
"<u>text</u>", an assistant turn "<a>text</u>", the generation prompt
"<a>", and with continue_final_message the final assistant turn open,
"<a>text".  The log probability of each prompt token is read from LP by the
token before it.  Every expected value is computed by hand from LP."""

from __future__ import annotations

import json
import math
from typing import Any

import pytest

from evalcore import Fatal, Request, VLLMBackend
from evalcore.core.backends import request_key

httpx = pytest.importorskip("httpx")

from support.http import vllm_server  # noqa: E402

SPECIAL = {"<u>": 2001, "</u>": 2002, "<a>": 2003}
MERGES = {":A": 1001}
PIECES = {**SPECIAL, **MERGES}
TEXT_OF = {v: k for k, v in PIECES.items()}

# P(token | the token before it); every other pair has P = 0.001
P = {(":", " "): 0.6, (" ", "A"): 0.5, (" ", "B"): 0.3, (" ", "1"): 0.1,
     (" ", "4"): 0.05, ("1", "0"): 0.4}
DEFAULT_P = 0.001

PREFIXED = [{"role": "user", "content": "Pick A or B."},
            {"role": "assistant", "content": "Answer:"}]


def encode(text: str) -> list[int]:
    ids, i = [], 0
    while i < len(text):
        piece = next((p for p in PIECES if text.startswith(p, i)), None)
        if piece is not None:
            ids.append(PIECES[piece])
            i += len(piece)
        else:
            ids.append(ord(text[i]))
            i += 1
    return ids


def decode(ids: list[int]) -> str:
    return "".join(TEXT_OF.get(t, chr(t) if t < 2000 else "") for t in ids)


def render(messages: list[dict], add_generation_prompt: bool,
           continue_final_message: bool) -> str:
    assert not (add_generation_prompt and continue_final_message)
    out = []
    for k, m in enumerate(messages):
        tag = "<u>" if m["role"] == "user" else "<a>"
        last_open = continue_final_message and k == len(messages) - 1
        out.append(tag + m["content"] + ("" if last_open else "</u>"))
    return "".join(out) + ("<a>" if add_generation_prompt else "")


def lp(prev: int, tok: int, sign: float = 1.0) -> float:
    key = (TEXT_OF.get(prev, chr(prev)), TEXT_OF.get(tok, chr(tok)))
    return sign * math.log(P.get(key, DEFAULT_P))


def server(sign: float = 1.0):
    """The handler for every path but /v1/models.  `sign` = -1 reports
    each log probability negated (as a positive logit would be)."""
    def handle(req: Any) -> Any:
        body = json.loads(req.content)
        path = req.url.path
        if path == "/tokenize" and "messages" in body:
            text = render(body["messages"],
                          body.get("add_generation_prompt", True),
                          body.get("continue_final_message", False))
            ids = encode(text)
        elif path == "/tokenize":
            ids = encode(body["prompt"])
        elif path == "/detokenize":
            return httpx.Response(200, json={"prompt": decode(body["tokens"])})
        elif path == "/v1/completions":
            return httpx.Response(200, json={"choices": [
                {"index": k, "text": "x", "prompt_logprobs": [None] + [
                    {str(p[i]): {"logprob": lp(p[i - 1], p[i], sign),
                                 "rank": 1}} for i in range(1, len(p))]}
                for k, p in enumerate(body["prompt"])]})
        else:
            return httpx.Response(200, json={
                "choices": [{"finish_reason": "stop", "message": {
                    "role": "assistant", "content": "hi"}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1}})
        return httpx.Response(200, json={"tokens": ids, "count": len(ids),
                                         "max_model_len": 4096})
    return handle


def backend(sign: float = 1.0) -> tuple[VLLMBackend, list[Any]]:
    return vllm_server(handler=server(sign), prompt_answers=True)


# --- the open prefix ---------------------------------------------------------

def test_a_final_assistant_message_is_sent_open_and_keyed_so():
    be, seen = vllm_server()
    be.complete(Request("u", PREFIXED, {}))
    body = json.loads(seen[-1].content)
    assert (body["continue_final_message"], body["add_generation_prompt"]) \
        == (True, False)
    closed = Request("u", PREFIXED[:1], {})
    be.complete(closed)
    assert "continue_final_message" not in json.loads(seen[-1].content)
    assert be.key_context(Request("u", PREFIXED, {})) == \
        {"assistant_prefix": "open"}
    assert be.key_context(closed) is None


def test_a_prefix_ending_in_whitespace_is_refused():
    be, _ = vllm_server()
    req = Request("u", [PREFIXED[0], {"role": "assistant",
                                      "content": "Answer: "}], {})
    assert "ends in whitespace" in be.refusal(req)


# --- the answers read from prompt log probabilities --------------------------

def test_one_token_answers_after_an_open_prefix():
    """log P(" A") = log P(" " | ":") + log P("A" | " ") = log(0.6 * 0.5);
    " B" = log(0.6 * 0.3).  Mass 0.48, law (0.625, 0.375)."""
    be, seen = backend()
    r = be.complete(Request("u", PREFIXED, {}, answers=[" A", " B"]))
    assert r.ok, r.error
    assert r.meta["answer_logp"] == pytest.approx(
        [math.log(0.6 * 0.5), math.log(0.6 * 0.3)], abs=1e-12)
    assert r.meta["answer_mass"] == pytest.approx(0.48, abs=1e-12)
    assert r.meta["answer_law"] == pytest.approx([0.625, 0.375], abs=1e-12)
    first = json.loads(next(q for q in seen
                            if q.url.path == "/tokenize").content)
    assert first["continue_final_message"] is True
    assert first["add_generation_prompt"] is False


def test_answers_of_several_tokens_sum_their_factors():
    """" 4": log(0.6 * 0.05).  " 10": log(0.6 * 0.1 * 0.4)."""
    be, _ = backend()
    r = be.complete(Request("u", PREFIXED, {}, answers=[" 4", " 10"]))
    assert r.ok, r.error
    assert r.meta["answer_logp"] == pytest.approx(
        [math.log(0.6 * 0.05), math.log(0.6 * 0.1 * 0.4)], abs=1e-12)
    assert r.meta["answer_ids"] == [[32, 52], [32, 49, 48]]


def test_a_class_of_forms_sums_its_forms():
    """("A", " A") would be refused ("A" merges with the colon), so the
    class is (" A", " 1"): P = 0.6 * 0.5 + 0.6 * 0.1."""
    be, _ = backend()
    r = be.complete(Request("u", PREFIXED, {}, answers=[(" A", " 1"), " B"]))
    assert r.ok, r.error
    assert r.meta["answer_logp"][0] == pytest.approx(
        math.log(0.6 * 0.5 + 0.6 * 0.1), abs=1e-12)


@pytest.mark.parametrize("answers, needle", [
    (["A", "B"], "token boundary"),             # ":A" is one token
    ([" 1", " 10"], "proper prefix")])
def test_forms_the_read_cannot_take_are_refused(answers, needle):
    be, _ = backend()
    with pytest.raises(Fatal, match=needle):
        be.complete(Request("u", PREFIXED, {}, answers=answers))


def test_a_logit_in_place_of_a_log_probability_is_refused():
    be, _ = backend(sign=-1.0)
    with pytest.raises(Fatal, match="logprobs-mode"):
        be.complete(Request("u", PREFIXED, {}, answers=[" A", " B"]))


def test_the_two_reads_are_exclusive_and_the_key_names_the_read():
    with pytest.raises(ValueError, match="give one"):
        VLLMBackend("http://x", revision=None, answer_top_k=5,
                    prompt_answers=True)
    exact, _ = backend()
    plain, _ = vllm_server()
    req = Request("u", PREFIXED, {"model": "qwen"}, answers=[" A", " B"])
    assert exact.identity()["prompt_answers"] is True
    assert "prompt_answers" not in plain.identity()
    assert request_key(req, 0, exact) != request_key(req, 0, plain)

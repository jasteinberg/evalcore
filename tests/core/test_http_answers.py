"""The partial answers read over an API (HTTPBackend / VLLMBackend with
answer_top_k) against a scripted server, and the law from sampled replies.

Expected values are the scripted log probabilities and hand counts."""

from __future__ import annotations

import json
import math

import pytest

from evalcore import HTTPBackend, Request, sampled_answer_law

httpx = pytest.importorskip("httpx")

from support.http import mock_http, vllm_server  # noqa: E402

Q = [{"role": "user", "content": "Pick a number."}]
TOP = [("1", 0.5), ("4", 0.2), (" 4", 0.1), ("To", 0.05)]


def reply(top=TOP):
    return {"choices": [{"finish_reason": "length",
                         "message": {"role": "assistant", "content": "1"},
                         "logprobs": {"content": [{
                             "token": top[0][0], "logprob": math.log(top[0][1]),
                             "top_logprobs": [{"token": t, "logprob": math.log(p)}
                                              for t, p in top]}]}}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 1}}


def backend(k=4, top=TOP):
    return mock_http("openai", lambda r: httpx.Response(200, json=reply(top)),
                     default_params={"model": "m", "max_tokens": 64},
                     answer_top_k=k)


def test_every_answer_in_the_top_k_gives_the_full_read():
    be, seen = backend()
    r = be.complete(Request("u", Q, answers=["4", "1"]))
    assert r.meta["answer_logp"] == pytest.approx([math.log(0.2), math.log(0.5)])
    assert r.meta["answer_mass"] == pytest.approx(0.7)
    assert r.meta["answer_law"] == pytest.approx([2 / 7, 5 / 7])
    assert r.meta["answer_complete"] is True
    assert r.meta["answer_top"]["tokens"] == ["1", "4", " 4", "To"]
    body = json.loads(seen[0].content)
    # its own params: one token at temperature 1, the backend's budget unused
    assert body["max_completion_tokens"] == 1 and body["temperature"] == 1.0
    assert body["logprobs"] is True and body["top_logprobs"] == 4
    assert "max_tokens" not in body and body["model"] == "m"


def test_an_answer_outside_the_top_k_is_none_and_the_law_is_withheld():
    be, _ = backend()
    r = be.complete(Request("u", Q, answers=["4", "5", "12"]))
    assert r.meta["answer_logp"][0] == pytest.approx(math.log(0.2))
    assert r.meta["answer_logp"][1:] == [None, None]
    assert r.meta["answer_complete"] is False
    assert r.meta["answer_mass"] == pytest.approx(0.2)        # a lower bound
    assert r.meta["answer_law"] is None


def test_none_read_gives_zero_mass_not_an_error():
    be, _ = backend()
    r = be.complete(Request("u", Q, answers=["7", "8"]))
    assert r.meta["answer_mass"] == 0.0 and r.meta["answer_law"] is None


def test_the_space_is_part_of_the_answer():
    be, _ = backend()
    r = be.complete(Request("u", Q, answers=[" 4", "To"]))
    assert r.meta["answer_logp"] == pytest.approx([math.log(0.1),
                                                   math.log(0.05)])


def test_refusals():
    be, _ = backend()
    assert "only 'model'" in be.refusal(
        Request("u", Q, {"temperature": 0.0}, answers=["4", "5"]))
    # distinct first tokens are disjoint events, as in HFBackend
    assert be.refusal(Request("u", Q, answers=["1", "12"])) is None
    assert "string" in be.refusal(Request("u", Q, answers="AB"))
    assert be.refusal(Request("u", Q, {"model": "m"}, answers=["4", "5"])) \
        is None
    plain, _ = mock_http("openai", lambda r: httpx.Response(200, json=reply()))
    assert "supports_answers is False" in plain.refusal(
        Request("u", Q, answers=["4", "5"]))


def test_only_flavours_with_log_probabilities_take_answer_top_k(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    with pytest.raises(ValueError, match="top log probabilities"):
        HTTPBackend("anthropic", answer_top_k=5)
    with pytest.raises(ValueError, match="int >= 1"):
        HTTPBackend("openai", answer_top_k=0)
    on = HTTPBackend("openai", answer_top_k=5)
    off = HTTPBackend("openai")
    assert on.supports_answers and not off.supports_answers
    assert on.identity() == {**off.identity(), "answer_top_k": 5}


def test_a_reply_without_top_logprobs_fails_loudly():
    from evalcore import Fatal
    be, _ = mock_http("openai", lambda r: httpx.Response(200, json={
        "choices": [{"finish_reason": "length",
                     "message": {"role": "assistant", "content": "1"}}]}),
        answer_top_k=4)
    with pytest.raises(Fatal, match="no top_logprobs"):
        be.complete(Request("u", Q, answers=["4", "5"]))


def test_vllm_reads_answers_and_sends_max_tokens():
    be, seen = vllm_server(reply=reply(), answer_top_k=4)
    assert be.identity()["answer_top_k"] == 4
    r = be.complete(Request("u", Q, answers=["4", "1"]))
    assert r.meta["answer_mass"] == pytest.approx(0.7)
    body = json.loads(seen[-1].content)
    assert body["max_tokens"] == 1 and body["top_logprobs"] == 4
    assert body["model"] == "qwen"


# --- the law from sampled replies -----------------------------------------

def first_word(r):
    w = r.split()[0] if r.split() else ""
    return w if w in {"4", "5"} else None


def test_sampled_law_by_hand():
    replies = ["4", "4 is it", "5", "To be honest, 4", "", "5."]
    out = sampled_answer_law(replies, ["4", "5"], first_word)
    # parsed: "4", "4", "5"; "To", "" and "5." are not
    assert out == {"n": 6, "counts": [2, 1], "n_parsed": 3,
                   "parsed_share": 0.5, "law": [2 / 3, 1 / 3]}


def test_sampled_law_with_nothing_parsed_and_bad_inputs():
    assert sampled_answer_law(["x"], ["4", "5"], first_word)["law"] is None
    with pytest.raises(ValueError, match="neither None"):
        sampled_answer_law(["7"], ["4", "5"], lambda r: r)
    with pytest.raises(ValueError, match="at least two"):
        sampled_answer_law(["4"], ["4"], first_word)
    with pytest.raises(ValueError, match="no replies"):
        sampled_answer_law([], ["4", "5"], first_word)


def test_vllm_turns_every_truncation_off():
    """vLLM fills unset sampling params from the model's generation_config
    (Qwen: top_k 20, top_p 0.8); the read sends each one neutral."""
    be, seen = vllm_server(reply=reply(), answer_top_k=4)
    be.complete(Request("u", Q, answers=["4", "1"]))
    body = json.loads(seen[-1].content)
    assert (body["temperature"], body["top_p"], body["top_k"], body["min_p"],
            body["repetition_penalty"]) == (1.0, 1.0, -1, 0.0, 1.0)


def test_a_class_sums_its_forms_from_the_top_k():
    """{"4", " 4"} from TOP: 0.2 + 0.1; {"1"}: 0.5.  Mass 0.8, law
    [3/8, 5/8]."""
    be, _ = backend()
    m = be.complete(Request("u", Q, answers=[["4", " 4"], "1"])).meta
    assert m["answer_logp"] == pytest.approx([math.log(0.3), math.log(0.5)])
    assert m["answer_mass"] == pytest.approx(0.8)
    assert m["answer_law"] == pytest.approx([3 / 8, 5 / 8])
    assert m["answer_form_logp"] == pytest.approx(
        [math.log(0.2), math.log(0.1), math.log(0.5)])


def test_a_class_with_an_unread_form_is_unread():
    """{"5", " 4"}: "5" is outside the top k, so the class is None and the
    law withheld.  The mass counts the classes read in full: 0.5."""
    be, _ = backend()
    m = be.complete(Request("u", Q, answers=[["5", " 4"], "1"])).meta
    assert m["answer_logp"] == [None, pytest.approx(math.log(0.5))]
    assert m["answer_complete"] is False and m["answer_law"] is None
    assert m["answer_mass"] == pytest.approx(0.5)
    assert m["answer_form_logp"] == [None, pytest.approx(math.log(0.1)),
                                     pytest.approx(math.log(0.5))]


def test_sampled_law_over_classes():
    """parse returns a form; the reply counts for the class holding it.
    Replies: "4", " 4", "4", "5", "x": counts [3, 1], law [3/4, 1/4]."""
    out = sampled_answer_law(["4", " 4", "4", "5", "x"],
                             [["4", " 4"], ["5", " 5"]],
                             lambda r: r if r.strip() in ("4", "5") else None)
    assert out["counts"] == [3, 1] and out["n_parsed"] == 4
    assert out["law"] == pytest.approx([3 / 4, 1 / 4])

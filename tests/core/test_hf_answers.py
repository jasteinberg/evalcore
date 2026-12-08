"""The forced-choice read over answers of any length (Request.answers,
HFBackend._answer_batch), with no download except tokenizers already
cached.

Expected values come from a probability table written by hand (the logits
ARE the log probabilities, so P(answer) is a product read off the table),
from the model run on each unpadded prefix separately, and from the
teacher-forced target path, never from the read itself.
"""

from __future__ import annotations

import math

import pytest

from evalcore import (
    EchoBackend,
    HFBackend,
    Probe,
    Request,
    leading_space_forms,
    wrapped_forms,
)
from evalcore.core.backends import Fatal
from evalcore.core.backends.base import answers_problem
from evalcore.core.backends.hf import _answer_rows

torch = pytest.importorskip("torch")

from support.toy_hf import (  # noqa: E402
    CASES,
    TOL,
    CharTok,
    KeepLM,
    ToyLM,
    hub_tokenizer,
    tiny_qwen,
    unpadded_logp,
    user,
)

# --- 1. a hand case --------------------------------------------------------

P_AFTER_EQ = {"4": 0.2, "1": 0.5}           # p(. | "q=")
P_AFTER_1 = {"0": 0.4, "1": 0.1}            # p(. | "q=1")


class TableLM(torch.nn.Module):
    """Next-token probabilities read from a table keyed on the last token:
    P_AFTER_EQ after "=", P_AFTER_1 after "1", uniform elsewhere.  The
    rest of each row's mass is spread evenly over the other tokens.  Logits
    are log p, so softmax(logits) = p.  Records what each forward was fed."""

    def __init__(self, tok: CharTok, keep: bool):
        super().__init__()
        v = len(tok.vocab)
        self.keep, self.fed = keep, []
        self.table = torch.full((v, v), 1.0 / v, dtype=torch.float64)
        for prev, row in (("=", P_AFTER_EQ), ("1", P_AFTER_1)):
            rest = (1 - sum(row.values())) / (v - len(row))
            self.table[tok.index[prev]] = rest
            for t, q in row.items():
                self.table[tok.index[prev], tok.index[t]] = q
        self.w = torch.nn.Parameter(torch.zeros(1))      # a device to report

    def _logits(self, input_ids):
        self.fed.append(input_ids.tolist())
        return self.table[input_ids].log().float()

    def forward(self, input_ids, attention_mask=None, output_attentions=False):
        class Out:
            logits = self._logits(input_ids)
        return Out()


class KeepTableLM(TableLM):
    def forward(self, input_ids, attention_mask=None, output_attentions=False,
                logits_to_keep=None):
        z = self._logits(input_ids)

        class Out:
            logits = z if logits_to_keep is None else z[:, logits_to_keep]
        return Out()


@pytest.mark.parametrize("cls", [TableLM, KeepTableLM], ids=["full", "keep"])
def test_hand_case(cls):
    tok = CharTok()
    model = cls(tok, keep=cls is KeepTableLM)
    be = HFBackend(model, tok, device="cpu", answer_top_k=2)
    r = be.complete_batch([user("u", "q=", answers=["4", "10", "11"])])[0]
    assert r.ok, r.error
    m = r.meta
    assert m["answer_logp"] == pytest.approx(
        [math.log(0.2), math.log(0.5 * 0.4), math.log(0.5 * 0.1)], abs=1e-6)
    assert m["answer_mass"] == pytest.approx(0.45, abs=1e-6)
    assert m["answer_leakage"] == pytest.approx(0.55, abs=1e-6)
    assert m["answer_law"] == pytest.approx([4 / 9, 4 / 9, 1 / 9], abs=1e-6)
    assert m["answer_complete"] is True
    assert m["answer_tokens"] == [["4"], ["1", "0"], ["1", "1"]]
    assert m["answer_ids"] == [[tok.index[c] for c in a]
                               for a in ("4", "10", "11")]
    # the prefix tree {(), ("1",)} has one maximal node: one row, "q=1"
    assert m["answer_rows"] == 1
    assert model.fed == [[[tok.index[c] for c in "q=1"]]]
    # the two most probable first tokens: "1" (0.5) then "4" (0.2)
    assert m["answer_top"]["tokens"] == ["1", "4"]
    assert m["answer_top"]["logp"] == pytest.approx(
        [math.log(0.5), math.log(0.2)], abs=1e-6)


def test_rows_are_the_maximal_nodes_of_the_prefix_tree():
    # single tokens: the prompt alone
    assert _answer_rows([[4], [5], [6]]) == ([[]], [0, 0, 0])
    # 4, 10, 11, 12: one row, prompt + "1"
    assert _answer_rows([[4], [1, 0], [1, 1], [1, 2]]) == ([[1]], [0, 0, 0, 0])
    # two branches of depth 3: one row each, and a single token rides on
    # the first
    rows, which = _answer_rows([[7], [1, 2, 3], [1, 2, 4], [5, 6, 8]])
    assert sorted(rows) == [[1, 2], [5, 6]]
    assert [rows[w] for w in which] == [rows[0], [1, 2], [1, 2], [5, 6]]


# --- 2. agreement with unpadded prefixes and with teacher forcing ----------

@pytest.mark.parametrize("cls", [ToyLM, KeepLM], ids=["full", "keep"])
def test_a_batch_agrees_with_unpadded_prefixes(cls):
    tok = CharTok()
    model = cls(len(tok.vocab))
    be = HFBackend(model, tok, device="cpu")
    out = be.complete_batch([user(str(k), p, answers=a)
                             for k, (p, a) in enumerate(CASES)])
    for (p, ans), r in zip(CASES, out, strict=True):
        assert r.ok, r.error
        ref = [unpadded_logp(model, tok, p, a) for a in ans]
        assert r.meta["answer_logp"] == pytest.approx(ref, abs=TOL)
        mass = sum(math.exp(v) for v in ref)
        assert r.meta["answer_mass"] == pytest.approx(mass, abs=TOL)
        assert r.meta["answer_law"] == pytest.approx(
            [math.exp(v) / mass for v in ref], abs=TOL)


def test_agrees_with_teacher_forcing_on_a_tiny_qwen():
    pytest.importorskip("transformers")
    tok = CharTok()
    be = HFBackend(tiny_qwen(len(tok.vocab), n_layers=2, width=16), tok,
                   device="cpu")
    reads = be.complete_batch([user(str(k), p, answers=a)
                               for k, (p, a) in enumerate(CASES)])
    for (p, ans), r in zip(CASES, reads, strict=True):
        assert r.ok, r.error
        forced = be.complete_batch([user(a, p, target=a) for a in ans])
        assert r.meta["answer_ids"] == [f.meta["target_ids"] for f in forced]
        assert r.meta["answer_logp"] == pytest.approx(
            [f.meta["sum_logp"] for f in forced], abs=TOL)


# --- 3. real tokenizers and chat templates, if cached -----------------------
# Only tokenizer and config files are needed.  Gemma's repositories are
# gated: these cases skip until the licence is accepted and the tokenizer
# cached.

NUMBERS = [str(n) for n in range(4, 17)]


def transformers_version() -> str:
    return pytest.importorskip("transformers").__version__
SYSTEM_AND_USER = [{"role": "system", "content": "Answer with one number."},
                   {"role": "user", "content": "Pick a number from 4 to 16."}]

# (checkpoint, chat_template_kwargs, whether 10..16 are written digit by
# digit, the oldest transformers major that loads the tokenizer).  The
# digit splits are the tokenizers' documented pre-tokenisation: single
# digits (Qwen, Mistral's SentencePiece and Tekken, Gemma) or runs of up
# to three (Llama 3, OLMo 2's cl100k, Phi-4's o200k).
FAMILIES = [
    ("Qwen/Qwen2.5-0.5B-Instruct", {}, True, 4),
    ("Qwen/Qwen3-4B", {"enable_thinking": False}, True, 4),
    ("meta-llama/Llama-3.1-8B-Instruct", {}, False, 4),
    ("meta-llama/Llama-3.2-3B-Instruct", {"date_string": "26 Jul 2024"}, False,
     4),
    ("allenai/OLMo-2-1124-7B-Instruct", {}, False, 4),
    ("microsoft/Phi-4-mini-instruct", {}, False, 4),
    ("mistralai/Mistral-7B-Instruct-v0.3", {}, True, 4),
    ("mistralai/Ministral-8B-Instruct-2410", {}, True, 4),
    ("google/gemma-2-2b-it", {}, True, 4),
    ("google/gemma-3-1b-it", {}, True, 4),
    # thinking is off by default; the 12B prompt then ends in an empty
    # thought channel, the E2B prompt at the model turn
    ("google/gemma-4-E2B-it", {}, True, 5),
    ("google/gemma-4-12B-it", {}, True, 5),
]


@pytest.mark.parametrize("name, kw, split, major", FAMILIES,
                         ids=[f[0].split("/")[1] for f in FAMILIES])
def test_numbers_on_each_family(name, kw, split, major):
    if int(transformers_version().split(".")[0]) < major:
        pytest.skip(f"{name}'s tokenizer needs transformers >= {major}")
    tok = hub_tokenizer(name)
    # Gemma 2's template has no system role (the next test)
    messages = SYSTEM_AND_USER[1:] if "gemma-2" in name else SYSTEM_AND_USER
    be = HFBackend(None, tok, device="cpu", chat_template_kwargs=kw)
    req = Request("u", messages, answers=NUMBERS)
    assert be.refusal(req) is None
    p_ids, seqs = be._answer_ids(req)
    assert [len(s) for s in seqs] == [1] * 6 + [2 if split else 1] * 7
    assert ["".join(be._pieces(p_ids, s)) for s in seqs] == NUMBERS
    rows = _answer_rows(seqs)[0]
    if split:                   # one row: the prompt + "1"
        assert len({s[0] for s in seqs[6:]}) == 1
        assert be._pieces(p_ids, seqs[6][:1]) == ["1"] and len(rows) == 1
    else:                       # one row: the prompt
        assert len({s[0] for s in seqs}) == 13 and rows == [[]]
    # one BOS where the tokenizer uses one, none where it does not
    bos = tok.bos_token_id
    own = tok("x", add_special_tokens=True)["input_ids"][:1] == [bos]
    if own:
        assert p_ids[0] == bos and p_ids[1] != bos


def test_gemma2_refuses_a_system_message():
    tok = hub_tokenizer("google/gemma-2-2b-it")
    be = HFBackend(None, tok, device="cpu")
    why = be.refusal(Request("u", SYSTEM_AND_USER, answers=["4", "5"]))
    assert "System role not supported" in why
    assert be.refusal(Request("u", SYSTEM_AND_USER[1:], answers=["4", "5"])) \
        is None


def test_llama32_writes_todays_date_unless_pinned():
    tok = hub_tokenizer("meta-llama/Llama-3.2-3B-Instruct")
    with pytest.raises(ValueError, match="today's date"):
        HFBackend(None, tok, device="cpu")
    be = HFBackend(None, tok, device="cpu",
                   chat_template_kwargs={"date_string": "26 Jul 2024"})
    assert "Today Date: 26 Jul 2024" in be._render(user("u", "hi"))
    assert be.identity()["chat_template_kwargs"] == {"date_string":
                                                     "26 Jul 2024"}
    # Llama 3.1's template has a fixed default date and no clock
    tok31 = hub_tokenizer("meta-llama/Llama-3.1-8B-Instruct")
    assert "chat_template_kwargs" not in HFBackend(None, tok31).identity()


def test_qwen3_thinking_is_set_through_checked_kwargs():
    tok = hub_tokenizer("Qwen/Qwen3-4B")
    off = HFBackend(None, tok, chat_template_kwargs={"enable_thinking": False})
    assert off._render(user("u", "hi")).endswith(
        "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert HFBackend(None, tok)._render(user("u", "hi")).endswith(
        "<|im_start|>assistant\n")
    with pytest.raises(ValueError, match="enable_thinkng"):
        HFBackend(None, tok, chat_template_kwargs={"enable_thinkng": False})


def test_a_leading_space_is_read_where_it_is_a_token():
    """Mistral's SentencePiece has "▁A" after [/INST]: " A" is one token,
    distinct from "A".  Phi-4-mini's <|assistant|> strips the whitespace
    after it, so " A" encodes as "A" and cannot be read."""
    tok = hub_tokenizer("mistralai/Mistral-7B-Instruct-v0.3")
    be = HFBackend(None, tok, device="cpu")
    p_ids, (a, _) = be._answer_ids(user("u", "A or B?", answers=[" A", " B"]))
    assert tok.convert_ids_to_tokens(a) == ["▁A"]
    assert be._pieces(p_ids, a) == [" A"]
    assert be._answer_ids(user("u", "A or B?", answers=["A", "B"]))[1][0] != a
    phi = hub_tokenizer("microsoft/Phi-4-mini-instruct")
    with pytest.raises(Fatal, match="decodes back as 'A'"):
        HFBackend(None, phi)._answer_ids(user("u", "A or B?",
                                              answers=[" A", " B"]))


# --- chat templates on toy tokenizers ------------------------------------

class TemplateTok(CharTok):
    """CharTok whose chat template is a function of the messages and the
    template variables: it refuses a system message, as Gemma 2's does,
    and writes "^" (the BOS) only if `writes_bos`."""

    def __init__(self, source="{{ messages }}", writes_bos=True, today=None):
        super().__init__(bos="^", chat_template=source)
        self.writes_bos, self.today = writes_bos, today

    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True, **kw):
        from jinja2 import TemplateError
        if any(m["role"] == "system" for m in msgs):
            raise TemplateError("System role not supported")
        date = kw.get("date_string", self.today)
        return (("^" if self.writes_bos else "") + (date or "")
                + "".join(m["content"] for m in msgs))


def test_template_refusals_and_bos_checks():
    tok = TemplateTok()
    be = HFBackend(KeepLM(len(tok.vocab)), tok, device="cpu")
    sys_req = Request("u", [{"role": "system", "content": "x"},
                            {"role": "user", "content": "1 ="}], {})
    assert "System role not supported" in be.refusal(sys_req)
    assert be.refusal(user("u", "1 =")) is None
    nobos = TemplateTok(writes_bos=False)
    assert "writes no BOS" in HFBackend(None, nobos).refusal(user("u", "1 ="))
    assert "two BOS" in HFBackend(None, tok).refusal(user("u", "^1 ="))


def test_chat_template_kwargs_are_checked():
    tok = TemplateTok(source="{{ messages }} {{ date_string }}")
    with pytest.raises(ValueError, match="do not occur"):
        HFBackend(None, tok, chat_template_kwargs={"date_str": "1 jan"})
    with pytest.raises(ValueError, match="sets itself"):
        HFBackend(None, tok, chat_template_kwargs={"tokenize": True})
    with pytest.raises(ValueError, match="no chat template"):
        HFBackend(None, CharTok(), chat_template_kwargs={"x": 1})


def test_a_template_that_reads_the_clock_is_refused_until_pinned():
    import datetime
    src = '{{ date_string | default(strftime_now("%d %m %Y")) }}'
    today = datetime.datetime.now().strftime("%d %m %Y")
    tok = TemplateTok(source=src, today=today)
    with pytest.raises(ValueError, match="today's date"):
        HFBackend(None, tok)
    be = HFBackend(None, tok, chat_template_kwargs={"date_string": "1 1 2024"})
    assert be._render(user("u", "x")) == "^1 1 2024x"


# --- 4. refusals -----------------------------------------------------------

def _backend(**kw):
    tok = CharTok(("ab",))
    return HFBackend(KeepLM(len(tok.vocab)), tok, device="cpu", **kw), tok


@pytest.mark.parametrize("kw, needle", [
    ({"answers": ["4"]}, "at least two"),
    ({"answers": []}, "at least two"),
    ({"answers": ["4", "4"]}, "repeats"),
    ({"answers": ["4", ""]}, "non-empty string"),
    ({"answers": ["4", "5"], "target": " 4"}, "combined with target"),
    ({"answers": ["4", "5"], "candidates": [3, 4]}, "combined with candidates"),
    ({"answers": ["4", "5"], "input_ids": [3, 4]}, "input_ids"),
])
def test_refused_before_any_call(kw, needle):
    be, _ = _backend()
    req = Request("u", [{"role": "user", "content": "1 ="}], {}, **kw)
    assert needle in be.refusal(req)
    r = be.complete_batch([req])[0]
    assert not r.ok and needle in r.error


def test_refused_per_request_without_failing_the_batch():
    be, _ = _backend()
    out = be.complete_batch([
        user("prefix", "1 =", answers=["1", "10"]),
        user("join", "xa", answers=["b", "c"]),        # "ab" spans the join
        user("params", "1 =", {"temperature": 0.0}, answers=["1", "2"]),
        user("ok", "1 =", answers=["1", "2"])])
    assert "proper prefix" in out[0].error
    assert "token boundary" in out[1].error
    assert "temperature" in out[2].error
    assert out[3].ok, out[3].error


def test_an_answer_that_does_not_decode_back_is_refused():
    class Lower(CharTok):
        def encode_one(self, text, add_special_tokens=True):
            return super().encode_one(text.lower(), add_special_tokens)

    tok = Lower()
    be = HFBackend(KeepLM(len(tok.vocab)), tok, device="cpu")
    r = be.complete_batch([user("u", "1 =", answers=["A", "b"])])[0]
    assert not r.ok and "decodes back as 'a'" in r.error


def test_refused_on_backends_and_settings_that_cannot_read_it():
    req = user("u", "1 =", answers=["1", "2"])
    assert "supports_answers is False" in EchoBackend().refusal(req)
    tok = CharTok()
    cached = HFBackend(KeepLM(len(tok.vocab)), tok, device="cpu",
                       prefix_cache=True, prefix_slots=1)
    assert "prefix_cache" in cached.refusal(req)
    assert "prefix_cache" in cached.complete_batch([req])[0].error


# --- 5. keys and identity --------------------------------------------------

MSGS = [{"role": "system", "content": "be terse"},
        {"role": "user", "content": "2+2?"}]


def test_keys_without_answers_are_those_of_the_previous_commit():
    """Written out from e75b58c, before Request.answers existed."""
    assert Request("u", MSGS, {"temperature": 0.0, "max_tokens": 8}
                   ).cache_key == "0342c0d2be417d109a39d0b851dcf138"
    assert Request("u", MSGS, {}, input_ids=[1, 2, 3], candidates=[5, 6]
                   ).cache_key == "0f9c3cfbe55f1b1f2abd515950ac6971"
    assert Request("u", MSGS, {}, target=" 4"
                   ).cache_key == "cb49759fdb04ff1f93bd215b83db3ae0"


def test_answers_move_the_key_and_their_order_matters():
    keys = {Request("u", MSGS, {}).cache_key,
            Request("u", MSGS, {}, answers=["4", "5"]).cache_key,
            Request("u", MSGS, {}, answers=["5", "4"]).cache_key,
            Request("u", MSGS, {}, answers=["4", " 5"]).cache_key}
    assert len(keys) == 4


def test_answer_top_k_enters_the_identity_only_when_set():
    tok = CharTok()
    plain = HFBackend(KeepLM(len(tok.vocab)), tok, device="cpu")
    top = HFBackend(KeepLM(len(tok.vocab)), tok, device="cpu", answer_top_k=5)
    assert "answer_top_k" not in plain.identity()
    assert top.identity() == {**plain.identity(), "answer_top_k": 5}
    with pytest.raises(ValueError, match="answer_top_k"):
        HFBackend(None, tok, answer_top_k=0)
    r = plain.complete_batch([user("u", "1 =", answers=["1", "2"])])[0]
    assert "answer_top" not in r.meta


# --- prompt_ids, routing ---------------------------------------------------

def test_prompt_ids_are_what_the_forward_is_fed():
    """Under the Llama arrangement (the template writes BOS): no doubled
    BOS, and the ids equal the row a candidates read feeds."""
    from support.toy_hf import Recorder
    tok = CharTok(bos="^")
    model = Recorder(len(tok.vocab))
    be = HFBackend(model, tok, device="cpu")
    req = user("u", "1 =", candidates=[3, 4])
    be.complete_batch([req])
    assert be.prompt_ids(req) == model.forward_ids[-1][0]
    assert be.prompt_ids(req) == [tok.index[c] for c in "^1 ="]
    assert be.prompt_ids(Request("v", [], {}, input_ids=[7, 8])) == [7, 8]


def test_a_mixed_batch_is_split_by_kind():
    be, tok = _backend()
    out = be.complete_batch([
        user("a", "1 =", answers=["1", "2"]),
        user("c", "1 =", candidates=[tok.index["1"], tok.index["2"]]),
        user("t", "1 =", target=" 1"),
        user("a2", "2 =", answers=["3", "4"])])
    assert [r.unit_id for r in out] == ["a", "c", "t", "a2"]
    assert "answer_law" in out[0].meta and "answer_law" in out[3].meta
    assert "cand_logp" in out[1].meta and "sum_logp" in out[2].meta
    # the answers read and the candidates read agree on single tokens
    assert out[0].meta["answer_logp"] == pytest.approx(
        out[1].meta["cand_logp"], abs=1e-6)


# --- review findings (7 Dec) -------------------------------------------------

def test_a_string_is_not_a_list_of_answers():
    """answers="AB" would otherwise be read as the answers "A" and "B"."""
    be, _ = _backend()
    r = be.complete_batch([user("u", "1 =", answers="AB")])[0]
    assert not r.ok and "string 'AB'" in r.error
    with pytest.raises(ValueError, match="string 'AB'"):
        from evalcore import sampled_answer_law
        sampled_answer_law(["A"], "AB", lambda x: x)


@pytest.mark.parametrize("name, kw", [
    ("meta-llama/Llama-3.2-3B-Instruct", {"date_string": "26 Jul 2024"}),
    ("mistralai/Mistral-7B-Instruct-v0.3", {})])
def test_an_answer_written_in_byte_tokens_is_read(name, kw):
    """An emoji is several byte tokens here.  The bytes before the last
    decode to U+FFFD, so they add "" and the last adds the emoji."""
    tok = hub_tokenizer(name)
    be = HFBackend(None, tok, chat_template_kwargs=kw)
    p_ids, seqs = be._answer_ids(user("u", "Up or down?",
                                      answers=["👍", "👎"]))
    assert max(len(s) for s in seqs) > 1         # some answer is byte-split
    for a, s in zip(["👍", "👎"], seqs, strict=True):
        # one character: every byte but the last adds ""
        assert be._pieces(p_ids, s) == [""] * (len(s) - 1) + [a]


def test_answer_top_reads_tokens_in_context():
    """Mistral's "▁A" decodes alone as "A"; after the prompt it is " A"."""
    tok = hub_tokenizer("mistralai/Mistral-7B-Instruct-v0.3")
    be = HFBackend(None, tok, answer_top_k=1)
    p_ids, ((a,), _) = be._answer_ids(user("u", "A or B?",
                                           answers=[" A", " B"]))
    first = torch.full((len(tok),), -30.0)
    first[a] = 0.0
    assert be._answer_top(p_ids, first)["tokens"] == [" A"]


def test_each_forward_keeps_only_its_rows_positions():
    """B prompts of distinct lengths: one forward per row length, each
    keeping at most D + 1 positions (D = 2, the deepest answer: "10"),
    never the union over the batch."""
    tok = CharTok()
    kept = []

    class Counting(KeepLM):
        def forward(self, input_ids, attention_mask=None,
                    output_attentions=False, logits_to_keep=None):
            kept.append((input_ids.shape[0], len(logits_to_keep)))
            return super().forward(input_ids, logits_to_keep=logits_to_keep)

    be = HFBackend(Counting(len(tok.vocab)), tok, device="cpu")
    prompts = ["q=", "qq=", "qqq=", "qqqq=", "qqqqq="]
    out = be.complete_batch([user(str(k), p, answers=["4", "10", "11"])
                             for k, p in enumerate(prompts)])
    assert all(r.ok for r in out)
    # one row per prompt (prompt + "1"), five lengths: five forwards of one
    # row, each keeping the two positions its answers read
    assert kept == [(1, 2)] * 5


def test_the_date_check_reads_a_system_branch_and_accepts_a_pinned_date():
    import datetime
    today = datetime.datetime.now().strftime("%d %m %Y")
    src = '{{ date_string | default(strftime_now("%d %m %Y")) }}'

    class SystemDate(TemplateTok):
        def apply_chat_template(self, msgs, tokenize=False,
                                add_generation_prompt=True, **kw):
            sys = any(m["role"] == "system" for m in msgs)
            date = kw.get("date_string", today) if sys else ""
            return "^" + date + "".join(m["content"] for m in msgs)

    with pytest.raises(ValueError, match="today's date"):
        HFBackend(None, SystemDate(source=src))
    # pinned to today is pinned
    HFBackend(None, TemplateTok(source=src, today=today),
              chat_template_kwargs={"date_string": today})


# --- answers as classes of forms ("4" and " 4") -------------------------------

PICK = [{"role": "user", "content": "Pick a number."}]


def _table_backend() -> HFBackend:
    """The hand table (P_AFTER_EQ, P_AFTER_1) behind logits_to_keep."""
    tok = CharTok()
    return HFBackend(KeepTableLM(tok, keep=True), tok, device="cpu")


def test_a_class_sums_its_forms_on_the_hand_table():
    """Classes {4, 11} and {10}.  Off the table: P(4) = 0.2, P(11) =
    0.5 * 0.1, P(10) = 0.5 * 0.4, so P({4, 11}) = 0.25, P({10}) = 0.2,
    mass 0.45, law [5/9, 4/9]."""
    be = _table_backend()
    r = be.complete_batch([user("u", "q=", answers=[["4", "11"], "10"])])[0]
    assert r.ok, r.error
    m = r.meta
    assert m["answer_logp"] == pytest.approx([math.log(0.25), math.log(0.2)],
                                             abs=1e-6)
    assert m["answer_mass"] == pytest.approx(0.45, abs=1e-6)
    assert m["answer_law"] == pytest.approx([5 / 9, 4 / 9], abs=1e-6)
    assert m["answer_forms"] == ["4", "11", "10"]
    assert m["answer_class"] == [0, 0, 1]
    assert m["answer_form_logp"] == pytest.approx(
        [math.log(0.2), math.log(0.05), math.log(0.2)], abs=1e-6)
    assert m["answer_tokens"] == [["4"], ["1", "1"], ["1", "0"]]


def test_plain_answers_have_no_form_keys():
    be = _table_backend()
    m = be.complete_batch([user("u", "q=", answers=["4", "10"])])[0].meta
    assert not {"answer_forms", "answer_class", "answer_form_logp"} & set(m)


def test_a_class_agrees_with_teacher_forcing_each_form():
    """log P({" 46", "5"}) = log(exp(sum_logp(" 46")) + exp(sum_logp("5")))
    from two target requests, on a tiny Qwen2."""
    tok = CharTok()
    be = HFBackend(tiny_qwen(len(tok.vocab), 2, 32), tok, device="cpu")
    p = "12 + 34 ="
    r = be.complete(user("a", p, answers=[[" 46", "5"], " 47"]))
    t = [be.complete(user(f, p, target=f)).meta["sum_logp"]
         for f in (" 46", "5", " 47")]
    assert r.meta["answer_logp"] == pytest.approx(
        [math.log(math.exp(t[0]) + math.exp(t[1])), t[2]], abs=TOL)


def test_a_form_that_is_a_prefix_of_another_is_refused_across_classes():
    be = _table_backend()
    r = be.complete_batch([user("u", "q=", answers=[["4", "1"], "10"])])[0]
    assert not r.ok and "proper prefix" in r.error


@pytest.mark.parametrize("answers, needle", [
    ([["4", "4 "], "5"], None),
    ([[], "5"], "empty class"),
    ([["4", " 4"], ["5", " 4"]], "repeats"),
    ([["4", 4], "5"], "non-empty string"),
    ([["4", " 4"]], "at least two")])
def test_classes_are_checked(answers, needle):
    why = answers_problem(answers)
    assert why is None if needle is None else needle in why


def test_class_keys():
    """Plain-string keys pinned (regression values, not derived); a class
    of one is keyed as its form; a class moves the key."""
    assert Request("u", PICK, {}, answers=["4", "5"]).cache_key \
        == "dc72db82272b5224d0bcb364495a303e"
    assert Request("u", PICK, {}, answers=["4", " 4"]).cache_key \
        == "3e02b35c1120c560c7bf7b6f6b0b1ad2"
    assert Request("u", PICK, {}, answers=[("4",), ["5"]]).cache_key \
        == "dc72db82272b5224d0bcb364495a303e"
    assert Request("u", PICK, {}, answers=[["4", " 4"], ["5", " 5"]]
                   ).cache_key not in {"dc72db82272b5224d0bcb364495a303e",
                                       "3e02b35c1120c560c7bf7b6f6b0b1ad2"}


def test_leading_space_forms():
    assert leading_space_forms(["4", "A"]) == [("4", " 4"), ("A", " A")]
    for bad in ([" 4", "5"], ["", "5"], [4, 5]):
        with pytest.raises(ValueError, match="no leading whitespace"):
            leading_space_forms(bad)


def test_wrapped_forms():
    assert wrapped_forms(["A", "10"], ["**"]) == [
        ("A", " A", "**A", " **A"), ("10", " 10", "**10", " **10")]
    assert wrapped_forms(["A"], ["**", "_"]) == [
        ("A", " A", "**A", " **A", "_A", " _A")]
    assert wrapped_forms(["A", "B"], []) == leading_space_forms(["A", "B"])
    for fn in (lambda: leading_space_forms("AB"),
               lambda: wrapped_forms("AB", ["**"])):
        with pytest.raises(ValueError, match="read as its characters"):
            fn()
    for answers, marks in (([" A"], ["**"]), (["A"], [""]), (["A"], [" *"]),
                           (["A"], ["**", "**"])):
        with pytest.raises(ValueError, match="wrapped_forms"):
            wrapped_forms(answers, marks)


def test_a_wrapped_class_reads_as_the_sum_of_its_forms():
    """Invariance: log P(class) = log sum of P(form), each form read as an
    answer of its own in the same read.  CharTok has "**" as one token."""
    tok = CharTok(("**",))
    be = HFBackend(tiny_qwen(len(tok.vocab), n_layers=1, width=32), tok,
                   device="cpu")
    classes = wrapped_forms(["4", "5"], ["**"])
    by_class, by_form = be.complete_batch([
        user("c", "x =", answers=classes),
        user("f", "x =", answers=[f for c in classes for f in c])])
    assert by_class.ok and by_form.ok, (by_class.error, by_form.error)
    forms = by_form.meta["answer_logp"]
    for k in range(2):
        want = math.log(sum(math.exp(v) for v in forms[4 * k:4 * k + 4]))
        assert by_class.meta["answer_logp"][k] == pytest.approx(want, abs=TOL)


@pytest.mark.parametrize("name, kw, split, major", FAMILIES,
                         ids=[f[0].split("/")[1] for f in FAMILIES])
def test_leading_space_forms_on_each_family(name, kw, split, major):
    """Every family reads both forms of 4..16 as distinct sequences after
    its generation prompt, except Phi-4-mini, whose <|assistant|> strips
    the whitespace after it (" 4" encodes as "4"): refused there."""
    if int(transformers_version().split(".")[0]) < major:
        pytest.skip(f"{name}'s tokenizer needs transformers >= {major}")
    tok = hub_tokenizer(name)
    messages = SYSTEM_AND_USER[1:] if "gemma-2" in name else SYSTEM_AND_USER
    be = HFBackend(None, tok, device="cpu", chat_template_kwargs=kw)
    req = Request("u", messages, answers=leading_space_forms(NUMBERS))
    if "Phi-4" in name:
        with pytest.raises(Fatal, match="decodes back as '4'"):
            be._answer_ids(req)
        return
    p_ids, seqs = be._answer_ids(req)
    flat = [f for c in leading_space_forms(NUMBERS) for f in c]
    assert ["".join(be._pieces(p_ids, s)) for s in seqs] == flat
    assert len({tuple(s) for s in seqs}) == len(seqs)


# --- an answer prefix: a final assistant message left open -------------------

PREFIXED = [{"role": "user", "content": "How many red marbles?"},
            {"role": "assistant", "content": "Number of red marbles:"}]


@pytest.mark.parametrize("name, kw", [
    ("Qwen/Qwen2.5-0.5B-Instruct", {}),
    ("Qwen/Qwen3-4B", {"enable_thinking": False}),
    ("meta-llama/Llama-3.2-3B-Instruct", {"date_string": "26 Jul 2024"}),
    ("mistralai/Mistral-7B-Instruct-v0.3", {}),
    ("google/gemma-3-1b-it", {})])
def test_a_final_assistant_message_is_an_open_prefix(name, kw):
    """The rendered prompt is the template's rendering of the user turn
    with its generation prompt, followed by the prefix and nothing else:
    no end-of-turn token and no second assistant header."""
    tok = hub_tokenizer(name)
    be = HFBackend(None, tok, chat_template_kwargs=kw)
    opened = tok.apply_chat_template(PREFIXED[:1], tokenize=False,
                                     add_generation_prompt=True, **kw)
    text = be._render(Request("u", PREFIXED))
    assert text.endswith("Number of red marbles:")
    assert text.startswith(opened.rstrip())
    assert text.count("Number of red marbles:") == 1
    # numbers read after the prefix, both spacings, as distinct sequences
    p_ids, seqs = be._answer_ids(Request(
        "u", PREFIXED, answers=leading_space_forms(["4", "12"])))
    assert ["".join(be._pieces(p_ids, s)) for s in seqs] == ["4", " 4", "12",
                                                              " 12"]


def test_a_prefix_on_a_toy_template_is_continued():
    """Without a template the messages are joined as text, so the prefix is
    already the end of the prompt."""
    tok = CharTok()
    be = HFBackend(None, tok)
    assert be._render(Request("u", [{"role": "user", "content": "q"},
                                    {"role": "assistant", "content": "a="}])
                      ) == "q\n\na="


# --- review fixes: prefix key, refusals, malformed answers -----------------

def test_a_prefix_moves_the_request_key_and_nothing_else_does():
    """request_key's definition (base.request_key): digest of the request's
    cache_key, the backend identity and the repeat, plus a "context" only
    when key_context is not None.  A request without a final assistant
    message keys by that formula with no context; a prefixed one does not
    (its context names the open rendering)."""
    from evalcore.core.backends.base import request_key
    from evalcore.core.spec import digest
    tok = hub_tokenizer("Qwen/Qwen2.5-0.5B-Instruct")
    be = HFBackend(None, tok)
    plain = Request("u", PREFIXED[:1])
    pref = Request("u", PREFIXED)
    by_hand = {"request": plain.cache_key, "backend": be.identity(),
               "repeat": 0}
    assert request_key(plain, 0, be) == digest(by_hand)
    assert request_key(pref, 0, be) != digest(
        {**by_hand, "request": pref.cache_key})
    assert be.key_context(pref) == {"assistant_prefix": "open"}
    assert be.key_context(plain) is None


def test_with_the_check_on_answers_only_generation_may_continue_any_prefix():
    tok = hub_tokenizer("Qwen/Qwen2.5-0.5B-Instruct")
    be = HFBackend(None, tok, open_prefix_check="answers")
    spaced = [PREFIXED[0], {"role": "assistant", "content": "Answer: "}]
    assert be.refusal(Request("u", spaced)) is None
    assert "ends in whitespace" in be.refusal(
        Request("u", spaced, answers=["4", "5"]))
    with pytest.raises(ValueError, match="open_prefix_check"):
        HFBackend(None, tok, open_prefix_check="none")


@pytest.mark.parametrize("name, kw", [
    ("Qwen/Qwen2.5-0.5B-Instruct", {}),
    ("meta-llama/Llama-3.2-3B-Instruct", {"date_string": "26 Jul 2024"})])
def test_an_empty_prefix_is_refused(name, kw):
    tok = hub_tokenizer(name)
    be = HFBackend(None, tok, chat_template_kwargs=kw)
    req = Request("u", [PREFIXED[0], {"role": "assistant", "content": ""}],
                  answers=["4", "5"])
    assert "is empty" in be.refusal(req)


@pytest.mark.parametrize("name, kw", [
    ("Qwen/Qwen2.5-0.5B-Instruct", {}),
    ("meta-llama/Llama-3.2-3B-Instruct", {"date_string": "26 Jul 2024"})])
def test_a_prefix_ending_in_whitespace_is_refused(name, kw):
    """Qwen keeps the space, Llama strips it: refused on both alike."""
    tok = hub_tokenizer(name)
    be = HFBackend(None, tok, chat_template_kwargs=kw)
    req = Request("u", [PREFIXED[0], {"role": "assistant",
                                      "content": "Answer: "}],
                  answers=["4", "5"])
    assert "ends in whitespace" in be.refusal(req)
    ok = Request("u", [PREFIXED[0], {"role": "assistant",
                                     "content": "Answer:"}],
                 answers=["4", "5"])
    assert be.refusal(ok) is None


def test_a_prefix_the_template_rewrites_is_refused_not_raised():
    """Qwen3 drops a <think> block from an assistant message, so
    transformers cannot find the prefix: a refusal, not an exception."""
    tok = hub_tokenizer("Qwen/Qwen3-4B")
    be = HFBackend(None, tok, chat_template_kwargs={"enable_thinking": False})
    req = Request("u", [PREFIXED[0], {"role": "assistant",
                                      "content": "<think>hm</think>So"}])
    assert "does not keep the answer prefix" in be.refusal(req)


@pytest.mark.parametrize("answers", [[4, 5], ["4", None], [{"4"}, {"5"}]])
def test_malformed_answers_key_and_become_an_error_row(answers):
    """Planning keys every unit before reading refusals, so a malformed
    answers list must still key; the backend then refuses it per row."""
    tok = CharTok()
    be = HFBackend(KeepLM(len(tok.vocab)), tok, device="cpu")
    req = user("u", "1 =", answers=answers)
    assert isinstance(req.cache_key, str)
    out = be.complete_batch([req, user("v", "1 =", answers=["1", "2"])])
    assert not out[0].ok and out[0].error
    assert out[1].ok


# --- boundary_forms ----------------------------------------------------------
# CharTok(("ab",)): "a" then "b" merge into one token, so after a prompt
# ending in "a" the form "b" is off a token boundary and " b" is not.

def test_a_refused_form_drops_its_position_from_every_class():
    """Only "b" is refused, yet the bare position goes from every class, so
    each answer is read in the same pattern (" x" alone)."""
    be, _ = _backend()
    req = user("u", "xa", answers=leading_space_forms(["b", "c", "d"]))
    kept, dropped = be.boundary_forms(req)
    assert kept == [(" b",), (" c",), (" d",)]
    assert [f for f, _ in dropped] == ["b", "c", "d"]
    assert "token boundary" in dropped[0][1]
    assert all("dropped in every class" in w for _, w in dropped[1:])


def test_nothing_refused_returns_the_classes_unchanged():
    be, _ = _backend()
    req = user("u", "x =", answers=leading_space_forms(["b", "c"]))
    assert be.boundary_forms(req) == ([("b", " b"), ("c", " c")], [])


def test_a_read_of_the_kept_forms_equals_the_read_of_those_forms():
    """The request holding "b" is refused whole; the kept forms read as
    the same forms written by hand, under the same key."""
    be, _ = _backend()
    whole = user("u", "xa", answers=leading_space_forms(["b", "c"]))
    assert "token boundary" in be.complete_batch([whole])[0].error
    kept = user("u", "xa", answers=be.boundary_forms(whole)[0])
    by_hand = user("u", "xa", answers=[" b", " c"])
    a, b = be.complete_batch([kept, by_hand])
    assert a.ok and b.ok and kept.cache_key == by_hand.cache_key
    assert a.meta["answer_logp"] == pytest.approx(b.meta["answer_logp"],
                                                  abs=TOL)


def test_classes_of_different_sizes_cannot_drop_by_position():
    be, _ = _backend()
    with pytest.raises(Fatal, match="differ in size"):
        be.boundary_forms(user("u", "xa", answers=[("b", " b"), "c"]))


def test_no_position_left_is_refused_naming_why():
    be, _ = _backend()
    with pytest.raises(Fatal, match=r"no position.*token boundary"):
        be.boundary_forms(user("u", "xa", answers=["b", "c"]))


def test_boundary_forms_refuses_what_the_read_refuses():
    be, _ = _backend()
    with pytest.raises(Fatal, match="answers"):
        be.boundary_forms(user("u", "xa"))
    with pytest.raises(Fatal, match="combined with target"):
        be.boundary_forms(user("u", "xa", answers=["c", "d"], target=" c"))


class SpaceEatingTok(CharTok):
    """Decodes " ." as "." (as clean_up_tokenization_spaces does), so the
    form "." after a prompt ending in a space rewrites the prompt's text."""

    def decode(self, ids, **kw):
        return super().decode(ids, **kw).replace(" .", ".")


def test_a_decode_that_rewrites_the_prompt_refuses_only_that_form():
    tok = SpaceEatingTok()
    be = HFBackend(KeepLM(len(tok.vocab)), tok, device="cpu")
    kept, dropped = be.boundary_forms(
        user("u", "x = ", answers=[(".", "a"), ("b", "c")]))
    assert kept == [("a",), ("c",)]
    assert "rewrites the prompt" in dropped[0][1]


def test_boundary_forms_after_answer_colon_on_qwen():
    """Qwen2.5's own tokenizer, read directly: ":A" is one token and ":G"
    two.  After the open prefix "Answer:" the bare "A" is refused and the
    bare "G" is not, yet the bare position goes from every class."""
    tok = hub_tokenizer("Qwen/Qwen2.5-0.5B-Instruct")
    assert len(tok.encode(":A", add_special_tokens=False)) == 1
    assert len(tok.encode(":G", add_special_tokens=False)) == 2
    be = HFBackend(None, tok, device="cpu")
    req = Request("u", [{"role": "user", "content": "Pick A to J."},
                        {"role": "assistant", "content": "Answer:"}],
                  answers=leading_space_forms(list("ABCDEFGHIJ")))
    kept, dropped = be.boundary_forms(req)
    assert kept == [(" " + c,) for c in "ABCDEFGHIJ"]
    reasons = dict(dropped)
    assert "token boundary" in reasons["A"]
    assert "dropped in every class" in reasons["G"]


# --- an answers read under a probe -------------------------------------------
# CharTok writes one token per character, so the numbers 4..16 take two
# rows per request: the prompt, and the prompt + "1".

NUMBER_ANSWERS = [str(n) for n in range(4, 17)]
LAYER = 0


class AtRead(Probe):
    """Reads layer LAYER's output at `last`, then, for a request with
    params["patch"] = alpha, adds alpha * direction there."""

    def __init__(self, width: int):
        g = torch.Generator().manual_seed(2)
        d = torch.randn(width, generator=g)
        self.direction = d / d.norm()

    def identity(self):
        return {"probe": "AtRead", "layer": LAYER}

    def hooks(self):
        return {f"model.layers.{LAYER}": self._hook}

    def start(self, enc, reqs):
        self.last = list(enc["last"])
        self.alpha = [r.params.get("patch", 0.0) for r in reqs]
        self.read = [None] * len(reqs)

    def _hook(self, name, module, args, out):
        h = out[0] if isinstance(out, tuple) else out
        for k, pos in enumerate(self.last):
            self.read[k] = h[k, pos].detach().clone()
            h[k, pos] += self.alpha[k] * self.direction
        return out

    def collect(self, out, enc, reqs):
        return [{"resid_at_read": r.tolist()} for r in self.read]


def _at_read_reference(model, ids, read_pos, alpha, direction):
    """Layer LAYER's output at read_pos and the next-token log-softmax at
    every position, from one unpadded forward over `ids`, patched by hand."""
    seen = {}

    def hook(module, args, out):
        h = out[0] if isinstance(out, tuple) else out
        seen["read"] = h[0, read_pos].detach().clone()
        h[0, read_pos] += alpha * direction
        return out

    handle = model.model.layers[LAYER].register_forward_hook(hook)
    try:
        with torch.no_grad():
            logits = model(torch.tensor([list(ids)])).logits[0]
    finally:
        handle.remove()
    return seen["read"], logits.double().log_softmax(-1)


def _probed_backend():
    tok = CharTok()
    model = tiny_qwen(len(tok.vocab), n_layers=2, width=32)
    probe = AtRead(32)
    return HFBackend(model, tok, device="cpu", probe=probe), model, tok, probe


@pytest.mark.parametrize("alpha", [0.0, 3.0])
def test_a_probe_reads_and_patches_the_read_position_of_every_row(alpha):
    """Two requests of different prompt lengths, batched.  For each:
    resid_at_read equals the unpatched layer output at the last prompt
    token, and log P of every form equals teacher forcing over the
    unpadded prompt + form with the same patch at that position (so the
    patch enters the second digit's factor too)."""
    be, model, tok, probe = _probed_backend()
    reqs = [user(u, text, {"patch": alpha}, answers=NUMBER_ANSWERS)
            for u, text in (("a", "12 + 34 ="), ("b", "1 + 1 + 1 + 1 ="))]
    out = be.complete_batch(reqs)
    for req, r in zip(reqs, out, strict=True):
        assert r.ok, r.error
        p_ids = be.prompt_ids(req)
        n = len(p_ids)
        read, _ = _at_read_reference(model, p_ids, n - 1, alpha,
                                     probe.direction)
        assert r.meta["resid_at_read"] == pytest.approx(read.tolist(),
                                                        abs=TOL)
        for a, got in zip(NUMBER_ANSWERS, r.meta["answer_logp"], strict=True):
            ids = [*p_ids, *[tok.index[c] for c in a]]
            _, lsm = _at_read_reference(model, ids, n - 1, alpha,
                                        probe.direction)
            want = sum(float(lsm[n - 1 + j, ids[n + j]])
                       for j in range(len(a)))
            assert got == pytest.approx(want, abs=TOL)


def test_a_patch_moves_the_read():
    """Control for the test above: the patch changes the read, so equality
    under alpha = 3 is not equality with the unpatched read."""
    be, _, _, _ = _probed_backend()
    plain, patched = be.complete_batch([
        user(u, "12 + 34 =", {"patch": a}, answers=NUMBER_ANSWERS)
        for u, a in (("p", 0.0), ("q", 3.0))])
    diff = max(abs(x - y) for x, y in zip(plain.meta["answer_logp"],
                                          patched.meta["answer_logp"],
                                          strict=True))
    assert diff > 1e-3


def test_one_forward_holding_rows_with_different_read_positions():
    """Request "a" reads 4..16 on the prompt "x =": its one row is the
    prompt + "1" (n + 1 tokens, the read at n - 1).  Request "b" reads 4
    and 5 on "xy =", one character longer: its row is its prompt (also
    n + 1 tokens, the read at n).  The two rows share one forward, with
    different `last`.  Each request's capture and read equal its
    hand-patched unpadded reference."""
    be, model, tok, probe = _probed_backend()
    reqs = [user("a", "x =", {"patch": 2.0}, answers=NUMBER_ANSWERS),
            user("b", "xy =", {"patch": 2.0}, answers=["4", "5"])]
    out = be.complete_batch(reqs)
    for req, r in zip(reqs, out, strict=True):
        assert r.ok, r.error
        p_ids = be.prompt_ids(req)
        n = len(p_ids)
        read, _ = _at_read_reference(model, p_ids, n - 1, 2.0, probe.direction)
        assert r.meta["resid_at_read"] == pytest.approx(read.tolist(), abs=TOL)
        for a, got in zip(req.answers, r.meta["answer_logp"], strict=True):
            ids = [*p_ids, *[tok.index[c] for c in a]]
            _, lsm = _at_read_reference(model, ids, n - 1, 2.0,
                                        probe.direction)
            want = sum(float(lsm[n - 1 + j, ids[n + j]])
                       for j in range(len(a)))
            assert got == pytest.approx(want, abs=TOL)
    n_a, n_b = (len(be.prompt_ids(r)) for r in reqs)
    assert n_b == n_a + 1
    assert out[0].meta["answer_rows"] == out[1].meta["answer_rows"] == 1

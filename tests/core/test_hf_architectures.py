"""Every HFBackend path on a tiny random model of each architecture family.

The families differ in the forward pass: sliding-window attention (Mistral,
Gemma 2-4, OLMo 3), the attention implementation transformers picks
(Gemma 2 is eager on transformers 5), logit softcapping (Gemma 2), and the
name of the cache parameter (transformers 5).  The window is set to 4
tokens, shorter than every prompt here, so a windowed layer is exercised.

Expected values are invariances, never the backend's own output in another
form: a read from a right-padded batch equals the model run on each
unpadded prefix alone; a read with a reused prefix equals a full pass; a
greedy reply in a left-padded batch equals the reply generated alone.
Nothing is downloaded.
"""

from __future__ import annotations

import pytest

from evalcore import HFBackend

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from support.toy_hf import CharTok, user  # noqa: E402

# (family, config class, windowed).  Gemma 3 and 4 are their text-only
# models; Gemma 4 exists from transformers 5.
ARCHS = [("Qwen2", "Qwen2Config", False), ("Qwen3", "Qwen3Config", False),
         ("Llama", "LlamaConfig", False), ("Mistral", "MistralConfig", True),
         ("Gemma2", "Gemma2Config", True), ("Gemma3", "Gemma3TextConfig", True),
         ("Gemma4", "Gemma4TextConfig", True), ("Olmo2", "Olmo2Config", False),
         ("Olmo3", "Olmo3Config", True), ("Phi3", "Phi3Config", False)]
WINDOW = 4
# fp32 forward against an fp64 log-softmax of the same logits, different
# padding and sequence splits: rounding level for a 2-layer, width-32 model
TOL = 1e-5

PROMPTS = ["12 + 34 =", "x =", "1 + 1 + 1 + 1 + 1 ="]
ANSWERS = [[" 46", " 47", " 5"], [" y", " zy", " zz"], ["5", "12", "13"]]


def tiny(family: str, cfg_name: str, windowed: bool, vocab: int):
    cfg_cls = getattr(transformers, cfg_name, None)
    if cfg_cls is None:
        pytest.skip(f"transformers {transformers.__version__} has no {cfg_name}")
    torch.manual_seed(0)
    kw = dict(vocab_size=vocab, hidden_size=32, intermediate_size=64,
              num_hidden_layers=2, num_attention_heads=4,
              num_key_value_heads=2, head_dim=8, max_position_embeddings=128,
              pad_token_id=0, bos_token_id=1, eos_token_id=0)
    if windowed:
        kw["sliding_window"] = WINDOW
    model_cls = getattr(transformers, f"{family}ForCausalLM")
    return model_cls(cfg_cls(**kw)).eval().float()


@pytest.fixture(params=ARCHS, ids=[a[0] for a in ARCHS])
def model_and_tok(request):
    tok = CharTok()
    return tiny(*request.param, vocab=len(tok.vocab)), tok


@torch.no_grad()
def next_logp(model, ids):
    """log p(. | ids) from the model run on `ids` alone, unpadded."""
    return model(torch.tensor([list(ids)])).logits[0, -1].double().log_softmax(-1)


def logp_of(model, tok, prompt, text):
    p_ids, ids = tok(prompt)["input_ids"], tok(prompt + text)["input_ids"]
    return sum(float(next_logp(model, ids[:t])[ids[t]])
               for t in range(len(p_ids), len(ids)))


def test_answers_read_in_a_padded_batch(model_and_tok):
    model, tok = model_and_tok
    be = HFBackend(model, tok, device="cpu")
    out = be.complete_batch([user(str(k), p, answers=a)
                             for k, (p, a) in enumerate(zip(PROMPTS, ANSWERS,
                                                            strict=True))])
    for p, ans, r in zip(PROMPTS, ANSWERS, out, strict=True):
        assert r.ok, r.error
        assert r.meta["answer_logp"] == pytest.approx(
            [logp_of(model, tok, p, a) for a in ans], abs=TOL)


def test_candidates_and_targets_in_a_padded_batch(model_and_tok):
    model, tok = model_and_tok
    be = HFBackend(model, tok, device="cpu")
    cands = [tok.index[c] for c in "45xy"]
    out = be.complete_batch([user(f"c{k}", p, candidates=cands)
                             for k, p in enumerate(PROMPTS)]
                            + [user(f"t{k}", p, target=a[1])
                               for k, (p, a) in enumerate(zip(PROMPTS, ANSWERS,
                                                              strict=True))])
    for k, p in enumerate(PROMPTS):
        ref = next_logp(model, tok(p)["input_ids"])
        assert out[k].meta["cand_logp"] == pytest.approx(
            [float(ref[c]) for c in cands], abs=TOL)
        t = out[len(PROMPTS) + k]
        assert t.ok, t.error
        assert t.meta["sum_logp"] == pytest.approx(
            logp_of(model, tok, p, ANSWERS[k][1]), abs=TOL)


def test_a_reused_prefix_equals_a_full_pass(model_and_tok):
    """Prompts that extend one another, each read through a reused prefix
    (longer than the window), against the model run on it in full."""
    model, tok = model_and_tok
    be = HFBackend(model, tok, device="cpu", prefix_cache=True,
                   prefix_slots=1)
    cands = [tok.index[c] for c in "xyz"]
    text = "log: abc"
    for k, more in enumerate(["", " de", " fgh", " ij"]):
        text += more
        r = be.complete(user(str(k), text, candidates=cands))
        assert r.ok, r.error
        assert (r.meta["n_prefix_reused"] > WINDOW) is (k > 0)
        ref = next_logp(model, tok(text)["input_ids"])
        assert r.meta["cand_logp"] == pytest.approx(
            [float(ref[c]) for c in cands], abs=TOL)


def test_greedy_replies_in_a_left_padded_batch_equal_replies_alone(
        model_and_tok):
    model, tok = model_and_tok
    be = HFBackend(model, tok, device="cpu", generate=True)
    reqs = [user(str(k), p, {"max_tokens": 6, "temperature": 0.0})
            for k, p in enumerate(PROMPTS)]
    batched = be.complete_batch(reqs)
    for req, r in zip(reqs, batched, strict=True):
        assert r.ok, r.error
        assert r.text == be.complete(req).text

"""Stand-ins for a Hugging Face checkpoint: a character tokenizer, a
mean-pool causal LM, a recorder that writes down what the model was fed,
and a random-init Qwen2.  Nothing is downloaded, except by
hub_tokenizer when EVALCORE_TEST_HUB_DOWNLOADS=1.  Import after
`pytest.importorskip("torch")` (and "transformers" for `tiny_qwen` or a
batched tokenizer call)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch

from evalcore import Request

CHARS = "abcdefghijklmnopqrstuvwxyz0123456789 .,:+=\n^"


class CharTok:
    """One token per character, id 0 = "<pad>" = eos.  `merges` are
    multi-character tokens matched greedily ("ab" makes a join between "a"
    and "b" a merge the boundary check must catch).  `bos` adds that
    character unless told not to, and the chat template writes one too:
    the Llama arrangement, where encoding templated text WITH special
    tokens doubles the BOS.  A batched call is LEFT-padded, as HFBackend
    asks for when generating."""

    def __init__(self, merges: tuple[str, ...] = (), chat_template: str | None = None,
                 bos: str | None = None):
        self.vocab = ["<pad>", *merges, *CHARS]
        self.index = {t: i for i, t in enumerate(self.vocab)}
        self.merges, self.bos = merges, bos
        self.pad_token = self.eos_token = "<pad>"
        self.pad_token_id = 0
        self.padding_side = "right"
        self.chat_template = (chat_template if bos is None
                              else chat_template or "{{ bos_token }}...")

    @property
    def bos_token_id(self) -> int | None:
        return None if self.bos is None else self.index[self.bos]

    @property
    def eos_token_id(self) -> int:
        # as in transformers: derived from eos_token, so setting the token
        # moves the id
        return self.index[self.eos_token]

    def encode_one(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = [self.index[self.bos]] if self.bos and add_special_tokens else []
        i = 0
        while i < len(text):
            m = next((m for m in self.merges if text.startswith(m, i)), text[i])
            ids.append(self.index[m])
            i += len(m)
        return ids

    def __call__(self, text, add_special_tokens=True, return_tensors=None,
                 padding=False):
        if isinstance(text, str):
            return {"input_ids": self.encode_one(text, add_special_tokens)}
        import transformers
        rows = [self.encode_one(t, add_special_tokens) for t in text]
        width = max(len(r) for r in rows)
        ids = [[0] * (width - len(r)) + r for r in rows]           # left pad
        mask = [[0] * (width - len(r)) + [1] * len(r) for r in rows]
        return transformers.BatchEncoding(
            {"input_ids": ids, "attention_mask": mask}, tensor_type="pt")

    def decode(self, ids) -> str:
        return "".join(self.vocab[i] for i in ids)

    def batch_decode(self, rows, skip_special_tokens=True) -> list[str]:
        return ["".join(self.vocab[int(i)] for i in r
                        if not (skip_special_tokens and int(i) == 0))
                for r in rows]

    def apply_chat_template(self, msgs, tokenize=False,
                            add_generation_prompt=True) -> str:
        return (self.bos or "") + "".join(m["content"] for m in msgs)


class ToyLM(torch.nn.Module):
    """h_t = mean of the embeddings of x_0..x_t, logits = W h_t.  Causal by
    construction, so right padding cannot reach an earlier position.  Its
    forward has no `logits_to_keep`, so HFBackend's fallback runs."""

    def __init__(self, vocab: int, d: int = 16, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.emb = torch.nn.Parameter(torch.randn(vocab, d, generator=g))
        self.out = torch.nn.Parameter(torch.randn(d, vocab, generator=g))

    def forward(self, input_ids, attention_mask=None, output_attentions=False):
        e = self.emb[input_ids]
        h = e.cumsum(1) / torch.arange(1, e.shape[1] + 1)[None, :, None]

        class Out:
            logits = h @ self.out
        return Out()


class KeepLM(ToyLM):
    """ToyLM whose forward takes `logits_to_keep` (a tensor of positions),
    as current HF causal LMs do."""

    def forward(self, input_ids, attention_mask=None, output_attentions=False,
                logits_to_keep=None):
        full = super().forward(input_ids).logits
        keep = full if logits_to_keep is None else full[:, logits_to_keep, :]

        class Out:
            logits = keep
        return Out()


class SwallowLM(ToyLM):
    """Takes `logits_to_keep` only through **kwargs and ignores it: full
    logits come back."""

    def forward(self, input_ids, attention_mask=None, output_attentions=False,
                **kwargs):
        return super().forward(input_ids)


class IgnoreKeepLM(ToyLM):
    """Declares `logits_to_keep` and ignores it."""

    def forward(self, input_ids, attention_mask=None, output_attentions=False,
                logits_to_keep=None):
        return super().forward(input_ids)


class Recorder(torch.nn.Module):
    """Records the input_ids of every forward and generate call.  generate()
    returns its input followed by the hand-written rows in `new` (one row
    per prompt, all id 1 by default), so the generated ids are known without
    running a model."""

    def __init__(self, vocab: int, new: list[list[int]] | None = None):
        super().__init__()
        self.lm = KeepLM(vocab)
        self.new = new
        self.forward_ids: list[list[list[int]]] = []
        self.generate_calls: list[dict] = []

    def forward(self, input_ids, **kw):
        self.forward_ids.append(input_ids.tolist())
        return self.lm(input_ids, **{k: v for k, v in kw.items()
                                     if k == "logits_to_keep"})

    def generate(self, input_ids, **kw):
        self.generate_calls.append({"input_ids": input_ids.tolist(), **kw})
        new = (self.new if self.new is not None
               else [[1] * kw["max_new_tokens"]] * input_ids.shape[0])
        return torch.cat([input_ids, torch.tensor(new, dtype=torch.long)], 1)


# --- references computed without the backend --------------------------------

# fp32 forward against an fp64 log-softmax of the same logits, under
# different padding and sequence splits: rounding level for these toy and
# tiny models
TOL = 1e-5

# prompts and allowed answers, some of several tokens, none a proper prefix
# of another (CharTok: one token per character)
CASES = [("12 + 34 =", [" 46", " 47", " 5", " 3"]),
         ("x =", [" y", " zy", " zz"]),
         ("1 + 1 + 1 + 1 + 1 =", ["5", "12", "13", "4"])]


@torch.no_grad()
def next_logp(model: torch.nn.Module, ids) -> torch.Tensor:
    """log p(. | ids) in float64, from the model run on `ids` alone,
    unpadded."""
    return model(torch.tensor([list(ids)])).logits[0, -1].double().log_softmax(-1)


def unpadded_logp(model: torch.nn.Module, tok, prompt: str, text: str) -> float:
    """log P(text | prompt): one unpadded forward per token of `text`,
    tokenised jointly with the prompt."""
    p_ids, ids = tok(prompt)["input_ids"], tok(prompt + text)["input_ids"]
    return sum(float(next_logp(model, ids[:t])[ids[t]])
               for t in range(len(p_ids), len(ids)))


# Each Hub tokenizer the tests read, pinned to a commit of its repository:
# an upstream change reaches the tests only through an edit of this file.
# scripts/tokenizer_drift.py reports pins whose tokenizer files changed on
# the Hub's main since.
TOKENIZER_REVISIONS: dict[str, str] = json.loads(
    (Path(__file__).with_name("tokenizer_revisions.json")).read_text())

# "1": a pinned revision missing from the local cache is downloaded (CI's
# full jobs set it).  "0", or unset: the local cache only, and a missing
# revision skips.
HUB_DOWNLOADS_ENV = "EVALCORE_TEST_HUB_DOWNLOADS"


def hub_downloads() -> bool:
    """Whether hub_tokenizer may download (HUB_DOWNLOADS_ENV)."""
    value = os.environ.get(HUB_DOWNLOADS_ENV, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{HUB_DOWNLOADS_ENV}={value!r}: give 0 or 1")
    return value == "1"


def _causes(e: BaseException) -> list[BaseException]:
    """`e` and the exceptions it was raised from or during, outermost
    first."""
    out: list[BaseException] = []
    cur: BaseException | None = e
    while cur is not None and cur not in out:
        out.append(cur)
        cur = cur.__cause__ or cur.__context__
    return out


def hub_tokenizer(name: str):
    """A Hugging Face tokenizer at its pinned revision (TOKENIZER_REVISIONS,
    a KeyError for a repository not pinned there), from the local cache,
    or downloaded when hub_downloads().

    Skips for two causes only: a gated repository (no token), and, with
    downloads off, a revision not in the cache.  With downloads on, every
    other failure raises, a network failure included (the Hub reports it
    as the same not-in-cache error), so an outage fails CI and does not
    turn the family tests into skips."""
    import pytest
    transformers = pytest.importorskip("transformers")
    from huggingface_hub.errors import GatedRepoError, LocalEntryNotFoundError
    revision = TOKENIZER_REVISIONS[name]
    downloads = hub_downloads()
    try:
        return transformers.AutoTokenizer.from_pretrained(
            name, revision=revision, local_files_only=not downloads)
    except OSError as e:
        causes = _causes(e)
        if any(isinstance(c, GatedRepoError) for c in causes):
            pytest.skip(f"{name}: gated repository, no token")
        if not downloads and any(isinstance(c, LocalEntryNotFoundError)
                                 for c in causes):
            pytest.skip(f"{name}@{revision[:12]} not in the cache "
                        f"({HUB_DOWNLOADS_ENV}=1 downloads it)")
        raise


def tiny_qwen(vocab: int, n_layers: int, width: int) -> torch.nn.Module:
    """A random-init Qwen2ForCausalLM in float32, eval mode, seed 0."""
    import transformers
    torch.manual_seed(0)
    cfg = transformers.Qwen2Config(
        vocab_size=vocab, hidden_size=width, intermediate_size=2 * width,
        num_hidden_layers=n_layers, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=512)
    return transformers.Qwen2ForCausalLM(cfg).eval().float()


def user(uid: str, text: str, params: dict | None = None, **kw) -> Request:
    """A one-message chat request.  `kw` are Request fields (target,
    candidates, ...)."""
    return Request(uid, [{"role": "user", "content": text}], params or {}, **kw)


class EmbedTok:
    """For HFEmbedder: characters as tokens, pads on `side`, returns torch
    tensors."""

    def __init__(self, side="right"):
        self.padding_side, self.pad_token, self.eos_token = side, "#", "#"

    def __call__(self, texts, padding=False, truncation=False, max_length=None,
                 return_tensors=None):
        if isinstance(texts, str):
            return {"input_ids": [ord(c) % 50 + 1 for c in texts]}
        ids = [[ord(c) % 50 + 1 for c in t] for t in texts]
        if truncation:
            ids = [x[:max_length] for x in ids]
        T = max(map(len, ids))
        pad = [[0] * (T - len(x)) for x in ids]
        rows = [x + p if self.padding_side == "right" else p + x
                for x, p in zip(ids, pad, strict=True)]
        mask = [[int(t != 0) for t in r] for r in rows]
        return {"input_ids": torch.tensor(rows),
                "attention_mask": torch.tensor(mask)}


class MeanEncoder(torch.nn.Module):
    """A causal toy: h_t is the masked running mean of the embeddings up to
    t, so a padded position cannot change a real one."""

    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.emb = torch.nn.Parameter(torch.randn(64, 8, generator=g))

    def forward(self, input_ids, attention_mask, output_hidden_states=False):
        m = attention_mask.unsqueeze(-1).to(self.emb.dtype)
        e = self.emb[input_ids] * m
        h = e.cumsum(1) / m.cumsum(1).clamp(min=1)
        return type("Out", (), {"hidden_states": (e, h)})()

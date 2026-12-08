"""An Experiment from a JSON file: the route for runs that need no code.

    {"out": "runs/add_d2/",
     "task":    {"type": "arithmetic", "digits": 2, "n_items": 512},
     "backend": {"type": "hf", "model": "EleutherAI/pythia-70m"},
     "grid":    {},
     "tags":    {"model": "pythia-70m"},
     "repeats": 1,
     "metric":  "em_tf",
     "options": {"cache_dir": "cache"},
     "stages":  {"calibrate": false}}

The grid holds only what the backend reads: an HTTP backend reads "model"
from the params, so there "grid": {"model": [...]} is a real axis.  A local
HF backend has its model loaded, so its name is a label, in "tags" (a column
in every row, outside the cell id, so renaming it costs no re-run).

Every component is a spec {"type": <name>, ...}, built by the registry of
its kind (registry.py): the keys are the factory's arguments, checked
against its signature.  `python -m evalcore list` prints every registered
name with its keys.  The built-ins:

  task      file (path, name, mapping, corpus), arithmetic, log_qa, search_qa
            (a file task's path and corpus, like a .py plugin, are
            relative to the config file; out and cache_dir are relative
            to the working directory)
  backend   http (flavour, default_params, base_url, timeout), vllm
            (base_url, revision, default_params, timeout), hf (model,
            revision, dtype, device, generate, default_params), echo,
            retriever (retriever, k)
  score     graded (the items' graders, the default), ranked (ks),
            teacher_forced
  retriever bm25, dense (embedder, index, cache_dir), rerank (first,
            pair_scorer, depth), sampled (base, beta, seed)
  embedder  http (flavour, model, dimensions), hf (model, pooling, ...)
  index     exact, faiss
  pair_scorer  hf (a cross-encoder)
  analysis  attrition, summary, retrieval, value_curve, axis_curve

Top-level keys:

  out, task, backend, grid       required
  tags                           {key: value} labels on every cell: a
                                 column in the rows, not in the ids
  repeats                        default 1
  score                          how rows are scored, if not the task's own
  metric | analyses              "metric": "correct" is shorthand for
                                 attrition + summary, and "analyses" is
                                 {name: analysis spec}
  agent                          {"max_turns", "max_tool_calls"}, used when
                                 the task brings tools
  search                         {"retriever": R, "k": 3}: the agent's
                                 search tool over the task's corpus.  With
                                 "control": "none" | "oracle" | "removed",
                                 the gold controls instead (gold_search_tool)
  options                        RunOptions fields
  stages                         {stage: false} switches a stage off,
                                 and {stage: spec} replaces it with a
                                 registered stage
  plugins                        modules or .py files to import first, so
                                 their @register factories exist
  inputs                         {location: sha256} of every file the
                                 config reads ("task.path", "task.corpus",
                                 "plugins[i]").  The resolved config always
                                 records it; a config that gives it is
                                 refused unless every file still has that
                                 content, so an input edited under the same
                                 name cannot pass for the old one

Your own components register under a name and are then used like the
built-ins (see registry.py).  A retriever backend needs a score: give
"score": {"type": "ranked", "ks": [...]}.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, TypedDict, cast

from . import analyses as an
from .core.agent import AgentBackend
from .core.backends import (
    Backend,
    EchoBackend,
    HFBackend,
    HTTPBackend,
    VLLMBackend,
)
from .core.embed import Embedder, EmbeddingCache, HFEmbedder, HTTPEmbedder
from .core.search import (
    BM25,
    CorpusSearch,
    DenseRetriever,
    ExactIndex,
    FaissIndex,
    HFCrossEncoder,
    Index,
    PairScorer,
    Reranker,
    Retriever,
    RetrieverBackend,
    SampledRetriever,
    ScoredRetriever,
    gold_by_item,
    gold_search_tool,
)
from .core.spec import Item, file_sha256, grid
from .core.tools import Tool
from .evaluation.retrieval import score_ranked
from .pipeline import Experiment, RunOptions, Stage
from .registry import ConfigError, build, recording, register, resolve
from .tasks.arithmetic import arithmetic_task
from .tasks.base import Task
from .tasks.graders import make_score, score_teacher_forced
from .tasks.log_qa import log_qa_task
from .tasks.search_qa import search_qa

__all__ = ["ConfigError", "TaskSpec", "from_config"]

_TOP = {"out", "task", "backend", "grid", "tags", "repeats", "score", "metric",
        "analyses", "options", "stages", "agent", "search", "plugins",
        "inputs"}


def _check(section: Mapping[str, Any], allowed: set[str], where: str,
           required: Sequence[str] = ()) -> None:
    unknown = set(section) - allowed
    if unknown:
        raise ConfigError(f"{where}: unknown key(s) {sorted(unknown)}. "
                          f"Allowed: {sorted(allowed)}")
    for key in required:
        if key not in section:
            raise ConfigError(f"{where}: '{key}' is required")


@dataclass
class TaskSpec:
    """What a task factory returns when a Task alone is not enough: the
    corpus it searches (for retrievers and the search tool) and the tools
    it brings.  A factory may return a plain Task instead."""

    task: Task
    docs: dict[str, str] | None = None
    tools: list[Tool] = field(default_factory=list)


# --- tasks --------------------------------------------------------------------

def _corpus(path: str) -> dict[str, str]:
    docs: dict[str, str] = {}
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        rec = json.loads(line)
        if set(rec) != {"id", "text"}:
            raise ConfigError(f"corpus {path}:{n}: each line must be exactly "
                              f'{{"id", "text"}}, got {sorted(rec)}')
        if str(rec["id"]) in docs:
            raise ConfigError(f"corpus {path}:{n}: duplicate id {rec['id']!r}")
        docs[str(rec["id"])] = str(rec["text"])
    return docs


@register("task", "file")
def _file_task(path: str, name: str | None = None,
               mapping: Mapping[str, Any] | None = None,
               corpus: str | None = None) -> TaskSpec:
    """Canonical (or, with `mapping`, foreign) JSONL.  `corpus` is a JSONL
    of {"id", "text"} for tasks scored by retrieval or searched by tool."""
    return TaskSpec(Task.from_file(path, name, mapping),
                    _corpus(corpus) if corpus is not None else None)


register("task", "arithmetic")(arithmetic_task)
register("task", "log_qa")(log_qa_task)


@register("task", "search_qa")
def _search_qa(n_towns: int = 20, seed: int = 0, k: int = 3) -> TaskSpec:
    task, search = search_qa(n_towns, seed, k)
    return TaskSpec(task, search.docs, [search.tool])


# --- backends -----------------------------------------------------------------

@register("backend", "http")
def _http(flavour: str, default_params: Mapping[str, Any] | None = None,
          base_url: str | None = None, timeout: float = 120.0,
          answer_top_k: int | None = None) -> Backend:
    """API key from the environment ($ANTHROPIC_API_KEY, ...).
    `answer_top_k`: the partial answers read from the first token's top k
    (flavours that return top log probabilities)."""
    return HTTPBackend(flavour, base_url=base_url, timeout=timeout,
                       default_params=default_params,
                       answer_top_k=answer_top_k)


@register("backend", "vllm")
def _vllm(base_url: str, revision: str | None,
          default_params: Mapping[str, Any] | None = None,
          timeout: float = 120.0, answer_top_k: int | None = None,
          prompt_answers: bool = False,
          open_prefix_check: str = "all") -> Backend:
    """A vLLM server.  `revision` is required (null states that the weights
    are fixed by their path).  API key, if the server wants one, from
    $VLLM_API_KEY.  The answers read: `prompt_answers` (exact, from prompt
    log probabilities) or `answer_top_k` (partial), not both.
    `open_prefix_check`: "all" or "answers" (`VLLMBackend`)."""
    return VLLMBackend(base_url, revision=revision, timeout=timeout,
                       default_params=default_params,
                       answer_top_k=answer_top_k,
                       prompt_answers=prompt_answers,
                       open_prefix_check=open_prefix_check)


def _hf_load(head: str, model: str, revision: str | None, dtype: str,
             device: str | None) -> tuple[Any, Any]:
    """A transformers model and tokenizer at `revision`, on `device`."""
    import torch
    import transformers as tf
    cls = {"causal": tf.AutoModelForCausalLM, "encoder": tf.AutoModel,
           "pair": tf.AutoModelForSequenceClassification}[head]
    m = cls.from_pretrained(model, revision=revision,
                            dtype=getattr(torch, dtype)).eval()
    if device:
        m = m.to(device)
    return m, tf.AutoTokenizer.from_pretrained(model, revision=revision)


@register("backend", "hf")
def _hf(model: str, revision: str | None = None, dtype: str = "float32",
        device: str | None = None, generate: bool = False,
        default_params: Mapping[str, Any] | None = None,
        answer_top_k: int | None = None,
        chat_template_kwargs: Mapping[str, Any] | None = None,
        open_prefix_check: str = "all") -> Backend:
    """`answer_top_k`: list the k most probable first reply tokens beside
    an answers read.  `chat_template_kwargs`: passed to the chat template
    (Llama 3.2's date_string).  `open_prefix_check`: "all" or "answers"
    (`HFBackend`)."""
    m, tok = _hf_load("causal", model, revision, dtype, device)
    return HFBackend(m, tok, device=device, generate=generate,
                     default_params=default_params, answer_top_k=answer_top_k,
                     chat_template_kwargs=chat_template_kwargs,
                     open_prefix_check=open_prefix_check)


@register("backend", "echo")
def _echo(latency: float = 0.0) -> Backend:
    """Reverses the prompt: offline plumbing checks."""
    return EchoBackend(latency=latency)


@register("backend", "retriever")
def _retriever_backend(retriever: Mapping[str, Any], k: int, *,
                       task: TaskSpec) -> Backend:
    """A retriever evaluated on its own over the task's corpus."""
    if task.docs is None:
        raise ConfigError("backend: a retriever needs a corpus (search_qa, or "
                          "a file task with 'corpus')")
    return RetrieverBackend(build("retriever", retriever, "backend.retriever",
                                  docs=task.docs), k=k)


# --- scores -------------------------------------------------------------------

@register("score", "graded")
def _graded(default: str | Mapping[str, Any] | None = None) -> Any:
    """Each item's own grader and gold (`default` for items naming none)."""
    return make_score(default=default)


@register("score", "ranked")
def _ranked(ks: Sequence[int], *, task: TaskSpec) -> Any:
    """recall@k, hit@k, nDCG@k for k in ks, and RR, against gold_docs."""
    _require_gold_docs(task.task.items, "score",
                       ", and ranked scoring needs them")
    return score_ranked(ks=ks)


def _require_gold_docs(items: Sequence[Item], where: str,
                       why: str = "") -> None:
    """Refuse items without `gold_docs`, naming the count and the first."""
    missing = [it.item_id for it in items if "gold_docs" not in it.payload]
    if missing:
        raise ConfigError(f"{where}: {len(missing)} item(s) have no "
                          f"'gold_docs' (e.g. {missing[0]!r}){why}")


register("score", "teacher_forced")(lambda: score_teacher_forced)


# --- retrieval components -----------------------------------------------------

@register("retriever", "bm25")
def _bm25(k1: float = 1.2, b: float = 0.75, *,
          docs: Mapping[str, str]) -> Retriever:
    return BM25(docs, k1, b)


@register("retriever", "dense")
def _dense(embedder: Mapping[str, Any], index: Mapping[str, Any] | None = None,
           cache_dir: str | None = None, ann_sample: int = 200, ann_k: int = 10,
           min_ann_recall: float = 0.95, *,
           docs: Mapping[str, str]) -> Retriever:
    """`index` defaults to exact search."""
    emb: Embedder = build("embedder", embedder, "retriever.embedder")
    idx: Index = build("index", index or {"type": "exact"}, "retriever.index")
    return DenseRetriever(docs, emb, idx,
                          cache=EmbeddingCache(cache_dir) if cache_dir else None,
                          ann_sample=ann_sample, ann_k=ann_k,
                          min_ann_recall=min_ann_recall)


def _require_scored(r: Retriever, where: str) -> ScoredRetriever:
    """`r` if it can score every document (BM25, or dense retrieval over
    the exact index).  Otherwise it is refused here, when the config is
    built, rather than producing error rows mid-run."""
    exact = not isinstance(r, DenseRetriever) or (
        isinstance(r.index, ExactIndex) and r.index.exact)
    if not hasattr(r, "score_all") or not exact:
        raise ConfigError(f"{where}: this retriever cannot give every "
                          f"document's score (use bm25, or dense with the "
                          f"exact index)")
    return cast(ScoredRetriever, r)       # checked just above


@register("retriever", "sampled")
def _sampled(base: Mapping[str, Any], beta: float | str, seed: int, *,
             docs: Mapping[str, str]) -> Retriever:
    """k documents drawn with probability proportional to exp(beta s).  JSON
    has no infinity, so beta = inf is written "inf"."""
    if isinstance(beta, str) and beta != "inf":
        raise ConfigError(f'retriever.beta: a number or "inf", got {beta!r}')
    b = _require_scored(build("retriever", base, "retriever.base", docs=docs),
                        "retriever.base")
    return SampledRetriever(b, float(beta), seed)


@register("retriever", "rerank")
def _rerank(first: Mapping[str, Any], pair_scorer: Mapping[str, Any],
            depth: int, *, docs: Mapping[str, str]) -> Retriever:
    scorer: PairScorer = build("pair_scorer", pair_scorer,
                               "retriever.pair_scorer")
    return Reranker(build("retriever", first, "retriever.first", docs=docs),
                    scorer, docs, depth)


@register("embedder", "http")
def _http_embedder(flavour: str, model: str, dimensions: int | None = None,
                   base_url: str | None = None, timeout: float = 60.0,
                   batch_size: int = 100) -> Embedder:
    """API key from the environment, never from the config file."""
    return HTTPEmbedder(flavour, model, dimensions, base_url=base_url,
                        timeout=timeout, batch_size=batch_size)


@register("embedder", "hf")
def _hf_embedder(model: str, pooling: str, revision: str | None = None,
                 dtype: str = "float32", device: str | None = None,
                 prefixes: Mapping[str, str] | None = None,
                 max_length: int = 512) -> Embedder:
    m, tok = _hf_load("encoder", model, revision, dtype, device)
    return HFEmbedder(m, tok, pooling=pooling, prefixes=prefixes,
                      max_length=max_length, device=device)


register("index", "exact")(ExactIndex)
register("index", "faiss")(FaissIndex)


@register("pair_scorer", "hf")
def _hf_cross_encoder(model: str, revision: str | None = None,
                      dtype: str = "float32", device: str | None = None,
                      max_length: int = 512) -> PairScorer:
    m, tok = _hf_load("pair", model, revision, dtype, device)
    return HFCrossEncoder(m, tok, max_length=max_length, device=device)


# --- analyses -----------------------------------------------------------------
# Explicit signatures rather than **kwargs, so a misspelt key is refused
# when the config is read, not hours later in the analyse stage.

register("analysis", "attrition")(an.attrition_table)


@register("analysis", "summary")
def _summary(metric: str, by: Sequence[str] | None = None, n_boot: int = 5000,
             seed: int = 0, alpha: float = 0.05, method: str = "bca",
             label: str | None = None, floor: Mapping[str, float] | None = None,
             higher_is_better: bool = True) -> an.Analysis:
    return an.summary(metric, by, n_boot=n_boot, seed=seed, alpha=alpha,
                      method=method, label=label, floor=floor,
                      higher_is_better=higher_is_better)


@register("analysis", "retrieval")
def _retrieval(metrics: Sequence[str] | None = None,
               by: Sequence[str] | None = None, n_boot: int = 5000,
               seed: int = 0, alpha: float = 0.05,
               method: str = "bca") -> an.Analysis:
    return an.retrieval_table(metrics, by, n_boot=n_boot, seed=seed,
                              alpha=alpha, method=method)


@register("analysis", "value_curve")
def _value_curve(x: str, value: str, levels: Sequence[float] = (),
                 n_boot: int = 1000, seed: int = 0, alpha: float = 0.05,
                 log_x: bool = True) -> an.Analysis:
    return an.value_curve(x, value, levels, n_boot=n_boot, seed=seed,
                          alpha=alpha, log_x=log_x)


@register("analysis", "axis_curve")
def _axis_curve(x: str, n_boot: int = 1000, seed: int = 0,
                alpha: float = 0.05, log_x: bool = True) -> an.Analysis:
    return an.axis_curve(x, n_boot=n_boot, seed=seed, alpha=alpha, log_x=log_x)


# --- the experiment -----------------------------------------------------------

def _plugins(names: Sequence[str], base: Path | None) -> None:
    """Import each plugin (a module name, or a .py path relative to the
    config file), so its @register factories exist before anything is
    built."""
    for name in names:
        if name.endswith(".py"):
            path = Path(name) if base is None else base / name
            if not path.exists():
                raise ConfigError(f"plugins: no file {str(path)!r}")
            mod_name = f"evalcore_plugin_{path.stem}"
            spec = importlib.util.spec_from_file_location(mod_name, path)
            assert spec is not None and spec.loader is not None
            module = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = module
            spec.loader.exec_module(module)
        else:
            importlib.import_module(name)


class _StageArgs(TypedDict, total=False):
    """The Experiment keyword arguments a config's "stages" can set, typed,
    so that `**_stages(...)` cannot be read as filling any other field."""
    calibrate: Stage | None
    dry_run: Stage | None
    execute: Stage | None
    analyse: Stage | None
    report: Stage | None


def _stages(spec: Mapping[str, Any]) -> _StageArgs:
    _check(spec, set(Experiment.STAGES), "stages")
    out: dict[str, Stage | None] = {}
    for name, s in spec.items():
        if s is False:
            out[name] = None
        elif s is True:
            raise ConfigError(f"stages.{name}: true is the default. Give "
                              f"false (off) or a registered stage")
        else:
            out[name] = build("stage", s, f"stages.{name}")
    # every key is one of Experiment.STAGES (checked above), the
    # _StageArgs keys
    return cast(_StageArgs, out)


def _inputs_beside(cfg: dict[str, Any], base: Path) -> None:
    """Make a file task's relative `path` and `corpus` absolute, resolved
    against `base` (the config file's directory), in place.  Files a config
    reads are found beside it, like its .py plugins, so the config and its
    data move together.  Files a run writes (`out`, `cache_dir`) stay
    relative to the working directory.  The resolved config is written
    beside the sink, which may be in another directory, so it records the
    absolute paths."""
    if "task" not in cfg:
        return                      # _build reports the missing key
    task = cfg["task"]
    if not (isinstance(task, dict) and "type" in task
            and task["type"] == "file"):
        return
    for key in ("path", "corpus"):
        if (key in task and isinstance(task[key], str)
                and not Path(task[key]).is_absolute()):
            task[key] = str((base / task[key]).resolve())


def input_files(cfg: Mapping[str, Any]) -> dict[str, str]:
    """{location: path as the config gives it} of every file a config
    reads: a file task's path and corpus, and each .py plugin."""
    out: dict[str, str] = {}
    task = cfg.get("task")
    if isinstance(task, Mapping) and task.get("type") == "file":
        for key in ("path", "corpus"):
            if isinstance(task.get(key), str):
                out[f"task.{key}"] = task[key]
    for i, n in enumerate(cfg.get("plugins", [])):
        if isinstance(n, str) and n.endswith(".py"):
            out[f"plugins[{i}]"] = n
    return out


def _input_digests(resolved: Mapping[str, Any]) -> dict[str, str]:
    """{location: sha256} of the files the resolved config reads.  Its
    task paths are already absolute when the config had a base, and its
    plugin paths always are; a relative one is relative to the working
    directory, where the build read it."""
    return {loc: file_sha256(Path(path)) for loc, path in
            sorted(input_files(resolved).items())}


def _check_inputs(given: Any, found: Mapping[str, str]) -> None:
    if not isinstance(given, Mapping):
        raise ConfigError(f"inputs: expected {{location: sha256}}, got {given!r}")
    if set(given) != set(found):
        raise ConfigError(f"inputs: lists {sorted(given)}, but the config "
                          f"reads {sorted(found)}")
    for loc in sorted(found):
        if given[loc] != found[loc]:
            raise ConfigError(f"inputs: {loc} has sha256 {found[loc][:12]}..., "
                              f"not the {str(given[loc])[:12]}... the config "
                              f"records: the file changed")


def from_config(source: str | Path | Mapping[str, Any], *,
                base: Path | None = None,
                out: str | Path | None = None) -> Experiment:
    """An Experiment from a config file or dict (see the module docstring).

    A file's relative inputs (a file task's path and corpus, .py plugins)
    are found beside it.  A dict has no file, so its relative inputs are
    found against `base` when given (a workspace passes its own
    directory), else against the working directory.  `base` with a file
    is refused: the file's directory is its base.

    The experiment carries the RESOLVED config in `.config`: the config as
    given, with every component spec (nested ones too) showing every
    argument its factory took, defaults included, and repeats, tags and
    the full options written out.  The run writes it beside the sink, so
    a run records what it ran even after a default changes in the code,
    and the file is itself a config that rebuilds the same job.

    `out`, when given, replaces the config's "out" (the command line's
    --out), and the resolved config records the value used."""
    if isinstance(source, (str, Path)):
        if base is not None:
            raise ConfigError("base: a config file's inputs are found beside "
                              "it; base is for a dict")
        base, cfg = Path(source).parent, json.loads(Path(source).read_text())
    else:
        # a JSON round trip: the config must be JSON anyway, and fresh
        # string objects keep `resolve`'s identity matching unambiguous
        try:
            cfg = json.loads(json.dumps(dict(source)))
        except TypeError as exc:
            raise ConfigError(f"config: not JSON ({exc})") from exc
    if out is not None:
        cfg["out"] = str(out)
    if base is not None:
        _inputs_beside(cfg, base)
    with recording() as rec:
        exp = _build(cfg, base)
    resolved = resolve(cfg, rec)
    if "plugins" in cfg:
        # a .py plugin is found relative to the config file, but the
        # resolved config is written beside the sink, which may be in
        # another directory, so the resolved .py paths are absolute
        resolved["plugins"] = [
            str(((base / n) if base is not None else Path(n)).resolve())
            if n.endswith(".py") else n for n in cfg["plugins"]]
    found = _input_digests(resolved)
    if "inputs" in cfg:
        _check_inputs(cfg["inputs"], found)
    resolved["inputs"] = found
    resolved["repeats"] = exp.repeats
    resolved["tags"] = dict(cfg.get("tags", {}))
    resolved["options"] = asdict(exp.options)
    if isinstance(exp.backend, AgentBackend):     # built here, not by a factory
        resolved["agent"] = {"max_turns": exp.backend.max_turns,
                             "max_tool_calls": exp.backend.max_tool_calls}
    exp.config = resolved
    return exp


def _build(cfg: dict[str, Any], base: Path | None) -> Experiment:
    _check(cfg, _TOP, "config", required=("out", "task", "backend", "grid"))
    _plugins(cfg.get("plugins", []), base)

    made = build("task", cfg["task"], "task")
    ts = made if isinstance(made, TaskSpec) else TaskSpec(made)
    backend: Backend = build("backend", cfg["backend"], "backend", task=ts)
    retrieving = isinstance(backend, RetrieverBackend)
    if retrieving and "score" not in cfg:
        raise ConfigError('score: a retriever backend is scored by ranking, so '
                          'give "score": {"type": "ranked", "ks": [...]}')
    task = (replace(ts.task, score=build("score", cfg["score"], "score",
                                         task=ts))
            if "score" in cfg else ts.task)

    tools = [] if retrieving else list(ts.tools)
    if retrieving and ("agent" in cfg or "search" in cfg):
        raise ConfigError("agent / search: not used when the backend is a "
                          "retriever")
    if "search" in cfg:
        search = dict(cfg["search"])
        _check(search, {"retriever", "k", "control"}, "search",
               required=("retriever", "k"))
        if ts.docs is None or not tools:
            raise ConfigError("search: this task has no corpus to search")
        r = build("retriever", search["retriever"], "search.retriever",
                  docs=ts.docs)
        if "control" in search:
            _require_gold_docs(task.items, "search.control")
            scored = _require_scored(r, "search.retriever")
            try:
                tools = [gold_search_tool(scored, gold_by_item(task.items),
                                          ts.docs, search["control"],
                                          k=search["k"])]
            except ValueError as exc:       # a bad mode or k, duplicate items
                raise ConfigError(f"search.control: {exc}") from exc
        else:
            tools = [CorpusSearch(ts.docs, r, k=search["k"]).tool]
    if tools:
        agent = dict(cfg.get("agent", {}))
        _check(agent, {"max_turns", "max_tool_calls"}, "agent")
        backend = AgentBackend(backend, tools, **agent)
    elif "agent" in cfg:
        raise ConfigError("agent: this task brings no tools")

    if "metric" in cfg and "analyses" in cfg:
        raise ConfigError("give 'metric' (shorthand) or 'analyses', not both")
    analyses = ({name: build("analysis", spec, f"analyses.{name}")
                 for name, spec in cfg["analyses"].items()}
                if "analyses" in cfg else None)
    opts = dict(cfg.get("options", {}))
    _check(opts, set(RunOptions.__dataclass_fields__), "options")
    tags = cfg.get("tags", {})
    if not isinstance(tags, Mapping):
        raise ConfigError(f"tags: expected {{key: value}}, got {tags!r}")
    return Experiment(task, backend, grid(cfg["grid"], tags=tags), cfg["out"],
                      repeats=cfg.get("repeats", 1), metric=cfg.get("metric"),
                      analyses=analyses, options=RunOptions(**opts),
                      **_stages(cfg.get("stages", {})))

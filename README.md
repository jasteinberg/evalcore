# evalcore

Evalcore is a small, backend-agnostic harness for running evaluations of language
models and analysing them with a set of statistical tools: cluster bootstrap
intervals, paired comparisons, effective sample sizes and multiple-comparison
corrections.

*<small>Drafted with the assistance of Claude (Anthropic).</small>*

The same core runs a rate-limited API sweep and a batched local forward
pass with activation capture. Every model call is content-addressed, so a
sweep that dies eight hours in resumes where it stopped, and nothing is
paid for twice. Failures are recorded as rows rather than dropped, and every
interval resamples the right unit (the cluster, not the row), so a table
says what the data can actually resolve.

## Quick start

```bash
python -m pip install -e ".[http,dev]"     # extras: http, hf, retrieval, ray, dev
make check                                 # ruff, mypy and pytest, as CI runs them
```

By default the tests read Hugging Face tokenizers from the local cache
only, and a test whose tokenizer is not cached is skipped.
`EVALCORE_TEST_HUB_DOWNLOADS=1 make check` downloads each missing
tokenizer at its pinned commit, as CI's full jobs do. The variable accepts
only `0` or `1`.

From Python:

```python
from evalcore import Experiment, HTTPBackend, RunOptions, grid
from evalcore.tasks.log_qa import log_qa_task

exp = Experiment(
    task=log_qa_task(n_traces=20),
    backend=HTTPBackend("anthropic", default_params={"max_tokens": 200}),
    cells=grid({"model": ["claude-haiku-4-5"]}),
    out="runs/log_qa/",                # a directory: every output of the run goes here
    metric="correct",
    options=RunOptions(prices={"in": 1.0, "out": 5.0}, max_cost=2.0),
)
res = exp.run()        # calibrate -> dry run -> execute -> analyse -> report
print(res.analysis["summary"])
```

Alternatively from a JSON config file (the format is documented at the top of
`evalcore/config.py`):

```bash
python -m evalcore run experiment.json --dry-run   # calibrate (a few real calls), plan, cost
python -m evalcore run experiment.json             # halts above max_cost unless --yes
python -m evalcore run experiment.json --out runs/other/   # the outputs elsewhere
python -m evalcore summarize runs/log_qa/rows.jsonl   # what the run did, from its event log
python -m evalcore list                            # every component a config can name, with its keys
```

A JSON config names where the outputs go (`out`, a directory; see
Outputs) and every component by type, with that component's own
arguments:

```json
{"out": "runs/log_qa/",
 "task":    {"type": "log_qa", "n_traces": 20},
 "backend": {"type": "http", "flavour": "anthropic",
             "default_params": {"max_tokens": 200}},
 "grid":    {"model": ["claude-haiku-4-5"]},
 "metric":  "correct",
 "options": {"prices": {"in": 1.0, "out": 5.0}, "max_cost": 2.0,
             "attempts": 3}}
```

Only `out`, `task`, `backend` and `grid` are required, and a config gives
only the values that differ from a default. Here `n_traces` replaces
`log_qa`'s default of 50, `max_cost` and `prices` set a budget the default
leaves unset, and `attempts` lowers the retries from 5. Every other value
takes its default, and the run writes every value it used to
`runs/log_qa/rows.jsonl.config.json` (see Writing a config).

## Architecture

There are entry points at four layers. Each layer adds something to the
one beneath it, and the table lists them from the bottom up:

| entry point | module | adds to the layer beneath |
|---|---|---|
| `execute(units, backend, render, score, out)` | `core/runner.py` | (the loop itself) one row per unit, the cache, resume, row statuses, the manifest |
| `task.run(cells, backend, out)` | `tasks/base.py` | the task's own `render` and `score` |
| `Experiment(task, backend, cells, out).run()` | `pipeline.py` | calibration, the cost check, analysis and the report, around the loop |
| `from_config("x.json")`, `python -m evalcore run x.json` | `config.py` | the `Experiment` built from JSON |

`Experiment.run()` calls its stages in order (see The harness loop); the
execute stage calls `core.runner.execute`. The scripts in `examples/` call
`execute` directly, so each step is visible, and skip calibration, the
cost check and the report.

### LLM evals

An LLM eval runs a language model, or a system built around one, on a
fixed set of inputs and scores each output against a reference answer, a
grading rule or a judge's criteria. Designing one fixes three things:

- **An estimand**: the number the eval is meant to measure, defined on a
  population of questions. For example, the fraction of last month's
  support tickets that get an answer a domain expert would accept.
- **A sampling frame**: how the items, prompts, generations and graders
  are drawn. This is what sets the error bar.
- **A scoring function**: the map from a response to a number, such as
  exact match, a test suite, a rubric or a judge.

Unlike a software test, the output is
sampled and the inputs are a finite sample of the questions the eval
covers, so the score it reports, usually the fraction correct, is an
estimate with an error bar:

$$
\theta = \mathbb{E}_{x \sim \mathcal{D}}\,\mathbb{E}_{y \sim M(\cdot \mid x)}\big[s(y, x)\big],
$$

where $x$ is an item drawn from the population $\mathcal{D}$, $y$ is the
model's response and $s(y, x)$ its score. Two consequences:

- **Items are the sampling unit.** The error bar shrinks with the number
  of independent items, not of model calls, so repeats and paraphrases of
  one item count as one cluster (see Clustered resampling).
- **A score belongs to the whole setup.** The template, decoding settings,
  tools, items, grader and judge all change $\theta$, and evalcore records
  each of them with the run.

No amount of data fixes an eval that measures the wrong thing
([Bowman & Dahl, 2021](https://arxiv.org/abs/2104.02145)), or one whose
items the model saw in training. [Miller, 2024](https://arxiv.org/abs/2411.00640)
introduces evals as statistical experiments.

A few terms that recur below and across the field:

| term | means |
|---|---|
| harness | the code that turns items into model calls and responses into scores. evalcore is one |
| scaffold | the loop around a model in an agent: tool definitions, retries, context management |
| rubric | an explicit list of criteria a response must meet, checked by a person or a judge |
| judge | a model used to score another model's output (LLM-as-judge) |
| verifier | a program that decides whether an attempt succeeded, such as a test suite or a compiler |
| golden set | a small, human-checked dataset treated as ground truth |

### Items, gold answers and graders

The inputs of an eval are its *items*. An item has an `id`, a `prompt`
and a `gold` answer, the reference ("gold standard") the response is
judged against. In a task file each item is one JSON record:

```json
{"id": "w0", "prompt": "How many times does the letter 'r' occur in the word 'strawberry'? Answer with a number.", "gold": 3, "grader": "numeric"}
```

A *grader*, named by the item, compares the response with the gold and
returns `correct` (1.0 or 0.0). The built-in graders, in
`tasks/graders.py`:

| grader | correct when the response |
|---|---|
| `exact` | equals the gold after normalisation (lower-cased, punctuation dropped, whitespace collapsed), or one of a list of acceptable answers |
| `contains` | contains the gold. This rewards verbose answers, so prefer `exact` with `extract` |
| `numeric` | gives the gold number, within an optional tolerance |
| `choice` | picks the gold option letter |
| `yes_no` | answers yes or no as the gold does |
| `label` | names exactly one of a closed set of options, and it is the gold |
| `set_f1` | lists exactly the gold set of identifiers |
| `abstain` | declines, for questions with no available answer |

The gold is computed exactly for the generated tasks that ship with
evalcore, written by people for most benchmarks, and replaced by a
language-model judge with stated criteria where no single answer can be
checked (see Judges). An error in the gold shifts the score however many
items are run, so no error bar covers it, and the rate of gold errors
caps the highest score a model can legitimately be credited with. A response the grader cannot
read is recorded as `unparsed` rather than wrong, and counted in
attrition.

### Configs and defaults

#### Writing a config

A config holds the four required keys and only the values that differ
from a default. Everything left out takes its default, and the run writes
every value it used to its resolved config.

1. The required keys. This config runs offline (the echo backend):

   ```json
   {"out": "runs/demo/",
    "task": {"type": "log_qa"},
    "backend": {"type": "echo"},
    "grid": {"model": ["echo"]}}
   ```

2. `python -m evalcore list task` prints each task's arguments with their
   defaults, `log_qa(n_traces=50, fmt='log', ..., seed=0, ...)`. Add only
   the arguments to change, and `metric` for a bootstrap summary of a
   score column:

   ```json
   "task": {"type": "log_qa", "n_traces": 20},
   "metric": "correct"
   ```

3. The run's options (`RunOptions`: workers, attempts, cache, cost limit,
   ...) work the same way: `"options": {"attempts": 3}` changes the retry
   count from 5 and leaves every other option at its default.

4. `python -m evalcore run demo.json --dry-run` builds the experiment and
   plans it. After a run, `runs/demo/rows.jsonl.config.json` is the
   resolved config: every key, given or defaulted (see The resolved
   config).

#### Config structure

A config is a JSON object describing one experiment. Its four required
keys are `out` (where the rows go), `task`, `backend` and `grid`. Each
component in it, such as the task or the backend, is written as a
*spec*: an object whose `type` names the component and whose other keys
are that component's arguments.

```json
{"type": "log_qa", "n_traces": 3}
```

The names a `type` can take are the ones registered for that kind of
component. `python -m evalcore list` prints every registered name with
its arguments and their defaults:

```
task:
  log_qa(n_traces=50, fmt='log', n_spans=20, max_depth=3, ..., seed=0, p_error=0.15, p_retry=0.6)
  search_qa(n_towns=20, seed=0, k=3)
backend:
  http(flavour, default_params=None, base_url=None, timeout=120.0, answer_top_k=None)
  vllm(base_url, revision, default_params=None, timeout=120.0, answer_top_k=None, prompt_answers=False, open_prefix_check='all')
```

#### Building components from specs

Behind every registered name is a *factory*: a Python function or class
that builds the component. A factory is registered under a kind and a
name, for example

```python
@register("backend", "my_server")
def my_server(url: str, model: str, timeout: float = 60.0) -> Backend:
    return MyServerBackend(url, model, timeout)
```

`from_config` reads the config and hands each spec to the registry of its
kind. The registry looks up the factory named by `type` and calls it with
the spec's other keys as keyword arguments. A spec nested inside another
(a retriever inside a backend, an embedder inside a retriever) is built
the same way.

There is no separate schema file. The factory's Python signature is the
schema, and the registry checks each spec against it before calling the
factory:

- **A parameter with no default must be given.** Leaving it out is
  refused: `backend 'http' requires ['flavour']`.
- **A parameter with a default may be left out**, and the factory's
  default is used. These are the optional arguments.
- **A key that is not a parameter is refused by name**, with the list of
  allowed keys: `unknown key(s) ['n_trace'] for task 'log_qa'. Allowed:
  ['fmt', 'max_depth', 'n_spans', 'n_traces', ...]`. Without this check a
  misspelt key would be silently ignored, and the run would use the
  default without anyone noticing.

So a config only needs the required arguments plus the ones whose
defaults you want to change. A factory that takes `**kwargs` accepts any
key and does its own checking. Parameters after a `*` (keyword-only) are
not set from the config at all: they are context that the experiment
supplies, such as the corpus a retriever searches, and a spec that tries
to set one is refused.

Configs written in Python (see Configs written in Python) are built
through the same registry and follow the same rules.

#### The built-in tasks

The built-in task names are registered in `config.py`, each on a
function in `tasks/`:

| config `type` | function | module |
|---|---|---|
| `file` | `Task.from_file`: a JSONL task file (`path`; optional `name`, `mapping`, `corpus`) | `tasks/base.py` |
| `arithmetic` | `arithmetic_task` | `tasks/arithmetic.py` |
| `log_qa` | `log_qa_task` | `tasks/log_qa.py` |
| `search_qa` | `search_qa` | `tasks/search_qa.py` |

A new module in `tasks/` has no config name until a `register("task",
...)` call gives it one, in `config.py` or in a plugin (see Your
components in a config). [docs/custom-task.md](docs/custom-task.md)
walks through five ways of writing a task, each going further than the
one before: a JSONL task file, a task built in Python, a task with a
registered name, a task with its own render and grader, and a built-in
task. The first alone is enough for most experiments.

#### The resolved config

While `from_config` builds the components, each registry records the spec
it built with every argument filled in: the ones the config gave, and the
defaults for the rest, nested specs included. Once everything is built,
these complete specs replace the ones in the config, and `from_config`
adds `repeats`, `tags` and every field of `options`, again with defaults
written out. The result is the *resolved config*. It is kept in memory as
`exp.config`, and nothing is written to disk at this point.

The file `<out>.config.json` is written when the experiment runs, by its
last stage. `exp.run()` goes through calibrate, dry run, execute, analyse
and report, and the report stage writes the resolved config beside
`run.json`. An experiment built in Python rather than from a config has
no resolved config, so the report stage saves a copy of the script
instead (`<out>.script.py`). In both cases, uncommitted changes to the
package are saved as `<out>.repo.patch`.

The resolved config serves two purposes. It records exactly what ran,
even if a default later changes in the code. And it is itself a valid
config: passing it to `from_config` rebuilds the same job.

For example, the five-key config

```json
{"out": "runs/log_qa.jsonl", "task": {"type": "log_qa", "n_traces": 3},
 "backend": {"type": "echo"}, "grid": {"model": ["echo"]}, "metric": "correct"}
```

resolves to

```json
{
 "out": "runs/log_qa.jsonl",
 "task": {
  "type": "log_qa",
  "n_traces": 3,
  "fmt": "log",
  "n_spans": 20,
  "max_depth": 3,
  "types": ["count", "slowest", "first_fail", "any_fail", "parent", "retries", "total_ms", "failed_ids", "attr", "absent"],
  "position": null,
  "seed": 0,
  "p_error": 0.15,
  "p_retry": 0.6
 },
 "backend": {
  "type": "echo",
  "latency": 0.0
 },
 "grid": {"model": ["echo"]},
 "metric": "correct",
 "inputs": {},
 "repeats": 1,
 "tags": {},
 "options": {
  "workers": null,
  "batch_size": null,
  "attempts": 5,
  "resume": true,
  "retry_errors": true,
  "limit": null,
  "cache_dir": null,
  "events": true,
  "calibrate_n": 5,
  "recalibrate": false,
  "calibration_max_age_h": 24.0,
  "prices": null,
  "max_cost": null,
  "confirm": false,
  "dry_run_only": false
 }
}
```

The resolved config also records `"inputs"`, the sha256 of every file the
config reads (a file task's `path` and `corpus`, each `.py` plugin),
keyed by location (`"task.path"`). A config that gives `"inputs"` is
refused unless every file still has that content, so an input edited
under the same name cannot pass for the one a run used. A config given as
a dict finds its relative inputs against `from_config(d, base=...)` when
`base` is given.

A request parameter such as `max_tokens` can be set in two places:

- **`backend.default_params`** applies to every request the backend sends.
  It is part of the backend's identity, so changing it re-runs every unit.
- **A grid axis**, `"grid": {"model": [...], "max_tokens": [256, 1024]}`,
  varies it across cells and records it as a column in every row.

A value in the request overrides the backend's default. No backend
supplies one of its own: a request to Anthropic with no `max_tokens` from
either place is not sent, and its row is an `error` that names both places.

## Types of Experiments

Each kind of experiment is a choice of what the `Request` carries and
which backend answers it. Everything after that, the cache, resume,
statuses and statistics, is the same for all of them.

| experiment | the request carries | backend | the row gets (`meta_*`) | analyse with |
|---|---|---|---|---|
| graded generation | `messages`, sampling `params` | `HTTPBackend`, `HFBackend(generate=True)`, `FunctionBackend` | `text`, token counts (`out_tokens` is the billed output, thinking included), `truncated` | a grader (`make_score`), `summarize`, `paired_bootstrap` for two conditions |
| teacher-forced scoring | `target`: the continuation to score | `HFBackend` | per target token `logp` and `argmax_ok`, plus `sum_logp` and `em_tf` | `tasks.graders.score_teacher_forced`, `axis_curves` along a model axis |
| candidate scoring | `candidates`: token ids, prompt as text or `input_ids` | `HFBackend` | `cand_logp` over the full vocabulary, `cand_mass`, `leakage`, `top1_id` | your own `score`, `value_curves` along a swept setting |
| forced choice over answers | `answers`: the allowed replies as text, of any length in tokens, each a string or a class of forms read as one answer (`leading_space_forms`: "4" and " 4"; `wrapped_forms`: also "**4" and " **4"), prompt as `messages` | `HFBackend` and `VLLMBackend(prompt_answers=True)` (every answer read); `HTTPBackend("openai")`, `VLLMBackend` with `answer_top_k=k` (one-token answers in the first token's top k) | `answer_logp` (log P(the reply begins with a), full softmax, not renormalised), `answer_mass`, `answer_leakage`, `answer_law` = P(a)/`answer_mass` (None when an answer is unread), `answer_complete`, `answer_ids`, `answer_tokens`; with classes `answer_form_logp` per form | `answer_mass` beside every law; `sampled_answer_law` for the law from sampled replies on any model |
| activation capture | any of the above | `HFBackend(probe=...)` | what the probe's `collect` returns. Arrays go to an `.npz` sidecar named in `meta_arrays` | `load_arrays` |
| interventions (patching, steering) | any of the above | `HFBackend(probe=...)` whose hook returns a replacement output | as above | one backend per setting: the probe's identity names it |
| many prompts sharing a prefix | any `HFBackend` request | `HFBackend(prefix_cache=True, prefix_slots=K)` | `n_prefix_reused`, `prefix_slot` | outputs equal to a full forward, within float tolerance |
| tool use | `messages`. The tools come from the backend | `AgentBackend(inner, tools)` | `trajectory`, `turns`, `n_tool_calls`, `tool_input_errors`, `truncated_by` | `attrition`: `tool_error` and `truncated` are their own states |
| retrieval | items with `gold_docs` | `RetrieverBackend` over `BM25`, `DenseRetriever`, `Reranker` | the ranked document ids | `score_ranked`, `retrieval_summary` |
| judging | a question, a reference and a response, with a `verdict` tool | `HTTPBackend`, one per judge (`run_panel`) | `v_<criterion>` (0 or 1) and `verdict_reason` | `evaluation.judges`: `judge_error_rates`, `debiased_mean`, `agreement`, `error_correlation`, `majority` |

Across all of them:

- **Repeats and paraphrases** (`repeats=`, `Item.parent_id`) cluster with
  their source item, and every interval resamples clusters (see The one
  idea below). `icc1` and `plots.deff_curve` say how much the extra rows bought.
- **Sweeps** are grid axes. `value_curves` and `axis_curves` give the mean
  at each point, its slope `chi = d mean / d log x`, the peak and level
  crossings, all with intervals paired across points.
- **Floors and contamination.** `baselines.floors` and `headroom` give the
  score available for free from the label distribution.
  `contamination.report` measures n-gram overlap with a reference corpus.

`examples/probe_example.py` and `examples/agent_example.py` run two of
these end to end with nothing to download.

### Forced choice: forms, prefixes, probes and vLLM

- **Forms on a token boundary.** A form is read only when it begins on a
  token boundary after the rendered prompt and its tokens decode back to
  its text. After "Answer:" the bare "A" fails on Qwen2.5 and Llama 3,
  because ":A" is a single token there. `HFBackend.boundary_forms(req)`
  returns the classes kept to the forms the read accepts, together with
  each dropped form and the reason it was dropped. It drops forms by
  position, the same in every class. Dropping only the refused forms
  would let some answers keep a way of writing them that others lose,
  and the law would then favour those answers.
- **An answer prefix.** Messages that end in an assistant message are
  rendered with that message left open, so the reply continues it. This
  holds on `HFBackend` and on `VLLMBackend`, and the request key records
  it. A prefix that ends in whitespace or is empty is refused, because
  chat templates render it differently by model family. The space
  belongs to the answer's forms instead. `open_prefix_check="answers"`
  limits this refusal to answers reads, so plain generation may continue
  any prefix. The default `"all"` refuses it on every request.
- **Probes.** An answers read on `HFBackend(probe=...)` runs every
  forward pass under the probe. A patch at the read position therefore
  enters every token of every answer.
- **The exact read on vLLM.** `VLLMBackend(prompt_answers=True)` reads
  each answer from the server's prompt log probabilities. It applies the
  same per-form checks as `HFBackend` on the server's tokenizer, and it
  refuses a server started with a `--logprobs-mode` that returns logits.
  On vLLM 0.11.0 (CPU build, Qwen2.5-0.5B-Instruct) it agreed with a
  direct transformers forward to 1.1e-4. On that build, the generated
  token's log probabilities, which `answer_top_k` uses, were correct only
  with `--no-enable-prefix-caching`.
- **In a config.** The `vllm` backend takes `prompt_answers`,
  `answer_top_k` and `open_prefix_check`. The `hf` backend takes
  `answer_top_k`, `chat_template_kwargs` and `open_prefix_check`. The
  `http` backend takes `answer_top_k`.

## The harness loop

```
  cells (grid) x items (Task) x repeats
        │
        ▼
  units ──────────► plan()  render each unit to a Request, key it, compare
                      │     with the sink: done / stale / errored / new
                      ▼
               manifest written (what was planned, before any call)
                      │
        ┌─────────────┴──────────────── for each batch of units to do ──┐
        │  Request ──► capability check ──► Cache ──hit──► Response     │
        │                                     │miss                      │
        │                                     ▼                          │
        │                 Backend.complete_batch (with retries)          │
        │                 [HTTP │ HF + Probe │ Agent+tools │ Retriever]  │
        │                                     │                          │
        │        arrays ──► .npz sidecar      ▼                          │
        │                               Response ──► Cache               │
        │                                     │                          │
        │      status: ok / error / tool_error / truncated / unparsed    │
        │      score(unit, response)   (only for ok rows)                │
        │                                     │                          │
        │      row ──► sink.jsonl (append, flushed)   event ──► events   │
        └────────────────────────────────────────────────────────────────┘
                      │
                      ▼
  to_frame ──► attrition (+ missing, from the manifest)
           ──► summarize (cluster bootstrap, n_eff, caveats)
           ──► curves / retrieval metrics / paired comparisons ──► run.json
```

The `Experiment` in `pipeline.py` wraps this loop in five stages, each a
plain function `stage(exp, res) -> None` that can be replaced, or switched
off with `None`:

| stage | what it does |
|---|---|
| `calibrate` | a few real calls on the experiment's own requests: latency, tokens, rate-limit headers, or the throughput of each batch size for a local model. Derives workers and batch size and lists every assumption |
| `dry_run` | the resume decisions and the estimated spend without calling anything. Halts above `max_cost`, or when calibration measured no token counts to estimate the spend from |
| `execute` | the loop above |
| `analyse` | every analysis in `analyses` (default: attrition, plus the bootstrap summary of `metric`), each written as CSV |
| `report` | `run.json`: the experiment, options, calibration, plan, event summary, outputs and provenance (evalcore commit, library versions) |

`execute=None` re-analyses an existing sink without touching the model.
What `analyse` computes is pluggable too: `analyses={"curve":
value_curve("N", "logp", levels=[0.0]), "mine": my_fn}` takes any function
`(frame, ctx) -> table`, and `analyses.py` has attrition, summary,
retrieval, value curves and axis curves ready-made.

## Package layout

The package has three layers. Each can be imported on its own, and nothing
above `core/backends` knows whether a model is reached over HTTP or run
locally.

**`core/`: how calls are made, keyed, cached, recorded and resumed**

| module | contents |
|---|---|
| `spec.py` | `Cell`, `Item`, `Unit`, `grid`, `digest`: content-addressed identity |
| `backends/base.py` | `Request`, `Response`, the `Backend` contract, `request_key`, retries |
| `backends/http.py` | `HTTPBackend`: Anthropic, OpenAI and Gemini, including tool calls and a forced `tool_choice`. `VLLMBackend`: a vLLM server, keyed on the weights it serves (`GET /v1/models`) and a declared revision rather than its URL |
| `backends/hf.py` | `HFBackend`: local generation, teacher-forced scoring, candidate scoring, opt-in prefix KV-cache reuse |
| `backends/probe.py` | `Probe`, `FunctionProbe`: capture from inside each forward pass |
| `backends/cache.py` | `Cache`: one JSON file per request key |
| `backends/echo.py`, `function.py` | `EchoBackend`, `FunctionBackend`: offline and user-supplied models |
| `backends/check.py` | `check_backend`: a conformance check for a backend you write |
| `runner.py` | `plan()`, `execute()` and `Runner`: resume, batching, status, scoring |
| `records.py` | the JSONL sink, the plan manifest, `.npz` array sidecars, `to_frame` |
| `shards.py` | one sweep split across processes (a SLURM array, several machines), and the merge |
| `events.py` | the run's event log, `summarize_events`, `parse_log` for foreign logs |
| `calibrate.py` | `calibrate`, `derive` |
| `agent.py`, `tools.py` | `AgentBackend` (the multi-turn tool loop), `Tool` |
| `sandbox.py` | `DockerSandbox`, `shell_tool`: a fresh container per episode (no network by default, memory, CPU and time limits), removed however the episode ends. Sandbox tool results are never cached |
| `hooks.py` | `hooked`: forward hooks that must match, are counted, and are always removed |
| `embed.py` | `Embedder` (function, HF, OpenAI, Gemini) and the per-text vector cache |
| `search/` | `BM25`, `ExactIndex`, `FaissIndex`, `DenseRetriever`, `Reranker`, `SampledRetriever`, `GoldControl`, `CorpusSearch`, `RetrieverBackend` |

**`tasks/`: what is asked and how it is scored**

| module | contents |
|---|---|
| `base.py` | `Task`: items, `render(unit) -> Request`, `score(unit, response) -> dict` |
| `formats.py` | the canonical task format. `load_tasks` translates foreign JSON with a field mapping |
| `graders.py` | `exact`, `contains`, `numeric`, `choice`, `yes_no`, `set_f1`, `abstain`, `label`, `score_teacher_forced`. `"abstain": true` on any spec scores correct, wrong and abstained separately |
| `arithmetic.py` | addition by teacher forcing (the emergence experiments) |
| `log_qa.py` | questions over generated execution traces, with exact gold |
| `search_qa.py` | questions answerable only by searching an invented corpus. Carries the gold documents |
| `judge.py` | judging as a second run over a finished run's answers: `judge_items`, `judge_task`, `run_panel`, `verdicts_long` |
| `judge_calibration.py` | answers whose correctness is known by construction, for measuring judges |

**`evaluation/`: what the numbers mean**

| module | contents |
|---|---|
| `stats.py` | cluster and paired bootstrap, ICC, design effect, `n_eff`, Wilson, McNemar, Holm and Benjamini-Hochberg, `summarize` |
| `attrition.py` | per-cell accounting of the plan in six states |
| `curves.py` | curves along a model axis: susceptibility, composition, crossings, with item-paired intervals |
| `retrieval.py` | recall@k, hit@k, nDCG@k, MRR |
| `judges.py` | judge error rates, debiasing, agreement, error correlation and the panel's `n_eff`, the majority verdict |
| `baselines.py`, `contamination.py`, `plots.py` | floors to beat, n-gram overlap checks, figures |

**Top level**

| module | contents |
|---|---|
| `pipeline.py` | `Experiment`: the stages in order, each replaceable. The execute stage calls `core.runner.execute` |
| `analyses.py` | what the analyse stage computes: any function of the frame |
| `registry.py` | named factories for every component kind, yours included |
| `config.py` | an `Experiment` from JSON, built through the registry |
| `workspace.py` | configs written in Python: `to_dict`, `from_dict`, `REQUIRED`, `resolve`, the resolved-config directories and their index |
| `steps.py` | the step contract, the store, `run_steps`. evalcore's run and analyse steps, `PythonExperiments`, `FunctionStep` |
| `build.py` | experiment directories that pin their code as git worktrees: new, rebuild, install-configs, run |
| `export.py` | export of finished experiments, and the release check |
| `provenance.py` | the commit, source digest, uncommitted patch and installed versions a result records |
| `__main__.py` | the command line: `run`, `merge`, `summarize`, `list`, and `ws` (new, rebuild, install-configs, run, export, check-release) |
| `ray_shards.py` | `run_on_ray`: shards over a pool of Ray actors, then the merge |
| `testing.py` | `assert_same`: two results that must agree, compared with a stated tolerance. The golden snapshots use it |

## Extension points

Everything model-specific is supplied by the caller. The core defines a
small interface at each point and checks it.

| to add | implement | notes |
|---|---|---|
| a model | `Backend.identity()` and `complete` (or `complete_batch`) | `identity()` is required: it keys the cache, so it must name everything that changes an output |
| a quick model | `FunctionBackend(fn, identity=...)` | `fn(request) -> str` |
| activation capture | `Probe.identity`, `hooks`, `collect` | hooks see the padded batch (only the uncached tail under `prefix_cache`). `collect` returns one dict per request. Arrays go to sidecars |
| a task | `Task(name, items, render, score)`, or a JSONL file | `Task.from_file(path, mapping=...)` for a foreign format |
| a grader | `@grader("name")` in `tasks/graders.py` | raise `ParseFailure` when the answer cannot be read. `"abstain": true` in a spec adds the abstained outcome to any grader |
| a tool | `Tool(name, description, parameters, fn)` (optional `version`; `uses_sandbox=True` for a `DockerSandbox` tool), or `uses_context=True` and `fn(arguments, ctx)` for a tool that needs the unit's item or repeat | `ToolInputError` goes back to the model. `ToolUnavailable` ends the episode as `tool_error`. A context tool's cached results are keyed on the item and repeat |
| embeddings | `Embedder.identity` and `_embed` | the vector cache comes with it |
| a vector index | `Index.identity`, `build`, `search` | set `exact = False` and the recall cost is measured |
| a retriever | `identity` and `retrieve(queries, k, repeat=0)` | runs through the harness via `RetrieverBackend`, which passes each unit's repeat index. A deterministic retriever ignores it |
| a reranker | `PairScorer.identity` and `score(query, docs)` | wrap in `Reranker(first, scorer, docs, depth)` |
| a pipeline stage | a function `(exp, res) -> None` | pass it as `Experiment(..., report=my_stage)` |
| an analysis | a function `(frame, ctx) -> DataFrame` (or a dict of them) | `ctx.by` is the grid axes. Pass it in `analyses` |

### Your components in a config

Anything above can be named in a JSON config once it is registered (see
Building components from specs for how a spec is checked):

```python
# my_plugin.py
from evalcore import register

@register("backend", "my_server")
def my_server(url: str, model: str, timeout: float = 60.0):
    return MyServerBackend(url, model, timeout)

@register("analysis", "worst_items")
def worst_items(metric: str, n: int = 20):
    return lambda frame, ctx: frame.nsmallest(n, metric)
```

```json
{"plugins": ["my_plugin.py"],
 "backend": {"type": "my_server", "url": "http://localhost:8000", "model": "m"},
 "analyses": {"worst": {"type": "worst_items", "metric": "correct"}},
 "...": "..."}
```

The kinds are `task`, `backend`, `score`, `retriever`, `embedder`, `index`,
`pair_scorer`, `analysis` and `stage`. Context the experiment supplies is
a keyword-only parameter (`*, docs` for a retriever's corpus, `*, task`
for a scorer).

## Writing a probe

A probe reads or changes a local model's internal activations during the
forward passes of a run. What it returns is stored with the row (arrays in
an `.npz` sidecar named by the row's `meta_arrays`), and its `identity()`
enters the request key, so a changed probe is never served an old
response. The kinds one writes:

| kind | the hook | returns per row |
|---|---|---|
| capture | reads a module's output: the residual stream after a block, an attention pattern, an MLP output, at chosen positions | the activations |
| steering | adds `alpha * v` to a module's output at the read position | the response under the intervention, optionally the activations before it |
| patching, ablation | replaces a module's output at chosen positions with activations from another prompt, zeros or a mean | the response under the replacement |
| readout without hooks | none: `FunctionProbe(fn)` reads `hidden_states`, attentions or logits from the model output | what `fn` returns |

A capture probe for candidate scoring, reading the output of block
`layer` at the last prompt token:

<!-- probe example -->
```python
import torch
from evalcore import HFBackend, Probe

class ResidAtRead(Probe):
    """The output of block `layer` at the read position (the last prompt
    token), for candidate scoring."""

    def __init__(self, layer: int) -> None:
        self.layer = layer

    def identity(self) -> dict:
        return {"probe": "resid_at_read", "layer": self.layer}

    def hooks(self) -> dict:
        return {f"model.layers.{self.layer}": self._read}

    def start(self, enc, reqs) -> None:
        # full-prompt position -> hook index (see the table below)
        self.read = [p - n for p, n in zip(enc["last"], enc["n_prefix_reused"],
                                           strict=True)]

    def _read(self, name, module, args, out):
        h = out[0] if isinstance(out, tuple) else out     # (batch, seq, width)
        self.h = h[torch.arange(h.shape[0]), self.read].detach()

    def collect(self, out, enc, reqs) -> list[dict]:
        return [{"resid": self.h[k].float().numpy()} for k in range(len(reqs))]

backend = HFBackend(model, tokenizer, probe=ResidAtRead(layer=12))
```

`load_arrays(out, row["meta_arrays"])["resid"]` reads a row's vector back.
`tests/test_readme_probe.py` runs this block and compares it with the
model's own `hidden_states[layer + 1]`. `examples/probe_example.py` is a
steering probe swept over `alpha`.

A `Probe` runs around every forward pass of `HFBackend`: `start(enc,
reqs)` before it, `hooks()` installed for its duration, `collect(out, enc,
reqs)` after it, which returns one dict per request. Hooks see the whole
padded batch, and `enc` is how a probe finds its rows in it:

| key | meaning |
|---|---|
| `input_ids`, `attention_mask` | the full sequence, cached positions included |
| `padding_side` | `"left"` when generating or running a plain forward, `"right"` for candidates and targets |
| `last` | (candidates) per row, the position of the last prompt token |
| `n_prompt` | (targets) per row, the number of prompt tokens |
| `n_prefix_reused` | per row, how many leading positions came from the prefix cache and were not fed (0 without it) |

Positions in `enc` are always positions in the full prompt. Under
`prefix_cache` the first forward is fed only the uncached tail, so full
position `p` is hook index `p - n_prefix_reused`. The read position, the
last prompt token, is always the last index the hook sees.

Two rules:

- **Name what you capture.** `identity()` is part of the request key, so it
  must change whenever what the probe returns or changes does: layer,
  positions, scale, vector.
- **Patch only the read position or later.** Under `prefix_cache` the
  positions before it are stored and reused by later calls. A patch there
  would leak into calls that did not ask for it. A patch at the read
  position cannot reach them, because of the causal mask.

Every hooked module must run `calls_per_forward` times per forward
pass (once, by default), and a module pattern that matches nothing raises,
so an intervention that never ran cannot look like a null result. The
key-by-key contract is in the docstring of `HFBackend._probing`.

## Guarantees

- **One key per call.** `request_key = digest(request, backend.identity(),
  repeat)`. The cache, resume and every row use it. A changed prompt, model,
  revision, probe, default parameter or tool re-runs exactly the affected
  units, and a different call is never served this one's answer.
- **Scoring is separate from calling.** The cache holds responses, never
  scores, so changing a metric costs a re-score, not a re-run.
- **Nothing silently disappears.** Errors are rows. Every row has a status,
  only `ok` rows are scored, and `attrition` with the manifest accounts for
  every planned unit: `n_planned = ok + error + tool_error + truncated +
  unparsed + missing`.
- **Append-only, resumable.** Rows are flushed one at a time. A unit is done
  only if its last row is a result for the request it renders to now.
- **Numbers carry caveats.** A summary computed correctly but not to be read
  at face value says so in a `caveats` column and a warning: too few
  clusters for the interval to be honest, zero spread, many rows excluded,
  a crossing most replicates never reach, a calibration resting on two calls.

## Clustered resampling

The unit of resampling is the **cluster**: a source item together with
every repeat and every augmentation derived from it, never the row. Under
$X_{ij} = \mu + a_i + e_{ij}$, with $k$ clusters of $m$ rows ($N = km$),
independent cluster effects $a_i$ of variance $\sigma_a^2$ and row noise
$e_{ij}$ of variance $\sigma_e^2$, the grand mean $\hat\theta$ has

$$
\begin{aligned}
\operatorname{Var}(\hat\theta) &= \frac{\sigma_a^2 + \sigma_e^2/m}{k} && \text{(honest)} \\
\operatorname{Var}_{\text{naive}} &= \frac{\sigma_a^2 + \sigma_e^2}{km} && \text{(row resampling)} \\
\mathrm{DEFF} &= \frac{\operatorname{Var}(\hat\theta)}{\operatorname{Var}_{\text{naive}}} = 1 + (m-1)\rho, \qquad \rho = \frac{\sigma_a^2}{\sigma_a^2 + \sigma_e^2} \\
n_{\text{eff}} &= N / \mathrm{DEFF}
\end{aligned}
$$

At $\rho \to 1$, ten paraphrases of one question buy you one question. At
$\rho \to 0$ they buy ten. `summarize()` prints `n_eff` beside `n_rows` for
exactly this reason.

**Example: repeats.** The worked example (`examples/echo-demo`) asks each
of 20 items twice (`"repeats": 2`): $k = 20$ clusters of $m = 2$ rows. The
echo backend is deterministic, so both rows of an item agree and
$\rho = 1$: $\mathrm{DEFF} = 1 + (2-1) \cdot 1 = 2$ and
$n_{\text{eff}} = 40/2 = 20$. Its `summary.csv` reports `n_rows` 40,
`n_clusters` 20, `rho` 1.0, `deff` 2.0, `n_eff` 20.0: the second repeat
adds no information. Repeats of a model sampled at temperature above zero
have $\rho < 1$ and add some.

**Example: paraphrases.** In a task file, a variant names its source item
in `cluster`, and the two resample together:

```json
{"id": "q1", "prompt": "How many spans failed?", "gold": 2, "grader": "numeric"}
{"id": "q1-p1", "cluster": "q1", "prompt": "Count the failed spans.", "gold": 2, "grader": "numeric"}
```

A judge run does the same automatically: `judge_items` puts each judged
answer in its source item's cluster.

Coverage of a nominal 95% interval, simulated ($m = 6$ rows per cluster,
$\rho = 0.6$, $\mathrm{DEFF} = 4$; at $k = 40$, $N = 240$ rows and
$n_{\text{eff}} = 60$; 1000 datasets per $k$):

![Coverage against the number of clusters](docs/coverage.png)

| clusters $k$ | cluster bootstrap (BCa) | row bootstrap |
|---|---|---|
| 3 | 0.73 | 0.57 |
| 5 | 0.84 | 0.62 |
| 10 | 0.90 | 0.63 |
| 20 | 0.92 | 0.64 |
| 40 | 0.94 | 0.67 |

The row bootstrap treats the $N$ rows as independent, so its standard error
is too small by a factor $\sqrt{\mathrm{DEFF}}$ at every $k$, and its
coverage tends to $2\Phi(1.96/\sqrt{\mathrm{DEFF}}) - 1 = 0.673$ as $k$
grows, not to 0.95.

The cluster bootstrap estimates the between-cluster variance from the $k$
observed clusters. Its variance estimate carries the plug-in factor
$(k-1)/k$, and its quantiles do not account for the uncertainty in that
estimate (the gap between $t_{k-1}$ and normal quantiles), so at small $k$
the interval under-covers. `summarize` flags any cell with fewer than 20
clusters.

`python scripts/coverage_figure.py --out docs/coverage.png` regenerates
the figure and writes the table beside it as a CSV.

## Retrieval

A retriever is evaluated like a model. Any task whose items carry
`gold_docs` can be run against `RetrieverBackend`, and its rows are scored
with ranking metrics:

```python
from evalcore import BM25, RetrieverBackend, grid
from evalcore.evaluation.retrieval import retrieval_summary, score_ranked
from evalcore.tasks.base import Task
from evalcore.tasks.search_qa import make_world, search_qa_items

world = make_world(20)
task = Task("search_qa_retrieval", search_qa_items(world),
            score=score_ranked(ks=(1, 3, 10)))
df = task.run(grid({"retriever": ["bm25"]}), RetrieverBackend(BM25(world.docs), k=10),
              "runs/bm25.jsonl")
print(retrieval_summary(df, ["retriever"]))
```

Dense retrieval embeds the corpus once (vectors are cached per text), and
an approximate FAISS index has its recall measured against the exact
search, so an approximation shows up as a number. The same retrievers serve
as the agent's search tool (`CorpusSearch`).

`SampledRetriever(base, beta, seed)` makes a deterministic ranking random.
It draws $k$ documents without replacement with probability proportional to
$\exp(\beta \cdot \mathrm{score})$, a Plackett-Luce draw done by the
Gumbel top-$k$ trick. $\beta = 0$ gives a uniformly random subset, and
$\beta \to \infty$ gives the base
ranking itself. Each draw is fixed by the query and the unit's repeat
index, so repeats are independent draws while a rerun reproduces every
row. `draw()` also returns the noise behind each draw, for logging.

To evaluate a model that reads retrieved documents, `GoldControl` gives
three conditions over the same base ranking. "none" is its top k,
"oracle" puts the item's gold documents first and fills to k, and
"removed" takes the gold documents out and refills to k. All three read k documents, so the
differences between them come from the gold documents alone. Oracle minus
none is what better retrieval could still gain, and accuracy under
removed is what the model answers without the gold text.

```python
from evalcore.core.search import GoldControl, gold_by_query

gold = gold_by_query(task.items)       # query -> gold ids, from the items
conditions = {m: GoldControl(BM25(world.docs), gold, m)
              for m in ("none", "oracle", "removed")}
```

Both need a base that scores every document: BM25, or dense retrieval over
the exact index. `GoldControl` looks the gold documents up by the query
text, so it applies when the query is the item's own question. For the
searches an agent writes itself, `gold_search_tool(base, gold_by_item(items),
docs, mode)` looks them up by the unit's item instead. In a config this is
`"search": {"control": mode}`.

FAISS (`pip install -e ".[retrieval]"`) and torch cannot share a process
when both come from pip wheels on macOS: each bundles its own OpenMP
runtime, and the process aborts. `FaissIndex` detects this and raises with
the remedy.

## Judges

A judge is a second run over a finished run's answers, so it has the same
cache, resume and attrition. `judge_items(frame, task)` turns each answer
into an item in its source item's cluster. `judge_task(items, criteria)`
asks for one call to a `verdict` tool with a boolean per criterion, and
`run_panel` runs it once per judge. A reply that is not one well-formed
call is `unparsed`, never a fail. Set `"tool_choice": "verdict"` in a
judge's params to force the call where the provider allows it (Claude
Sonnet 5.5 rejects forced tool use).

`evaluation.judges` compares the verdicts with an exact reference. For
each judge it gives the false-positive rate α and the false-negative rate
β, and the debiased rate θ = (m − α)/(1 − α − β) with its delta-method
variance. Between judges it gives Cohen's κ, McNemar on the discordant
pairs, the correlation ρ of their errors and the panel's effective number
of judges n/(1 + (n − 1)ρ̄). `tasks.judge_calibration` writes answers whose
correctness is known by construction (hedges, self-corrections, near-name
distractors) to measure judges on.

## Sequential callers

`execute` takes its units as a batch and reads the whole sink and manifest
at each call. A caller whose next unit depends on the previous unit's
output (a multi-turn simulation, an agent outside the harness) must call it
once per unit, and $N$ such calls into one sink parse $O(N^2)$ lines. A
`Runner` held open reads the sink and the manifest once, keeps their state
in memory, and per unit appends one row, one manifest record and the
unit's events:

```python
with Runner(backend, render, score, "runs/x.jsonl", cache=cache) as r:
    row = r.run(unit)            # the unit's row, as written to the sink
    rows = r.run_batch(units)    # several at once, batched as in execute
```

`execute` is built on `Runner`, so the resume, retry, cache, sidecar and
manifest semantics are the same: a unit already done is returned from the
sink without a call, and the rows written are identical to those of one
`execute` call per unit. The event log gets one `run_start` and one
`run_end` per Runner rather than per unit. Nothing between `run` and the
backend's call draws from a global random generator, so a caller that
seeds before each `run` gives the backend that seed's state.

The Runner's state differs from N `execute` calls in three respects:

- The duplicate-item check spans every unit the Runner has planned. An
  `item_id` reused with a different payload is refused (a `refused` event,
  no row) where successive `execute` calls let the later row supersede the
  earlier one.
- The last row of every unit in the sink is held in memory, so memory
  grows linearly with the sink.
- The state is read once. Rows another process appends to the same sink
  while the Runner is open are not seen, so one sink has one writer. A
  Runner is not sharded: sharding needs the whole plan in the manifest
  before the first call, which `execute` has and a caller handing over
  one unit at a time does not.

## Sharding

One config can run as n independent processes, for example the tasks of a
SLURM array, and be merged afterwards:

```bash
#SBATCH --array=0-15
python -m evalcore run config.json --shard slurm     # or --shard 3/16
```
```bash
python -m evalcore merge config.json --shards 16      # once the array is done
```

A Kubernetes Indexed Job (`completionMode: Indexed`, `completions: 16`)
does the same with `--shard k8s/16`. The pod's index comes from
`$JOB_COMPLETION_INDEX`, and the 16 must equal `completions`, which
Kubernetes does not expose to the pod. Every launcher needs a file system
that all shards and the merge can read: the sinks are appended to and the
cache writes by rename, neither of which object storage (S3, GCS) supports.

On a Ray cluster, `run_on_ray` (`evalcore.ray_shards`, with the `ray`
extra) runs the shards over a pool of actors and then merges:

```python
from functools import partial
from evalcore import from_config
from evalcore.ray_shards import run_on_ray

run_on_ray(partial(from_config, "config.json"), n_shards=256, actors=16,
           num_gpus=1)
```

Each actor builds the experiment once, so a local model is loaded once per
actor rather than once per shard. Shards are assigned to whichever actor is
idle, so with many more shards than actors the wall time approaches the
total work divided by the number of actors, instead of the time of the
slowest of a fixed set of shards. A dead actor is restarted and its shard
resumed from the shard's sink. The partition, sinks and merge are those
above, so no row depends on Ray.

A unit belongs to shard `sha256(unit_id) mod n`, so every process computes
the same partition on its own, and a resumed shard picks up exactly its own
units. Each shard writes its own sink, manifest, events, report and
marker at `runs/x/rows.shard03-of-16.jsonl` (for `out="runs/x/"`), because appends to one shared file
are not atomic on a network file system. The calibration is shared, beside
the unsharded `out`. The cache (`options.cache_dir`) can be
shared. A shard runs no analysis, since its tables would describe a fraction
of the sweep. `merge` writes the shards' rows and the whole plan to `out`,
then analyses and reports it as an unsharded run would. Every shard's
manifest records the whole plan, so the units of a shard that never started
count as missing. Running the late shard and merging again fills them in.
A script that builds its `Experiment` in Python needs no config to do the
same. It shards itself:

```python
exp = Experiment(task, backend, cells, "runs/x.jsonl", metric="correct")
exp.sharded(*shard_from_env()).run()     # in each array task
exp.merge(16)                            # afterwards
```

Below the pipeline, `execute(..., shard=(i, n))` and `merge_shards` do the
same for a bare run.

## Outputs

`out` names a directory (`out="runs/x/"`) or the sink itself
(`out="runs/x/rows.jsonl"`, any path ending in `.jsonl`). The two are the
same run: a directory's sink is `rows.jsonl` inside it, the layout of a
store entry. Every output is a file beside the sink, named after it.
`--out` on `run` and `merge` replaces the config's `out`, and the resolved
config records the value used. For `out="runs/x/"`:

| file | contents |
|---|---|
| `runs/x/rows.jsonl` | one row per attempt (append-only) |
| `runs/x/rows.jsonl.manifest.jsonl` | every planned unit, written before the first call |
| `runs/x/rows.jsonl.events.jsonl` | run start and end, each unit, each retry, re-scores and refused units |
| `runs/x/rows.jsonl.arrays/` | `.npz` sidecars from probes (or under the cache dir, if there is one) |
| `runs/x/rows.jsonl.calibration.json` | the calibration, reused while fresh |
| `runs/x/rows.jsonl.analysis/*.csv` | attrition and summary tables |
| `runs/x/rows.jsonl.run.json` | the report, with the provenance: the commit, a digest of the package source, installed package versions, the command line |
| `runs/x/rows.jsonl.config.json` | the resolved config: every default written out, nested specs included, and the sha256 of each input file. It is a config, and rebuilds the same job |
| `runs/x/rows.jsonl.script.py` | for an experiment built in a script, a copy of the script |
| `runs/x/rows.jsonl.repo.patch` | when the checkout had uncommitted changes, the package's diff against the commit, new files included |
| `runs/x/rows.jsonl.done` | the job hash, status (`running`, `complete`, `complete_with_errors`, `incomplete`, `halted`), row counts, commit and dirty flag. On resume a complete job skips its model calls and only re-analyses |
| `runs/x/rows.jsonl.shards.json` | written by `merge`: which shards the sink was combined from |

To get the code of a run back: `git checkout <commit>`, then from the repo
root `git apply --directory=<package_dir> runs/x/rows.jsonl.repo.patch` (both are
in `run.json`). The result hashes to the recorded `source_digest`, which also
identifies the code of a vendored copy with no git.

## Experiment directories

An experiment directory holds one experiment as a build: the commits of
the code it runs, its configs written in Python, and links to its
outputs. The outputs live once, in a store shared by every experiment.
`python -m evalcore ws` makes and runs these directories.

### With a directory or without

A config is one job: one task, one backend, one grid, and any number of
analyses of its rows. `python -m evalcore run x.json` and
`Experiment.run()` run one job into the outputs `out` names, with no
directory, no store and no commit required.

| | one job (`run`, `Experiment.run()`) | experiment directory (`ws`) |
|---|---|---|
| unit | one config | any number of configs, and steps between them |
| outputs | at `out` | in the store, keyed by content, linked from `outputs/` |
| reuse | the response cache; a complete job re-analyses without a model call | any step whose key is unchanged, across configs and experiments |
| code | recorded after the fact: commit, source digest, patch of uncommitted changes | pinned before the run: a worktree at a commit, refused if edited |
| needs | nothing | a store and a clean commit of the code |

Run one job without a directory while developing a task, a backend or an
analysis. Use a directory when configs share outputs (two analyses of one
run, a judge over several runs), when a step reads another step's output,
or for a result to be quoted or published, which `ws export` and
`ws check-release` then check. Editing a config in a directory and running
again writes its new resolved config beside the old ones and reruns only
the steps whose keys changed.

```
experiments/<id>/                 tracked, in a (private) experiments repo
  build.json                      per code repo: commit, tree, worktree, packages;
                                  Python version, installed versions; build hash;
                                  earlier builds
  configs/config.py               configs() -> {name: config}, optionally steps()
  configs/defaults/               component classes copied from a template
  configs/SOURCE.json             the template's commit, sha256 of each copied file
  resolved_configs/<name>-<hash8>/config.json, index.json
  steps.json                      per config and step: the key it produced and
                                  the resolved config's hash
  code/<repo>     -> <store>/code/<repo>-<commit12>         (gitignored)
  outputs/<config>/<step> -> <store>/steps/<kind>-<key16>   (gitignored)

<store>/                          --store or $EVALCORE_STORE, outside git
  code/                           git worktrees at the pinned commits
  steps/                          one directory per step output, FINISHED.json last
  cache/                          the response cache every experiment shares
```

Tracked files name the store's contents by relative path only, so
`build.json` and `steps.json` rebuild the links on another machine.

### A worked example

An experiment that runs offline; `examples/echo-demo/` is this directory
as committed after the steps below (its first commit is the directory as
`ws new` leaves it). The echo backend returns the prompt reversed, so it
answers "Say 3" with "3 yaS", which the numeric grader reads as 3
(correct), and "What is 3+1?" with "?1+3 si tahW", which it reads as 3,
its last number (wrong: the gold is 4). Of the 20 items, 10 are correct by construction. Two
configs ask for a 95% and an 80% interval on the same job.

```bash
export EVALCORE_STORE=~/experiment-store         # outside every repo
cd ~/my-experiments                              # a git repo for experiments
python -m evalcore ws new experiments/echo-demo \
    --code evalcore=$HOME/src/evalcore@main --template evalcore
# built experiments/echo-demo: <build hash of the commit, Python and installed versions>
```

`ws new` pins the commit `main` points to, as a worktree in the store, and
copies the template to `experiments/echo-demo/configs/`. Replace its
`config.py` with

<!-- file: config.py -->
```python
from configs.defaults.analyses import Summary
from configs.defaults.backends import Echo
from configs.defaults.tasks import FileTask

LEVELS = (0.95, 0.80)            # interval levels: one config each


def config(level: float) -> dict:
    return {
        "task": FileTask(path="tasks.jsonl"),
        "backend": Echo(),
        "grid": {"model": ["echo"]},
        "repeats": 2,
        "analyses": {"summary": Summary(metric="correct",
                                        alpha=round(1 - level, 2))},
    }


def configs() -> dict:
    return {f"ci{round(100 * level)}": config(level) for level in LEVELS}
```

and write the task file from the experiment directory with
`python make_tasks.py`:

<!-- file: make_tasks.py -->
```python
import json

say = [{"id": f"say{d}", "prompt": f"Say {d}", "gold": d} for d in range(10)]
add = [{"id": f"add{d}", "prompt": f"What is {d}+1?", "gold": d + 1}
       for d in range(10)]
with open("tasks.jsonl", "w") as f:
    for item in say + add:
        f.write(json.dumps({**item, "grader": "numeric"}) + "\n")
```

The dry run resolves both configs, writes `resolved_configs/`, and prints
the plan. Nothing else is written and no model is called.

```
$ python -m evalcore ws run experiments/echo-demo --dry-run
configs: new ['ci80', 'ci95']
ci80                     run          df700e46b1b83d0a to run  no output
ci80                     analyse      -                waits   after ['run']
ci95                     run          df700e46b1b83d0a to run  no output
ci95                     analyse      -                waits   after ['run']
```

The two run steps have one key, because the configs are one job: the
interval level enters only the analysis. The analyse keys are unknown
until the run's rows exist, since they include a hash of the rows,
taken in any order.

```
$ python -m evalcore ws run experiments/echo-demo
configs: unchanged ['ci80', 'ci95']
ci80                     run          df700e46b1b83d0a ran     no output
ci80                     analyse      d5a98157296ba8e8 ran     no output
ci95                     run          df700e46b1b83d0a done    2026-11-22T01:30:44+00:00
ci95                     analyse      f0df2f16e63654ee ran     no output
```

`ci95`'s run is done by the time the runner reaches it: `ci80` made it.
The store now holds one run and two analyses, and `outputs/<config>/<step>`
links to them. The tracked files are those of `examples/echo-demo/`.

The resolved config names the task file as given and records its content:

```json
"task": {"type": "file", "path": "tasks.jsonl", "name": null, "mapping": null, "corpus": null},
"inputs": {"task.path": "f4ae85ae199236b0bdd4e0b8b1577fefbf9f2829fff417a570faeb2f6151493a"},
"analyses": {"summary": {"type": "summary", "metric": "correct", "alpha": 0.05, "method": "bca",
                         "n_boot": 5000, "seed": 0, "by": null, ...}},
```

`outputs/<config>/analyse/rows.jsonl.analysis/summary.csv` holds each
interval, over 20 clusters (40 rows, two repeats per item):

| config | point | 95% / 80% interval | n_clusters | n_rows |
|---|---|---|---|---|
| ci95 | 0.50 | [0.30, 0.70] | 20 | 40 |
| ci80 | 0.50 | [0.35, 0.65] | 20 | 40 |

A second `ws run` finds all four steps done and changes nothing. Adding a
level, `LEVELS = (0.95, 0.80, 0.50)`, adds one config. Its run is the
stored one, and only its analysis runs:

```
$ python -m evalcore ws run experiments/echo-demo
configs: new ['ci50']
configs: unchanged ['ci80', 'ci95']
ci50                     run          df700e46b1b83d0a done    2026-11-22T01:30:44+00:00
ci50                     analyse      379968100563f5c4 ran     no output
ci80                     run          df700e46b1b83d0a done    2026-11-22T01:30:44+00:00
ci80                     analyse      d5a98157296ba8e8 done    2026-11-22T01:30:45+00:00
ci95                     run          df700e46b1b83d0a done    2026-11-22T01:30:44+00:00
ci95                     analyse      f0df2f16e63654ee done    2026-11-22T01:30:45+00:00
```

Committing `experiments/echo-demo/` records the experiment: its build, its
configs and the keys of its outputs. `code/` and `outputs/` are links,
gitignored, and `ws run --link` rebuilds them from the store.

### Configs written in Python

`configs()` returns `{name: config}`. A config is what `from_config` reads,
without `"out"`: the store entry decides where a run writes. Components are
the classes in `configs/defaults/` (`FileTask`, `Arithmetic`, `Echo`,
`HTTP`, `VLLM`, `HF`, `Summary`, each with its factory's defaults, pinned
against `registry.schema` by a test) or plain `{"type": ...}` dicts for any
other registered component. A field left `REQUIRED` is refused by its dotted
path, for example `example.task.path is REQUIRED`. A field set to `None` is
left out of the config, so the factory's default applies. `VLLM.revision`
is the exception. It is required, and `None` is written as `null`, which
states that the weights are fixed by their path. Every config is built
through `from_config`, so the Python route and the JSON route give the same
resolved config. It is written with sorted keys and indent 2 to
`resolved_configs/<name>-<hash8>/config.json`, where `hash8` is the first
8 hex digits of its `digest` (blake2b of the compact canonical JSON). The index
keeps each name's earlier hashes. A resolved file that no longer matches
its content is refused as edited by hand.

Input files are named relative to the experiment directory, and a
relative `options.cache_dir` resolves against the store. An absolute path
in either place is refused. A resolved config therefore holds no machine
path, and its hash is the same on every machine.

### Steps and the store

A step has a kind (the store namespace), a name, the names of the steps
it reads, and three functions: `key(upstream)`, `run(out, upstream)` and
`output_hash(out)`. The key states what the output is. Its code is not
part of it: `FINISHED.json` records the commit that made each output.
evalcore runs a config as two steps:

| step | key | entry holds |
|---|---|---|
| `evalcore.run` | `Experiment.job_hash()` | the sink, manifest, events, calibration, `run.json`. No analyses |
| `evalcore.analyse` | digest of the resolved config and the sha256 of the run's sink | links to the run's sink files, the analysis tables, its own `run.json` |

The job hash leaves out workers, retries and the cache directory, so
changing them reuses the run. An edited analysis gets a new analyse key
and reruns with no model call. Two configs, or two experiments, whose
step has one key share one stored output.

A step is done when its entry holds `FINISHED.json` with its key. An
entry without one is an unfinished run, and the next run resumes it by
unit id. A run that finishes with error rows is done, and its
`FINISHED.json` keeps a note naming the error rows, which every later plan
prints. `--force STEP` reruns a step in an empty entry, keeps the previous
one as `<entry>.replaced-<time>` (`-<n>` added if that name is taken), and
the cache serves every row that was ok. An entry several configs share
reruns once per invocation, by the first config that names the step.
`--force CONFIG/STEP` reruns one config's step. It is refused when that
config shares the step's output with a config that has already used it in
the same invocation, since the rerun would replace the output under that
config's later steps.

An input `"c/s"` reads step `s` of config `c`, for example a judge panel
over the runs of several conditions. A `config.py` that defines
`steps(exp_dir, resolved, store_root)` replaces the default pair with its
own steps. `PythonExperiments` runs named Experiments built in Python from
upstream outputs, keyed on the digest of their job hashes. `FunctionStep`
runs a function of upstream outputs, keyed on a stated config and the
upstream output hashes.

### Building and running

```bash
python -m evalcore ws new experiments/e1 --code evalcore=../evalcore@main \
    --template evalcore
python -m evalcore ws run experiments/e1 --dry-run     # keys and status, no call
python -m evalcore ws run experiments/e1               # run what is not done
python -m evalcore ws run experiments/e1 --link        # link finished outputs only
python -m evalcore ws run experiments/e1 --force analyse    # rerun a step, every config
python -m evalcore ws run experiments/e1 --force ci95/analyse   # one config's step
python -m evalcore ws rebuild experiments/e1 --code evalcore=../evalcore@<ref>
python -m evalcore ws rebuild experiments/e1            # record the current environment
python -m evalcore ws install-configs experiments/e1 [--force]
python -m evalcore ws new experiments/e2 --from experiments/e1 --code ... --template evalcore
```

`ws new` pins each `--code` repo's commit as a git worktree in the store
and copies the template's `configs/` (or, with `--from`, another
experiment's). It refuses a ref that is the HEAD of a tree with
uncommitted changes in its packages or `configs/`. `ws run` refuses a worktree that is not
clean at its commit. It then runs itself again in a fresh process, in the
experiment directory, with the worktrees first on `PYTHONPATH`, and refuses
to go on unless every package of the build imports from its worktree. An
editable install of the same package would otherwise be imported
silently. It also refuses a Python or installed distributions other than
those `build.json` records, naming each change. An installed distribution
is one found on the path a fresh `sys.executable` starts with, under the
same interpreter flags (`-I`, `-E`, `-s`, `-S`) and in the same
environment. `PYTHONPATH` is included and the working directory is
excluded. The running process's `sys.path` is not used, because an import
can extend it: `import ray` adds a directory holding Ray's own copies of
psutil and colorama. A name found twice is recorded at its first location
on the path, which is the copy Python imports. Each run's
`rows.jsonl.run.json` records its distributions by the same definition.
`ws rebuild` re-pins the repos given and records the current environment
(with no `--code`, only the environment), and moves the previous build into
`build.json`'s history. Rebuilding reruns nothing by itself.

`ws install-configs` brings `configs/` up to the build's template and
records the new template in `SOURCE.json`. Per file:

| the template since the copy | the experiment's copy | result |
|---|---|---|
| unchanged | edited or not | kept (`edited_here` if edited) |
| changed | not edited (not `config.py`) | replaced |
| changed | edited, or `config.py` | refused, nothing installed, unless `--force` |
| new file | - | copied |
| removed | - | kept |

`--force` requires the experiment directory to be committed, so the
overwritten copy stays in git history.

### Publishing

```bash
python -m evalcore ws export experiments/e1 experiments/e2 --to release/ --with-cache
python -m evalcore ws check-release release/ --code evalcore=<public clone>@<commit> \
    --work /tmp/check --rerun analyse
```

`ws export` refuses an experiment whose `steps.json` was made from other
configs than its current ones (an edited config that was only dry-run). It
copies each experiment's tracked text and input files, every
store entry its `steps.json` names (with their relative links), and with
`--with-cache` the cached response of every exported row, from each
config's `options.cache_dir`. Machine paths
occur only in sidecars (`run.json`, `config.json`, event logs, the marker,
calibration and patch), never in what an output hash covers. The export rewrites the store root to
`${EVALCORE_STORE}`, each experiment directory to `${EXPERIMENT}` and the
home directory to `~`, then refuses, writing no `EXPORT.json`, if a home
path or the user name remains in any file. `EXPORT.json` records every
step's kind, key and output hash, each experiment's build hash and inputs,
the substitutions made, and with `--with-cache` the number of cache entries
and the rows lines that did not parse (a run killed and resumed leaves one).

`ws check-release` repeats what a reader does: it copies the export to an
empty directory, rebuilds each experiment from the given repos (refusing a
ref that is not the pinned commit), and runs `--dry-run`, which must find
every step done under the key the export names. Each key is thereby
recomputed from the public code and the exported configs. `--rerun STEP`
then reruns the named steps and compares each output hash with the
exported one. Building an HTTP backend needs an API key, so the check sets
placeholders where none is set. A passing check calls no model.

## Outside the package

| path | contents |
|---|---|
| `examples/worked_example.py` | a two-condition eval against a scripted model, printing what flows through each stage |
| `examples/probe_example.py` | steering inside a tiny random-init Qwen2, swept over a scale: candidate scoring, activation capture to sidecars, `value_curves` |
| `examples/agent_example.py` | a scripted tool-calling model under `AgentBackend`, reaching every episode outcome, with `attrition` |
| `scripts/preflight.py` | checks an API endpoint before a sweep: auth, request shape, truncation, latency, rate-limit headers |
| `configs/` | the config template `ws new --template evalcore` copies: `config.py` and `defaults/` (backends, tasks, analyses) |
| `docs/custom-task.md` | writing a task: a JSONL file, a function, a registered name, a custom render and grader, a built-in task. `tests/test_custom_task_doc.py` runs every file it shows |
| `GLOSSARY.md` | the vocabulary, and the terms that collide |
| `tests/golden/` | snapshots of end-to-end outputs. `make snapshots` rewrites them for review |
| `.githooks/pre-commit` | `make hooks` enables it: blocks a commit that changes library code without a test change, or fails `make check` |
| `tests/support/tokenizer_revisions.json` | the Hub commit at which the tests read each Hugging Face tokenizer. An upstream change reaches the tests only through an edit of this file. A gated repository without a token is skipped, and so is a tokenizer that is not cached when downloads are off. Any other failure is an error, including a Hub outage when downloads are on |
| `scripts/tokenizer_drift.py` | compares, for each pin, the git blob ids of the files a tokenizer is built from (`tokenizer.json`, `tokenizer_config.json`, the chat templates, `config.json` and others) at the pinned commit and at `main`. It exits with status 1 when any of them changed. A repository whose `main` moved without touching them is reported and not counted. `--write` moves the pins to `main`, after which the tests are run with downloads on and the pin file is committed on its own. CI runs the script weekly as the `tokenizer-drift` job |

## Vendoring

The core depends only on numpy, pandas, scipy and matplotlib. `httpx`,
`torch` and `transformers`, and `faiss` are imported inside the classes
that use them. To ship evalcore inside a bundle someone else must run, copy
the `evalcore/` directory next to the entry script. No install step is
needed. **Carry `LICENSE` with it:** the MIT terms require the copyright
notice to travel with any substantial portion of the code.

## License

MIT. See [LICENSE](LICENSE). Copyright (c) 2026 Julia Steinberg.

This is a general-purpose tool, developed independently and not derived
from any third party's confidential material.

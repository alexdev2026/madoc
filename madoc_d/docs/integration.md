# Plugging into MADoc-D

How each teammate's component connects to the orchestrator, how to check it on
its own before connecting it, and how a run is put together. The spec is
`docs/orchestrator_scope.md`; open contract questions are at the end.

```
preprocessor ──► index.json ────────────┐            references.json ──► evaluation
                 (interop.index_files)  │
                                        ▼
spec.toml ──► madoc run ──► OrchestratorCore + executor ──► journal.sqlite ──► madoc export ──► evaluation
               │   worker / writer / reducer      (agents)
               │   ArtifactStore                  (store)
               └── SchedulingPolicy / ContextPolicy (MADoc-R)
```

Every component is named in a TOML **run spec** as `package.module:attribute`.
That attribute is called with the spec's `options` to build the component (see
`examples/`). Plugging in a finished piece means editing one line of a spec.

| Teammate | Implements | Checked by | Plugged in via |
|---|---|---|---|
| Preprocessing | `PreprocessResult` → `index.json` + `references.json` | `madoc check-index`, `check_index()` | `[index]` |
| Worker / writer / reducer authors | `WorkerAgent`, `WriterAgent`, `ReducerAgent` | `check_worker` / `check_writer` / `check_reducer` | `[agents.*]` |
| Storage | `ArtifactStore` | `check_store` | `[store]` |
| MADoc-R | `SchedulingPolicy`, `ContextPolicy` | `check_scheduling_policy` / `check_context_policy` | `[policy.*]` |
| Evaluation | reads the export files | `run.json` `format_version` | `madoc export` |

`madoc check spec.toml` runs the index check and every applicable kit on the
components the spec names.

## Setup

```
python3.11 -m venv .venv && source .venv/bin/activate   # needs Python >= 3.11
pip install -e ".[dev]"
madoc --help
```

## 1. Preprocessing

**Produce** a `madoc.contracts.repo.PreprocessResult`, then write it:

```python
from madoc.interop.index_files import save_preprocess_result
save_preprocess_result(result, "data/myrepo")   # -> index.json, references.json
```

- `index.json` goes to the orchestrator. `references.json` (the original docstrings)
  goes to evaluation only, and the run never reads it.
- Both files are versioned (`format`, `version`) and loaded strictly: an unknown
  record field is an error. Anything extra goes in a record's `metadata`, which
  must be JSON-serialisable. It is shown to the agents as-is.

**The orchestrator relies on** (`madoc.interop.index_check` checks all of it):

- **IDs:**
  - `file_id = "{repo_id}::{posix relpath}"`
  - `component_id = "{file_id}::{qualname}"`, with a `#n` suffix for a repeated qualname
  - map keys equal record IDs
- **References resolve:** every `internal_dependencies`, `file_id`, `parent_id`
  (a class in the same file), `bases` (classes) and `calls` entry exists in the index.
- **Line ranges:** 1-based inclusive ranges in the *cleaned* source. Children lie
  inside their parent, and siblings don't overlap.
- **Kinds:**
  - `method`/`async_method` exactly when the parent is a class;
  - nothing defined inside a function body is a component.
- **`eligible`** decides the docstring targets. Eligibility rules are yours (D9).

**Check:**
- `madoc check-index data/myrepo/index.json`, or `assert check_index(index) == []`
  in your own tests.
- `madoc run` validates the index first and lists every problem.

**Until the real preprocessor exists:**
`madoc stub-index ROOT --repo-id ID --out DIR [--include GLOB] [--source-root src]`.

## 2. Worker, writer and reducer agents

The protocols live in `madoc.contracts.agents`. Agents are **synchronous** and
are called from a thread pool, so they must be thread-safe. Don't use asyncio in
the protocol methods.

| Agent | Receives | Returns |
|---|---|---|
| `WorkerAgent.analyze` | `WorkerRequest`: file or chunk targets, their records, context | `AgentOutput[SemanticArtifact]` covering **every** `target_component_ids` entry |
| `WriterAgent.write` | `WriterRequest`: one component, its record, context | `AgentOutput[DocstringResult]`: body only, no surrounding `"""` |
| `ReducerAgent.reduce` | `ReduceRequest`: tier-1 items, `budget_tokens` | `AgentOutput[tuple[ContextItem, ...]]` that fits `budget_tokens` |

- **Context** is already selected and within budget: `request.context` is a
  tuple of `ContextItem(kind, ref, text, tier)`.
  - The `text` of each item is fixed by `orchestration/render.py`.
  - You may reformat items for your prompt, but don't drop any `tier == 0` items.
- **`missing_dependencies`** lists files whose artifacts failed under the
  degrade policy. Say so in the prompt rather than inventing their behaviour.
- **Chunks:** a `WorkerRequest` with `chunk` set covers part of a file. Return
  only the chunk's targets; the orchestrator combines the chunks.
- **`ComponentSemantics.data`** is yours to define, but it must be JSON-native
  (dicts, lists, strings, numbers, booleans). It is stored as JSON and rendered
  as JSON into writers' context.
- **Map every failure to a typed error.** An untyped exception fails the task
  with no retry.

  | Situation | Raise | Orchestrator does |
  |---|---|---|
  | timeout, connection reset, HTTP 5xx / 429 | `TransientAgentError` | retries with backoff |
  | unparsable or schema-violating output | `InvalidOutputError` | retries |
  | server says the prompt is too long | `ContextOverflowError` | shrinks context to 75% once, then CONTEXT_LIMIT |
  | refusal, bad request, anything permanent | `FatalAgentError` | fails the task (no retry) |

- **Usage:** return real `Usage(input_tokens, output_tokens, llm_calls, latency_s)`.
  All cost metrics come from it.
- **`describe()`** (optional, recommended) returns a JSON-safe dict, such as
  `{"model": ..., "prompt_version": ..., "temperature": ..., "max_tokens": ...}`.
  It is recorded with every run, so results can be traced back to a model and prompt.
- **Check:** `check_worker(MyWorker(...)).assert_ok()` (likewise `check_writer`,
  `check_reducer`), or `madoc check spec.toml`. These kits send the exact requests a
  run sends, for a small sample repository, including chunk requests and
  concurrent calls.

## 3. Artifact store

- Implement `madoc.contracts.store.ArtifactStore`:
  - `put_artifact` is an idempotent upsert by `file_id`, durable before it returns;
  - `get_artifact` returns an artifact equal to the one stored, or `None`.
- Both are called from several threads.
- **Check:** `check_store(lambda: MyStore(test_collection), persistent=True)`.
  The kit writes a few artifacts under unique made-up file IDs, so it can be
  repeated on the same collection. Never point it at real run data.
- In a spec, `[store].check_options` names the test target that `madoc check`
  uses. Without it, the store isn't checked, and `madoc check` never builds the
  run's real store.

## 4. MADoc-R policies

- **`SchedulingPolicy.select(ready, slots, view) -> task ids`**: up to `slots`
  IDs from `ready` (already sorted by priority), never empty while something is ready.
- **`ContextPolicy.select(task, candidates, budget_tokens) -> items`**: a subset of
  `candidates`. It must include every tier-0 item and fit the budget. It is called
  from pool threads, so it must be thread-safe.
- Both need a `name` (str). Optional extras:
  - `describe()`, recorded with the run;
  - `usage` (a `Usage`) for the policy's own LLM calls, recorded per session.
- An invalid choice or an exception falls back to the deterministic choice for
  that decision only. Decisions and fallbacks are counted and exported, because
  the fallback rate is a result.
- A `madoc_d` run with any custom policy is labelled **`madoc_r`** in the journal
  and in the exports.
- **`view`** offers `status(task_id)` and `counts()`. A richer view is still open (B5).
- **Check:** `check_scheduling_policy(p)` / `check_context_policy(p)`. Each does a
  full run with fake agents and reports the decision count and the fallback rate.

## 5. Evaluation: export files

`madoc export spec.toml --run-id ID [--out DIR]` (also done automatically after
`madoc run` when the spec has `export_dir`) writes:

| File | One record per | Fields |
|---|---|---|
| `docstrings.jsonl` | generated docstring | `run_id, mode, config_hash, component_id, docstring` |
| `attempts.jsonl` | task attempt | `run_id, task_id, attempt, outcome, error, input_tokens, output_tokens, llm_calls, latency_s, manifest, ts` |
| `run.json` | run | see below |
| `components.jsonl` | component (all of them) | `component_id, file_id, qualname, kind, eligible, has_reference, parent_id, bases, calls, children, madoc_d_tier1` |
| `references.jsonl` | reference docstring | `component_id, reference` |

**`attempts.jsonl`:**
- `outcome` is one of `succeeded`, `retry`, `failed`, `context_limit`, `interrupted`.
- `manifest` is the retrieval record: `included` `[kind, ref, tier, tokens]`,
  `dropped`, `reduced`, `reduction_ratio`, `reduced_from`, `missing_dependencies`
  and `total_tokens`.
- Use each task's last attempt as its final context.

**`run.json`** contains:
- `format_version`, `run_id`, `mode`, and **`system`**
  (`madoc_d` / `baseline_1` / `baseline_2` / `madoc_r`);
- the plan, index and config hashes, `status`, `status_counts` and `usage`;
- `summary` (retries, reductions, context limits, policy decisions and fallbacks,
  artifact reuse);
- `agents` and `policies` (their `describe()` output) and the full `config`;
- `sessions` (one per run or resume, with timing settings and policy counters),
  and `totals` across sessions.

**Retrieval ground truth:** `components.jsonl` gives the parser's relations, and
`madoc_d_tier1` is the set MADoc-D's writer tier 1 derives from them. Match these
against manifest refs.

**Comparing systems:** compare quality on
`metrics.common_successful_components(journal, run_ids)`, and report completion
over all targets.

## 6. Running

```
madoc check examples/fake_madoc_d.toml              # index + conformance of every component
madoc run   examples/fake_madoc_d.toml --dry-run    # fake agents: budgets, chunking, context limits
madoc run   examples/fake_madoc_d.toml --run-id x   # real run (here: fakes); exports if export_dir is set
madoc run   examples/fake_madoc_d.toml --run-id x --resume [--retry-failed]
madoc export examples/fake_madoc_d.toml --run-id x --out somewhere/
```

- Ctrl-C prints the exact resume command.
- On resume you may change timing settings (`max_concurrency`, `retry_backoff_s`).
  Any other change to the index or config is refused by the plan-hash check.
- `examples/template_real_agents.toml` is the shape of a real run with all
  teammates' components.

Run-spec keys:

| Key | Contents |
|---|---|
| `run_id`, `journal`, `export_dir` | run identity and locations |
| `python_path` | extra import roots |
| `[index]` | `path` and optional `references` |
| `[config]` | any `OrchestratorConfig` field |
| `[agents.writer]` | required |
| `[agents.worker]` | required for `madoc_d` |
| `[agents.reducer]` | optional |
| `[store]` | optional (default: in-memory) |
| `[policy.scheduling]`, `[policy.context]` | optional MADoc-R hooks |
| `[counter]` | optional token counter |

Each component table takes `factory = "module:attr"` and `options = {...}`.
`[store]` also accepts `check_options` (the test target for `madoc check`).
Unknown keys are errors.

**Paths:** the spec's own path keys are resolved against the spec file. Inside
`options`, write `{spec_dir}/...`; otherwise a relative path is relative to the
current directory.

## 7. Skeletons: stand-ins for every teammate's piece

`src/madoc/skeletons/` holds deliberately simple stand-ins. Each passes its
conformance kit and is wired in through a spec exactly as the real
implementation will be. Replace them; don't grow them.

| Stand-in for | Skeleton | Spec factory |
|---|---|---|
| LLM client (shared by the agents) | `skeletons.llm.ChatClient` (OpenAI-compatible, typed errors, structured output) | used by the agents and policies below |
| Worker / writer / reducer | `skeletons.agents.SkeletonWorker` / `SkeletonWriter` / `SkeletonReducer` | `madoc.skeletons.agents:SkeletonWriter` etc. |
| Qdrant store | `skeletons.store.SQLiteArtifactStore` (persistent, namespaced) | `madoc.skeletons.store:SQLiteArtifactStore` |
| MADoc-R | `skeletons.policies.LLMScheduler`, `WritersFirstScheduler`, `TierCapContextPolicy` | `madoc.skeletons.policies:...` |
| Evaluation | `skeletons.evaluate` (completion, cost, robustness, retrieval P/R, token F1, ROUGE-L) | `madoc evaluate DIR...` |
| Preprocessor | the stub preprocessor | `madoc stub-index` |

**Without a GPU**, run all four systems end to end against the mock server:

```
madoc mock-llm                                    # terminal 1: mock server on :1234
madoc check examples/skeleton_madoc_d.toml        # terminal 2
for s in baseline_1 baseline_2 madoc_d madoc_r; do
  madoc run examples/skeleton_$s.toml --run-id skel-$s
done
madoc evaluate examples/runs/exports/skel-{baseline_1,baseline_2,madoc_d,madoc_r}
```

**With LM Studio:** `lms server start`, load a model, set `model = "<id from
/v1/models>"` and `context_window` in the spec, then run the same commands.
`madoc mock-llm --context-chars N` emulates a small context window, to exercise
the overflow → shrink → CONTEXT_LIMIT path.

**When a teammate delivers:** point the spec's `factory` at their class, run
`madoc check`, then `madoc run`. Nothing in the orchestrator changes.

## 8. The teammates' agents (agent-owned context)

Their worker, writer and reducer ("MADoc - Worker + Writer") plug in through
`src/madoc_agents/team.py`. Specs are in `examples/team/` (generated by
`python -m madoc_agents.team_specs`). The CloudLab procedure is in
`docs/cloudlab.md`. Summary:

- **Index:** `python -m madoc_agents.team_index` builds `index.json` and
  `references.json` from their database, one index per repository of the sample.
  Component sources are theirs, cleaned. Each component's
  `metadata["reads_files"]` lists the files its writer will see.
- **Mode:** the specs set `context_owner = "agent"`. Each request carries
  `artifacts`, a read-only mapping of the artifacts the task may use:
  - for a worker: prerequisite files outside its group;
  - for a MADoc-D writer: its `reads_files`;
  - for the baselines: none.

  The agents choose what to read. The orchestrator records their lookups in the
  manifest.
- **Adapter:** `TeamWorker.analyze` calls their `analyse_file`, and
  `TeamWriter.write` calls their `write_docstring` (MADoc-D) or sends their
  baseline messages unchanged. Usage comes from their `AgentCall` log, with one
  JSONL line per model call in `calls_log`. Their errors are mapped to typed
  errors (see `docs/review_notes.md`).
- **Check:** `madoc check SPEC` runs each agent's `self_check`: database
  coverage, tokenizer files, and their `check_models` against the live server.
- **Environment:** Python ≥ 3.12 with `.[team]` (pydantic, tokenizers), plus
  their repository on `python_path`. Scoring runs in their own locked
  environment (`src/madoc_agents/team_score.py`, `scripts/team/score.sh`). The
  scorer reproduces their published comparison table exactly.
- **Mock:** `python -m madoc_agents.team_mock` is a stand-in for LM Studio that
  answers their structured-output requests. `tests/test_team_agents.py` uses it.

## Open contract decisions (Batch B)

These need the team, because they change shared contracts. Details are in
`docs/review_notes.md`.

- **B1:** `content_hash` should include `metadata` (golden regeneration needed) (b1).
- **B2:** store keying by `(plan_hash or run_id, file_id)` (b2).
- **B3:** `bases` in declaration order, not sorted (b13).
- **B4:** generation settings in `OrchestratorConfig` (hashed) versus only in
  agents' `describe()` (recorded, not enforced).
- **B5:** a richer `StateView` for MADoc-R (plan access, budgets, timing).
- **B6:** a fixed schema for `ComponentSemantics.data`.
- **B7:** a `madoc_r` config mode versus the current derived `system` label.

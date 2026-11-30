# MADoc-D: Deterministic Orchestrator — Scope and Architecture

Owner: Alexander Devine · Status: draft v0.1 for team review · Based on the MADoc proposal and the Mode-B project specification v2.0

## 1. Purpose and scope

The Mode-B spec makes the deterministic orchestrator (MADoc-D) the **required** system and the reasoning-LLM orchestrator (MADoc-R) an optional experiment. This document covers MADoc-D, plus the shared core that MADoc-R runs on top of.

MADoc-D does everything an LLM orchestrator would do, without LLM reasoning:

- **Scheduling.** One worker task per file and one writer task per eligible component, released as their dependencies finish.
- **Context selection (retrieval).** Choosing exactly what each worker and writer sees, within a token budget, and recording that choice for retrieval evaluation.
- **Context management.** Chunking oversized files, combining chunk results, and invoking the reducer when context is still too large. A context-limit failure is reported, never silently truncated.
- **Robustness.** Validating agent output, retrying, applying a configurable failure policy, and resuming a stopped run.
- **Measurement.** Tokens, calls, retries, reductions, context failures and artifact reuse for every run.

Design goal: simple enough to trust, robust enough that the whole system is unlikely to fail, and good enough that MADoc-R must earn any quality gain over it.

### In scope
Planning, the task state machine, deterministic context selection, the chunker and combiner, output validation, the executor, the run journal and resume, baseline modes, metrics exports, and the MADoc-R policy hook.

### Out of scope (owned elsewhere or deferred)
- Real preprocessing and metadata extraction (preprocessing/evaluation teammates). A stub exists only to drive tests.
- Worker, writer and reducer prompts and model clients (agent authors). The orchestrator defines their interfaces only.
- The Qdrant store and embeddings (storage side). The orchestrator needs ID lookup only.
- Evaluation metrics (ROUGE, METEOR, BLEU, LLM judge). The orchestrator only exports what evaluation needs.
- Repository change detection and cache invalidation (out of scope per the spec).

## 2. Runtime: LM Studio, Bionic and GPU hours

**Bionic is not a model and not a server.** LM Studio Bionic is LM Studio's separate *agent app*: a chat-style assistant that works on files using local or cloud open models. It is not what our pipeline calls. What we need is the **LM Studio local server**, which exposes an OpenAI-compatible API (chat completions, embeddings, structured output via JSON schema) and runs from the LM Studio app or headless with `lms server start`. Bionic and LM Studio reportedly cannot run at the same time because they share the inference engine, so close Bionic while a pipeline run is going.

What this means for the code:

- **Backend-agnostic by design.** Agents talk to an OpenAI-compatible `base_url`. Locally that is LM Studio. On class GPUs it can be LM Studio's headless daemon (`llmster`) or vLLM, with no orchestrator change.
- **Concurrency.** LM Studio processes parallel requests with continuous batching, and its "Max Concurrent Predictions" setting defaults to 4. `OrchestratorConfig.max_concurrency` (default 4) should match it. On a vLLM GPU box it can go much higher.
- **Structured output.** LM Studio supports JSON-schema-constrained output. Workers should use it for semantic artifacts. The orchestrator still validates every artifact (section 8).
- **Budgets.** `context_window`, `prompt_overhead_tokens` and the output reservations must match the model actually loaded. These are open decisions D1 and D2.
- **Resume makes short GPU sessions safe.** A run can stop when a session ends and continue in the next one (section 9).

## 3. Architecture

```
RepoIndex (preprocessor) ──► plan.build_plan ──► Plan (groups + task DAG, plan_hash)
                                                   │
                         ┌─────────────────────────┴─────────────────────────┐
                         ▼                                                   │
                 OrchestratorCore  ◄── SchedulingPolicy (Deterministic | MADoc-R, guarded)
                 (state machine)                                             │
                         │ ready tasks                                       │
                         ▼                                                   │
   Executor main loop ──► context.select / prepare_context ◄── ContextPolicy (optional, guarded)
       │    │                     │ reducer (LLM) if tier 1 does not fit
       │    ▼                     ▼
       │  thread pool ──► WorkerAgent / WriterAgent (LM Studio / vLLM)
       │    │
       ▼    ▼
   validation ──► ArtifactStore (Qdrant)   RunJournal (SQLite): state, attempts,
                                           manifests, docstrings, chunk partials
```

| Module | Role | Status |
|---|---|---|
| `contracts/repo.py` | RepoIndex, FileRecord, ComponentRecord, ID scheme | implemented (data contract) |
| `contracts/agents.py` | Agent protocols, requests, artifacts, error classes | implemented (data contract) |
| `contracts/store.py`, `contracts/tokens.py` | Store protocol + in-memory store; token counter | implemented |
| `orchestration/config.py` | Budgets, concurrency, policy, mode; config hash | implemented |
| `orchestration/render.py` | Exact text of every context item (pins token math) | implemented |
| `orchestration/plan.py` | Passthrough contraction, cycle groups, task graph, plan hash | **to implement** |
| `orchestration/chunking.py` | Chunker + combiner | **to implement** |
| `orchestration/core.py` | Task state machine, failure policies | **to implement** |
| `orchestration/context.py` | Tiered context selection, reduction, manifests | **to implement** |
| `orchestration/validation.py` | Artifact and docstring checks | **to implement** |
| `orchestration/policy.py` | Deterministic policy, validators, MADoc-R guard | **to implement** |
| `orchestration/journal.py` | SQLite run journal | **to implement** |
| `orchestration/executor.py` | Main loop, retries, overflow, resume, summary | **to implement** |
| `orchestration/metrics.py` | Exports for evaluation | **to implement** |
| `preprocess/stub.py` | Stub preprocessor for tests | implemented (replaceable) |
| `testing/fakes.py`, `testing/builders.py` | Fake agents, synthetic indexes | implemented |

The orchestrator itself is standard library only. Tests additionally use pytest and networkx (networkx is an independent oracle, not a dependency).

## 4. Contracts teammates code against

- **Preprocessor → orchestrator:** `PreprocessResult(index: RepoIndex, references)`. The orchestrator relies on only a few fields:
  - file: `file_id`, `path`, `module`, cleaned `source`, `internal_dependencies`
  - component: `component_id`, `file_id`, `qualname`, `kind`, `start_line`/`end_line`, `eligible`, `parent_id`, `bases`, `calls`

  Everything else goes in a free-form `metadata` dict and is passed through to agents. `references` (original docstrings) never reaches the orchestrator or agents.
- **IDs:** `file_id = "{repo}::{relpath}"`, `component_id = "{file_id}::{qualname}"`, with a `#n` suffix for repeated qualnames. `@overload` stubs and anything defined inside a function body are not components.
- **Agents:** synchronous `WorkerAgent.analyze`, `WriterAgent.write` and `ReducerAgent.reduce`, each returning `AgentOutput(value, usage)`. Errors are typed:
  - `TransientAgentError`: retried with backoff.
  - `InvalidOutputError`: retried.
  - `ContextOverflowError`: context shrunk once, then CONTEXT_LIMIT.
  - `FatalAgentError`: no retry.

  The executor handles threading, so agent authors never touch asyncio.
- **Store:** `put_artifact` (idempotent upsert, durable on return) and `get_artifact(file_id)`.

## 5. Planning

1. **Passthrough contraction.** Files with no components whose top level is only imports, `__all__`, `pass` and constants-in-expressions (such as re-export `__init__.py` files) get no worker. Edges through them are rewired to their prerequisites. This removes the false cycles that package re-exports create. A constants-only module is *not* passthrough: it gets a worker with zero targets.
2. **Cycle groups.** The strongly connected components of the contracted file graph are topologically ordered, with ties broken deterministically (Kahn's algorithm with a min-heap keyed on each group's first file). Must be iterative so deep repos don't hit the recursion limit.
3. **Task graph.**
   - A worker for file *f* waits for the artifact tasks of *f*'s prerequisites in **other** groups. Files in the same cycle group run in parallel, each with its peers' source.
   - A writer for component *c* waits for every file in *c*'s group (confirmed).
4. **Chunking at plan time.** A file whose source exceeds `worker_source_budget` (by default half the worker input budget) is split into chunk workers plus a deterministic `combine:` task. Dependency context is fitted later, at dispatch, in the remaining budget. Keeping the graph static is what makes resume simple.
5. **Priority.** Workers before writers. Among workers, the one with the most transitive dependents goes first (a critical-path proxy). Writers go in source order.
6. **Plan hash.** A hash of the mode, the index content hash, the config hash (excluding timing-only settings) and the task graph. Resume refuses a mismatched plan.

Golden check: on itsdangerous @ `672971d` (`src/` only), the plan has 7 singleton groups (`_json`, `exc`, `encoding`, `signer`, `serializer`, `timed`, `url_safe`), `__init__` is contracted away, and there are 72 writer tasks. The golden file is regenerated with networkx, independently of the code under test.

## 6. Task lifecycle and failure policy

States: PENDING → READY → RUNNING → SUCCEEDED, or one of the failure-terminal states FAILED, CONTEXT_LIMIT, BLOCKED or SKIPPED. Only the core changes state; illegal transitions raise.

- **Retries.** Transient and invalid-output errors are retried up to `max_attempts` (default 3), with exponential backoff that runs in the worker thread, never blocking the loop.
- **Context overflow** reported by the model: the context is rebuilt once at 75% of the budget without consuming an attempt. A second overflow is CONTEXT_LIMIT.
- **Failure policy** (configurable, so we can compare them as worker reliability becomes clear):

  | Policy | What happens after a final failure |
  |---|---|
  | `degrade` (default) | Dependents still run. The missing artifact is skipped and listed in `missing_dependencies` in the request and manifest. Every eligible component still gets a docstring attempt. |
  | `block` | Transitive dependents become BLOCKED. Independent branches continue. |
  | `stop` | Everything not yet running is SKIPPED. Running tasks finish and the run ends "stopped". |

## 7. Context selection (retrieval)

Selection is deterministic and tiered. Tier 0 is mandatory. Tier 1 is all-or-nothing and goes to the reducer if it doesn't fit. Tiers 2 and up are filled greedily. Item text is pinned by `render.py`, so token budgets are testable.

| Tier | Writer (MADoc-D) for component *c* | Worker (MADoc-D) for file *f* |
|---|---|---|
| 0 | *c*'s source (for a class too large for half the budget, its header only), *c*'s metadata, *c*'s own semantic record | *f*'s (or the chunk's) source, metadata of the targets |
| 1 | **Method:** parent class, the parent's bases (transitive), the overridden method. **Class:** its bases and direct children. **All:** direct callees. | Semantic records of components the targets reference in prerequisite files outside the group. For same-group peers: the referenced peer's *source*. |
| 2 | File purposes: *c*'s own file, then the files owning tier-1 items | Purposes of prerequisite files |
| 3 | Callees at depth 2..`writer_call_depth` | Remaining records of prerequisite files |

- **Peers.** Files in the same cycle group never see each other's artifacts, even if one finishes first. Otherwise context would depend on timing.
- **Baselines.** Baseline 1 is the target source only. Baseline 2 is the target plus the full source of every transitively reachable internal file (plus the target's own file; open decision D3). Both are all tier 0, with no reduction: anything over budget is CONTEXT_LIMIT and is counted.
- **Manifests.** Every attempt journals a manifest recording what was included, dropped and reduced (with the reduction ratio) and which dependencies were missing. Retrieval precision/recall against the parser is computed from these manifests. For MADoc-D, tier 1 is derived from the parser, so its recall is high by construction. That makes it the reference point MADoc-R's selections are measured against.

## 8. Validation (cheap robustness)

- **Artifacts.** Wrong file → retry. Unexpected components are dropped and recorded. Missing target components → retry, except on the final attempt, where the artifact is accepted with `missing_components` flagged and writers for those components run degraded.
- **Docstrings.** Surrounding quotes are stripped. Empty output, an embedded `"""`, a wrong component ID or output over `max_docstring_chars` → retry.

## 9. Resume

The SQLite journal stores run info, task states, attempts (with usage and manifest), docstrings and chunk partials. Durability ordering:

- An artifact or partial is written before its task is marked SUCCEEDED.
- A docstring is written before its writer is marked SUCCEEDED.

`run(..., run_id=X, resume=True)` rebuilds the plan, checks the plan hash and restores task states. Interrupted RUNNING tasks go back to PENDING without the lost attempt counting against them. Completed outputs that are missing (for example a lost Qdrant volume) are repaired by re-running just those tasks. `retry_failed=True` gives failed tasks a fresh set of attempts. Timing settings (concurrency, backoff) may change between sessions.

## 10. MADoc-R hook

MADoc-R supplies a `SchedulingPolicy` (which ready tasks to run) and/or a `ContextPolicy` (which candidate items to include). The executor wraps both in a guard:

- An invalid choice (a task that isn't ready, a duplicate, a missing tier-0 item, over budget) or an exception falls back to the deterministic choice **for that decision only**.
- Fallbacks are counted in `RunSummary.policy_fallbacks`.

So MADoc-R can never stall or corrupt a run, its fallback rate is itself a result, and MADoc-D vs MADoc-R compares only decisions.

## 11. Baselines and fairness

All three modes share the same target set, writer, budgets, generation settings, executor and metrics. Only the context differs. Each run records its mode and config hash. `common_successful_components(journal, run_ids)` gives the common successful subset that the spec asks us to compare quality on, while completion rates are reported over all targets.

## 12. Outputs for evaluation

`export_run` writes three files:
- `docstrings.jsonl`: one line per docstring with run, mode, config hash and component.
- `attempts.jsonl`: every attempt with usage and manifest.
- `run.json`: status counts and total usage.

`RunSummary` also reports retries, reductions, context limits, policy fallbacks and artifact reuse (how many other tasks used each file's artifact).

## 13. Open decisions

| # | Decision | Proposed default |
|---|---|---|
| D1 | Which model runs in LM Studio (Bionic is the agent app, not a model). This sets `context_window` and the output reservations. | Team to pick; config is ready |
| D2 | Token counting: conservative heuristic (3 chars/token) or the pinned model's tokenizer | Heuristic now; tokenizer once D1 is fixed |
| D3 | Baseline 2 includes the target's own file in full | Yes (`baseline2_include_own_file=True`); fairer to B2 |
| D4 | Default failure policy; whether `retry_failed` also redoes degraded successes | `degrade`; degraded successes are not redone |
| D5 | Writer waits for the whole cycle group | Confirmed |
| D6 | Constants-only files get a zero-target worker | Yes |
| D7 | Who builds the LLM reducer | Agent authors; without one, overflow becomes CONTEXT_LIMIT |
| D8 | Combined artifact purpose for chunked files | First chunk's purpose; an LLM merge can come later |
| D9 | Eligibility rules (nested defs, overloads, private names) | Preprocessing team owns them; the orchestrator just obeys `eligible` |

## 14. Implementation plan and tests

The test suite was checked against a private, throwaway reference implementation: all 155 tests pass, repeatably. So the specs are consistent and satisfiable. Against the stubs, 13 scaffold tests pass and every other test fails only with `NotImplementedError`.

Suggested order (each step has its own test file):

1. `plan.py` → `tests/test_plan.py`
2. `chunking.py` → `tests/test_chunking.py`
3. `core.py` → `tests/test_core.py` (includes a random-walk property test over all three policies)
4. `validation.py`, `policy.py` → `tests/test_validation.py`, `tests/test_policy.py`
5. `context.py` → `tests/test_context.py`
6. `journal.py` → `tests/test_journal.py`
7. `executor.py` → `tests/test_executor.py`, `tests/test_resume.py`
8. `metrics.py`, baselines → `tests/test_metrics.py`, `tests/test_baselines.py`

After the suite is green, the next steps are not covered by tests yet:
- a CLI (`madoc run --resume`)
- an OpenAI-compatible LLM client shared by the real agents
- a Qdrant-backed `ArtifactStore`
- one real end-to-end run on itsdangerous against LM Studio

### Fixtures
- **`itsdangerous`:** vendored at `672971d`, BSD-3, `src/` only.
- **`demo`:** the spec's running example.
- **`cycle`:** a ↔ b, plus c → a.
- **`reexport`:** `__init__` re-export false cycle, plus a constants-only module.
- **`diamond`:** parallelism.
- **`oversized`:** preamble, a big class, an oversized function.
- **`unresolved`:** an import of a missing module.

### Stub preprocessor limitations (for the preprocessing team)
- Docstrings are removed by deleting their lines; blank lines are kept.
- Call resolution is best-effort: plain names, `module.name`, `self.`/`cls.` methods through resolved bases. `super()` calls are not resolved; the overridden-method rule in tier 1 covers the main case.

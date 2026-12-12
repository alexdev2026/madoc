# MADoc-D: how the deterministic orchestrator works

*A self-contained explanation for studying, visualising and presenting the
algorithm. Every number and trace below comes from the real implementation, run
on the project's test repositories.*

---

## 0. One-paragraph summary

MADoc generates Python docstrings for a whole repository with several LLM agents:
- a **worker** reads one file and writes a structured *semantic artifact* (the
  file's purpose, plus what each function or class does);
- a **writer** writes one docstring per function or class;
- an optional **reducer** compresses context that doesn't fit.

**MADoc-D** is the *deterministic* orchestrator: it does everything an "LLM
orchestrator" would do, with no LLM reasoning. Specifically, it:

1. **plans** a task graph from the repository's import graph;
2. **schedules** tasks as their dependencies finish, several at a time;
3. **selects each agent's context** by fixed, tiered rules within a token budget;
4. **validates** every agent output and retries, with a configurable failure policy;
5. **journals** everything, so a stopped run can resume;
6. **measures** tokens, calls, retries, context failures and which context was used.

It is the required baseline system. The optional **MADoc-R** (reasoning
orchestrator) plugs into the same core and replaces *decisions*: which task next,
which context. A guard falls back to MADoc-D's choice for any invalid decision.
Two non-orchestrated **baselines** share everything except context:
- Baseline 1: the target's source code only;
- Baseline 2: the target plus the full source of every file it depends on.

**Design goal:** simple enough to trust, robust enough that the whole system is
unlikely to fail, and good enough that MADoc-R must *earn* any quality gain.

---

## 1. Inputs and vocabulary

The orchestrator receives a **RepoIndex** from the preprocessor (a teammate's
component). The orchestrator relies only on these fields:

- **File:**
  - `file_id = "{repo}::{relative path}"`, e.g. `demo::utils.py`;
  - cleaned `source` (original docstrings removed, since they are the evaluation references);
  - `internal_dependencies` (the files it imports).
- **Component** (function, class or method):
  - `component_id = "{file_id}::{qualname}"`, e.g. `demo::utils.py::clean_data`;
  - `kind`, line range, `eligible` (does it get a docstring?);
  - `parent_id` (its class), `bases` (base classes), `calls` (resolved internal calls).

Running example, the **demo** repository: three files in a chain.

```python
# utils.py
def clean_data(data: str) -> str:
    # Normalize whitespace and capitalization
    return data.strip().lower()

# processor.py
from utils import clean_data
def process(data: str) -> str:
    if not data:
        raise ValueError("Empty input")
    return clean_data(data)

# main.py
from processor import process
def run() -> None:
    print(process(" HELLO "))
```

Larger example, **itsdangerous** (a real library, vendored at commit 672971d):
8 files, 72 components, all of them docstring targets.

---

## 2. The pipeline at a glance

```mermaid
flowchart LR
  A[RepoIndex] --> B[Plan<br/>contract, group, task DAG,<br/>chunk, prioritise, hash]
  B --> C[Core state machine]
  C -->|READY tasks| D[Scheduling policy<br/>deterministic, or MADoc-R guarded]
  D --> E[Executor main loop]
  E -->|in the thread pool| F[Context selection<br/>tiers + budget + reducer]
  F --> G[Worker / writer agent<br/>LLM call]
  G --> H[Validation]
  H -->|artifact| I[(Artifact store)]
  H -->|docstring, state, attempt, manifest| J[(Run journal, SQLite)]
  H --> C
  J --> K[Exports for evaluation]
```

Top-level pseudocode:

```
plan  = build_plan(index, config)          # pure function: same input -> same plan and hash
core  = OrchestratorCore(plan)              # owns ALL task state
loop:
    run READY combine tasks inline          # merge chunk results, no LLM
    slots = max_concurrency - in_flight
    choose up to `slots` READY tasks        # policy: priority order (MADoc-D)
    for each: core.start(task); submit to pool:
         context = select_context(task)     # tiers, budget, maybe the reducer
         output  = agent(task, context)
    wait for the first result
    validate -> persist -> core.succeed / core.fail(error)   # main thread only
until nothing is READY and nothing is in flight
```

---

## 3. Phase 1: planning (static, deterministic)

### 3.1 Passthrough contraction

Some files hold no code worth analysing. The typical case is a package
`__init__.py` that only re-exports. A file is **passthrough** when it has no
components and its top level is only imports, `__all__`, `pass` and constant
expressions (also inside `if`/`try`). Passthrough files get **no worker**, and
edges through them are rewired: `a → __init__ → b` becomes `a → b`.

Why: package re-exports create **false import cycles**. In the `reexport`
fixture, `pkg/a.py` imports `helper` via `pkg/__init__.py`, which imports
`a.py` and `b.py`. Without contraction, `a` and `__init__` would form a cycle.
After contraction the graph is the chain `consts → b → a`.

A constants-only module (e.g. `consts.py`, holding `PREFIX = "widget:"`) is *not*
passthrough. It gets a worker with zero targets, so dependents can still see its
purpose.

In itsdangerous, `__init__.py` imports all six other modules and is contracted
away. The contracted graph (file ← its prerequisites):

```
_json.py      <- (none)
exc.py        <- (none)
encoding.py   <- exc
signer.py     <- encoding, exc
serializer.py <- encoding, exc, signer
timed.py      <- encoding, exc, serializer, signer
url_safe.py   <- _json, encoding, exc, serializer, timed
```

### 3.2 Scheduling groups: strongly connected components

Real import cycles exist (`a` imports `b`, `b` imports `a`). Files in a cycle
are merged into one **group**: a strongly connected component, found with an
iterative Tarjan's algorithm. The groups form a DAG, ordered topologically with
**Kahn's algorithm, ties broken by a min-heap on the group's first file id**,
so the order is fully deterministic. The algorithm is iterative, so a
5,000-file dependency chain doesn't hit Python's recursion limit.

- **cycle fixture:** `a ↔ b` plus `c → a`, giving groups `[(a, b), (c), (d)]`.
- **itsdangerous:** 7 singleton groups, in the order `_json, exc, encoding,
  signer, serializer, timed, url_safe`. This matches an independent networkx
  "golden" computation.

### 3.3 The task graph

Task kinds:
- `worker:{file}`: one per non-passthrough file;
- `worker:{file}#chunk{i}` + `combine:{file}`: for oversized files (§3.4);
- `writer:{component}`: one per eligible component.

Dependency rules:
- **A worker waits for the artifacts of its prerequisite files in *other*
  groups.** Files in the same cycle group run in parallel. Each sees its peers'
  *source*, never their artifacts (§5.4).
- **A writer waits for every file in its component's group.** Usually that is
  just its own file; for a cycle it is the whole cycle.

Demo task graph (6 tasks):

```mermaid
flowchart LR
  Wu[worker utils.py] --> Wp[worker processor.py] --> Wm[worker main.py]
  Wu --> Rc[writer clean_data]
  Wp --> Rp[writer process]
  Wm --> Rr[writer run]
```

Cycle fixture: `worker a` and `worker b` have no dependencies. `writer ping`
(in a.py) waits for **both** `worker a` and `worker b`. `worker c` waits for
`worker a`.

Baselines have **writer tasks only**, with no dependencies, and exactly the same
target set.

### 3.4 Chunking oversized files (also at plan time)

If a file's source exceeds the **worker source budget** (by default half the
worker's input budget, see §4.5), it is split *at plan time*. Keeping the graph
static is what makes resume simple. Greedy packing, in source order:

1. Units are top-level functions and classes. Every chunk starts with the
   module **preamble** (imports, constants).
2. Add units while the chunk fits. When the next unit doesn't fit, close the
   chunk and start a new one.
3. A unit that doesn't fit even alone:
   - a class is split into its *header* (decorators, the `class` line,
     attributes) plus its methods, packed greedily, with preamble and header
     repeated in each chunk;
   - a function becomes its own chunk marked **oversized**. It is later
     reported as CONTEXT_LIMIT: **never silently truncated**.
4. Skipped lines are shown with a marker line: `# [madoc] lines 6-19 omitted`.

Real layout of the `oversized` test file (budget 1,000 tokens):

| Chunk | Lines | Tokens | Targets |
|---|---|---|---|
| 0 | 1–18 | 142 | `small_a`, `small_b` |
| 1 | 1–5, 20–88 | 942 | `Registry` (header) + `method_0..4` |
| 2 | 1–5, 20–23, 90–153 | 952 | `Registry.method_5..9` (header repeated) |
| 3 | 1–5, 155–306 | 2,623 | `huge_function`: **oversized** → CONTEXT_LIMIT, no LLM call |
| 4 | 1–5, 308–313 | 96 | `small_c` |

A deterministic `combine:{file}` task (no LLM) merges the chunk artifacts:
- the first artifact holding a component wins, and differing duplicates are flagged as conflicts;
- components missing from every chunk are flagged;
- if *every* chunk failed, the combine fails too.

### 3.5 Priorities

- Workers run before writers.
- Among workers, the one with the **most transitive dependents** goes first. This
  is a critical-path proxy, computed with integer bitsets in O(V+E).
- Writers run in (group, file, line) order.

| itsdangerous worker | Tasks depending on it, transitively |
|---|---|
| exc.py | 74 |
| encoding.py | 61 |
| signer.py | 55 |
| serializer.py | 35 |
| timed.py | 16 |
| _json.py | 9 |
| url_safe.py | 5 |

Demo: `worker utils` 5, `worker processor` 3, `worker main` 1.

### 3.6 Plan hash

The plan hash is SHA-256 over:
- the mode;
- the index content hash;
- the config hash (all settings except the timing-only ones: concurrency, backoff);
- every task's id, kind, dependencies and chunk ranges.

Resume refuses a journal whose plan hash differs. You can't accidentally continue
a run on a changed repository or config. You *may* change concurrency between
sessions.

---

## 4. Phase 2: execution

### 4.1 The task state machine (the "core")

```mermaid
stateDiagram-v2
  [*] --> PENDING
  PENDING --> READY: all dependencies done (per policy)
  READY --> RUNNING: start (attempts += 1)
  RUNNING --> SUCCEEDED: valid output persisted
  RUNNING --> READY: transient / invalid output, attempts left
  RUNNING --> FAILED: attempts exhausted, fatal or unexpected error
  RUNNING --> CONTEXT_LIMIT: context cannot fit (even after one shrink)
  PENDING --> BLOCKED: policy "block", a prerequisite failed
  PENDING --> SKIPPED: policy "stop" fired
  READY --> SKIPPED: policy "stop" fired
```

- The core owns all state and refuses illegal transitions (they raise an error).
- It does no I/O. A random-walk property test drives it through thousands of
  random successes and failures under every policy, and checks that dependencies
  are never violated and that every run terminates.

### 4.2 The main loop and concurrency model

- A thread pool of size `max_concurrency` (default 4, matching LM Studio's
  default number of parallel predictions) runs the slow parts:
  - context selection;
  - any context-policy call;
  - the reducer;
  - the agent call itself.
- The **main thread** does everything that changes state: the core, the journal,
  store writes and combines. So the core needs no locks, and state changes are
  serialised.
- The loop:
  1. run READY combines;
  2. fill free slots with the policy's choice;
  3. wait for the first completion;
  4. handle it (validate, persist, transition);
  5. repeat until nothing is READY and nothing is in flight.

Real timeline for itsdangerous at concurrency 4 (fake agents, 50 ms per call):

```
   0- 55ms  worker:exc.py                  0- 55ms  worker:_json.py
  57-112ms  worker:encoding.py             57-111ms  writer:_json.py × 3   (writers fill idle slots)
 114-168ms  worker:signer.py               112-167ms writer:exc.py::BadData × 3
 171-223ms  worker:serializer.py           ...
 230-283ms  worker:timed.py
 286-341ms  worker:url_safe.py             ... 79 calls in 1.19 s
```

The worker chain `exc → encoding → signer → serializer → timed → url_safe` is the
critical path. Writers whose files are finished fill the remaining slots.

### 4.3 Retries, overflow, validation

- **Error classes** decide the reaction. The agents raise typed errors:

  | Error | Meaning | Reaction |
  |---|---|---|
  | TransientAgentError | timeout, server error | retry with exponential backoff (1 s, 2 s, ...), up to `max_attempts` = 3 |
  | InvalidOutputError | unparsable output | retry |
  | ContextOverflowError | the model says the prompt is too long | rebuild context at **75% of the budget**, once, *without* using an attempt; a second overflow → CONTEXT_LIMIT |
  | FatalAgentError, or any other exception | permanent | FAILED |

- The backoff sleep happens in the worker thread, never blocking the loop.
- **Validation** (cheap, deterministic):
  - Artifacts:
    - wrong file → retry;
    - unexpected components are dropped and recorded;
    - missing targets → retry, but on the *final* attempt the artifact is
      accepted and the missing components are flagged.
  - Docstrings:
    - surrounding quotes are stripped;
    - empty, containing `"""`, the wrong component, or too long → retry.
- **Durability ordering:**
  - an artifact reaches the store, *then* its task is marked SUCCEEDED;
  - a docstring plus its attempt record plus its state change are written in **one**
    SQLite transaction.

  So a crash at any moment loses at most the attempts that were in flight.

### 4.4 Failure policies (configurable, compared experimentally)

Real outcome on demo when `worker utils.py` fails fatally:

| Policy | Rule | Result |
|---|---|---|
| `degrade` (default) | dependents still run; the missing artifact is listed in their request as `missing_dependencies` | 5 succeeded, 1 failed, **3 docstrings** |
| `block` | transitive dependents become BLOCKED; independent branches continue | 1 failed, 5 blocked, 0 docstrings |
| `stop` | everything not yet running is SKIPPED; the run ends "stopped" | 1 failed, 5 skipped, 0 docstrings |

### 4.5 Budgets (default config, tokens)

The token count is a conservative heuristic, ceil(characters / 3). Real tokenizers
average about 3.5–4 characters per token, so it over-counts, which is the safe
direction.

| Quantity | Formula | Default |
|---|---|---|
| context_window | model setting | 32,768 |
| worker input budget | window − prompt overhead (1,024) − worker output (4,096) | 27,648 |
| worker source budget (chunking) | 0.5 × worker input | 13,824 |
| writer input budget | window − overhead − writer output (1,024) | 30,720 |

---

## 5. Context selection: the retrieval half

Every dispatched task gets a context chosen **deterministically**, in tiers:
- **tier 0:** mandatory. If it doesn't fit, the result is CONTEXT_LIMIT.
- **tier 1:** all-or-nothing. If it doesn't fit, the reducer compresses it.
- **tiers 2 and up:** filled greedily.

The exact text of each item is fixed by a render module, so token budgets are testable.

### 5.1 Writer context for component *c* in file *f*

| Tier | Items |
|---|---|
| 0 | *c*'s source (for a class larger than half the budget, only its header); *c*'s metadata; *c*'s own record from *f*'s artifact |
| 1 | **method:** its class, the class's bases (transitively), the method it overrides (breadth-first search of the bases). **Class:** its bases and direct children. **Any component:** its direct callees. Sorted, deduplicated. |
| 2 | file purpose of *f*, then of each file owning a tier-1 item |
| 3 | callees at call depth 2 .. `writer_call_depth` (default 2) |

### 5.2 Worker context for file *f* (or one chunk of it)

| Tier | Items |
|---|---|
| 0 | the file's (or chunk's) source, plus metadata of its target components |
| 1 | records of components the targets reference (calls, bases) in prerequisite files **outside** the group; for same-group peers, the referenced peer's **source** |
| 2 | purposes of the prerequisite files |
| 3 | the remaining records of those files |

### 5.3 Fitting the budget

```
select(candidates, budget):
    stable-sort by tier
    tier 0 must fit, else CONTEXT_LIMIT (no truncation)
    tier 1 all-or-nothing:
        fits -> include it all
        else -> send it ALL to the reducer (an LLM) with the remaining budget;
                drop every tier >= 2 item
                (no reducer, or reducer output still too big -> CONTEXT_LIMIT)
    tiers >= 2: greedy in order; skip an item that doesn't fit, keep trying smaller ones
```

Every attempt journals a **manifest**:
- what was included (kind, ref, tier, tokens);
- what was dropped;
- what was reduced (and the ratio);
- which dependencies were missing.

Retrieval precision and recall are computed from these manifests.

### 5.4 Determinism rule for cycles

Files in the same cycle group **never see each other's artifacts**, even if a
peer happens to finish first. Otherwise context would depend on thread timing.
They see each other's *source* instead. Similarly:
- a writer only reads artifacts inside its dependency closure;
- the run only reads artifacts produced by *this* run.

Result: **contexts, and therefore outputs from deterministic agents, are identical
across runs and across concurrency settings.** Only the call order varies with
timing. A test asserts identical manifests and docstrings over repeated runs.

### 5.5 Real demo contexts (tokens per item)

```
worker:utils.py          T0 source 38, metadata 47                                      = 85
worker:processor.py      T0 source 49, metadata 56 | T1 clean_data record 34 | T2 utils purpose 14   = 153
worker:main.py           T0 source 27, metadata 52 | T1 process record 34    | T2 processor purpose 16 = 129

writer:clean_data        T0 source 37, metadata 47, own record 34 | T2 utils purpose 14               = 132
writer:process           T0 source 39, metadata 56, own record 34 | T1 clean_data 34
                         | T2 processor + utils purposes 16 + 14                                       = 193
writer:run               T0 source 16, metadata 52, own record 28 | T1 process 34
                         | T2 main + processor purposes 13 + 16 | T3 clean_data (depth 2) 34          = 193
```

**Information flow:** `utils`' analysis reaches `run` two hops away (tier 3), even
though `main.py` never imports `utils.py`.

### 5.6 Baselines (same targets, writer, budgets, executor and metrics; only context differs)

- **Baseline 1:** the target's source only.
- **Baseline 2:** the target plus the full source of every transitively reachable
  file, plus its own file. All of it is tier 0, with no reduction: anything over
  budget is CONTEXT_LIMIT, and counted.

---

## 6. Robustness: resume and the MADoc-R guard

- **Resume:** `run(..., run_id=X, resume=True)`:
  1. rebuilds the plan and checks the plan hash;
  2. restores task states;
  3. an interrupted RUNNING task goes back to PENDING, and the lost attempt doesn't count;
  4. a SUCCEEDED task whose output is missing (e.g. the store was lost) is reset and re-run;
  5. `retry_failed` gives failed tasks a fresh set of attempts.

  Verified for real: Ctrl-C mid-run left 4 calls in flight, journaled as
  "interrupted"; the resume finished all 72 docstrings **without re-running any
  finished worker**.
- **Guard for MADoc-R:** an invalid scheduling choice (a task that isn't ready, a
  duplicate, too many, idling), an invalid context choice (missing tier 0,
  invented items, over budget), or an exception falls back to the deterministic
  choice **for that one decision**. Fallbacks and decisions are counted: the
  fallback rate is itself a result. MADoc-R can never stall or corrupt a run.
- **Every run records its identity:** the system label (`madoc_d`, `baseline_1`,
  `baseline_2`, `madoc_r`), the full config, the model and prompt version of
  each agent, the policies, and one entry per session.

---

## 7. What gets measured

Per run:
- status counts per task kind;
- tokens in and out, LLM calls, latency;
- retries, reductions, context limits;
- policy decisions and fallbacks;
- **artifact reuse**: how many other tasks used each file's artifact.

Demo artifact reuse:
- `utils` is used by 3 tasks (worker processor, writer process, writer run);
- `processor` by 2;
- `main` by 0.

Exports for evaluation:
- `docstrings.jsonl`;
- `attempts.jsonl` (with manifests);
- `run.json`;
- `components.jsonl` (parser ground truth for retrieval);
- `references.jsonl`.

Quality is compared on the **common successful subset** of all systems.
Completion is reported over all targets.

---

## 8. Results so far (pipeline validation, not final results)

**Mock LLM (constant replies), full itsdangerous, 72 targets.** Measures cost and retrieval only:

| System | Completion | Input tokens | LLM calls | Retrieval precision | Retrieval recall |
|---|---|---|---|---|---|
| Baseline 1 | 100% | 20k | 72 | – | 0 |
| Baseline 2 | 100% | 278k | 72 | – | 0 (file-level recall 1.0) |
| MADoc-D | 100% | 81k | 79 | 0.84 | 1.0 |
| MADoc-R skeleton (tier ≤ 2 context policy) | 100% | 67k | 79 | 1.0 | 1.0 |

Retrieval here is measured against MADoc-D's own tier-1 rule, so its recall is 1
by construction. Its precision is below 1 because of tier-3 context. Which
relations count as "relevant" is an evaluation decision.

**Real local model** (qwen2.5-coder 7B via Ollama, 4k context, Apple M1 Pro),
2 files and 17 components:

| System | Completion | Input tokens | Wall time |
|---|---|---|---|
| Baseline 1 | 17/17 | 3.4k | 45 s |
| Baseline 2 | 17/17 | 14.4k | 93 s |
| MADoc-D | 17/17 | 13.9k | 160 s |

The quality numbers on 8 references are too few to mean anything. The real
worker and writer agents (from teammates) are not plugged in yet; these runs used
skeleton prompts.

**Findings from real runs:**
- Ollama silently truncates prompts beyond its runtime context, so the config
  must match it.
- Plan-time chunking counts only the source, not the tier-0 metadata. That can
  under-budget workers on small models.

---

## 9. Guarantees and costs

- **Determinism:** the plan, priorities, contexts and outputs (given
  deterministic agents) are identical across runs and concurrency settings.
  Everything is sorted by stable IDs.
- **Safety:** the core rejects illegal transitions; nothing is silently truncated;
  crashes lose only in-flight attempts; resume is hash-checked.
- **Complexity:**
  - planning is O(F + E) for the graph work, plus O(T + D) bitset operations for
    priorities (F files, E import edges, T tasks, D task dependencies);
  - selection is linear in the number of candidates;
  - the core updates incrementally (no rescans).
- **Tests:** 235 automated tests, including:
  - a golden plan checked against an independent networkx oracle;
  - random-walk property tests;
  - simulated crashes and resume;
  - concurrency caps;
  - repeated-run determinism;
  - conformance kits for every pluggable component.

---

## 10. Known limitations and open decisions

- **Ground truth for retrieval** is parser-derived. Calls through dynamic dispatch
  are invisible to it, and `super()` calls are not resolved.
- **Worker tier 1 looks only at *direct* prerequisites.** References through a
  re-exporting module are missed.
- **Under `block` or `stop`,** one oversized chunk blocks its whole file.
- **Open team decisions:**
  - the index hash should include metadata;
  - how the artifact store is keyed;
  - the order of `bases`;
  - where generation settings live;
  - the schema of the worker's per-component data;
  - a richer state view for MADoc-R.

---

## 11. Talking points

**Poster diagram candidates:**
1. The pipeline (§2).
2. The demo task DAG with the tiered context of `writer:run` (§5.5), showing
   information flowing two hops.
3. The itsdangerous concurrency timeline (§4.2): critical path versus writers filling slots.
4. The failure-policy table (§4.4).
5. The state machine (§4.1).
6. The three systems' cost and retrieval comparison (§8).

**Likely questions, with short answers:**

- *Why not just give the model the whole repository?*
  That is Baseline 2. It costs ~3.4× MADoc-D's tokens on itsdangerous and fails
  (CONTEXT_LIMIT) once files outgrow the window. At an 8k window it lost 33 of 72
  components.

- *Why deterministic?*
  It's reproducible, cheap, testable and debuggable. It's also the control
  condition: MADoc-R's gains must come from better decisions, not from different
  infrastructure.

- *How do you handle import cycles?*
  Strongly connected components become groups. Peers in a group run in parallel,
  each seeing the other's source rather than its artifact, which keeps the result
  deterministic.

- *What if a file is too big?*
  It is chunked at plan time, along function and class boundaries, with the
  preamble and class header repeated. A single function that's too big is reported
  as CONTEXT_LIMIT, never truncated.

- *What if an agent fails?*
  Typed errors, retries with backoff, a one-time context shrink on overflow,
  validation, then the failure policy (degrade, block or stop).

- *What if the machine dies?*
  Everything is journaled in SQLite with careful write ordering. Resume continues
  where the run stopped, checking the plan hash first.

- *How do you know the context was good?*
  Every attempt's manifest records what was included, dropped and reduced.
  Precision and recall are computed against the parser.

- *How is MADoc-R kept honest?*
  The same core, budgets and agents. A guard validates every decision and falls
  back per decision. The fallback rate is reported.

**Next-step and evaluation ideas:**
- ablations:
  - tiers (no tier 1, no tier 3);
  - `writer_call_depth`;
  - failure policies under injected agent failures;
  - context-window sizes (where does Baseline 2 break down?);
- cost versus quality curves;
- artifact reuse as an explanation of quality;
- MADoc-R's fallback rate and decision cost;
- robustness under fault injection (the mock server can inject errors).

---

## 12. Glossary

- **Artifact:** a worker's structured output for a file: its purpose, plus a
  record per component.
- **Component:** a function, method or class; a docstring target if *eligible*.
- **Group:** a strongly connected component of the import graph (an import
  cycle), or a single file.
- **Tier:** priority class of a context item. Tier 0 is mandatory.
- **Manifest:** the record of one attempt's context: included, dropped,
  reduced, missing.
- **Passthrough file:** a re-export-only file that gets no worker.
- **Journal:** the SQLite record of the run's states, attempts, docstrings and
  partial results. It is the source of truth for resume.
- **Plan hash:** the fingerprint of the index, config and task graph that a
  resume must match.

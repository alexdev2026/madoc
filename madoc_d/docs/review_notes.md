# MADoc-D review notes

Phase-1 review of the scaffold: the scope doc, the module docstrings, the contracts and the tests,
read before any implementation. Line numbers refer to the scaffold as delivered.

Status markers: **[fixed]** handled in the implementation; **[open]** needs a team decision or
belongs to someone else's area; **[doc]** wording only.

## (a) Blocking: the spec or tests are wrong or contradictory

None. Every test I traced is consistent with the scope doc and the docstrings, and the spec can be
satisfied as written. The items below are gaps (cases the spec doesn't cover) and risks, not
contradictions.

## (b) Should fix: real risks

1. **`content_hash` ignores fields that reach agents.** `contracts/repo.py:89-107` hashes neither
   `ComponentRecord.metadata`, `FileRecord.metadata` nor `unresolved_imports`. But
   `render.metadata_text` (`render.py:18-31`) puts `c.metadata` into every worker and writer
   context. If the preprocessor changes its metadata between sessions, the plan hash stays the same,
   so resume accepts the run and mixes contexts built from two index versions.
   *Fix:* include `metadata` (as JSON with `sort_keys`) in `content_hash`. This changes the golden
   `index_hash`, so it needs a reviewed golden regeneration by the contract owner. **[open]**

2. **The artifact store is keyed by `file_id` only** (`contracts/store.py:8-24`). A persistent
   Qdrant collection shared by several runs (different modes, configs, or a degraded run) holds
   artifacts from *other* runs:
   - a dependent whose prerequisite failed in *this* run would quietly read the stale artifact
     instead of reporting it in `missing_dependencies`;
   - resume's "artifact present" check (`executor.py:91-96`) passes on a stale artifact.

   *Mitigation (implemented):* the executor hands context selection a filtered view of the store
   that only returns artifacts whose artifact task SUCCEEDED in this run. **[fixed]**
   *Remaining:* resume repair still can't tell a stale artifact from a current one. Key the store
   by `(plan_hash or run_id, file_id)`, or record the producing `run_id` in the payload.
   Storage owner. **[open]**

3. **A writer could read artifacts outside its dependency closure** (`context.py:8-22`). Writer
   tier 1 and tier 3 follow `calls` and `bases`. If the preprocessor ever resolves a reference to a
   file that isn't a transitive prerequisite, whether that artifact is present when the writer runs
   depends on thread timing, so the context would no longer be deterministic.
   *Fix (implemented):* writers only read artifacts of their own group and of files transitively
   reachable in `plan.file_graph`. References outside that closure are ignored. **[fixed]**

4. **`depends_on` is sorted as strings, so chunk order is lost.** `plan.py:36` sorts dependencies
   lexicographically, which puts `...#chunk10` before `...#chunk2`. The `task_id` tiebreak in the
   priority formula (`plan.py:122`) has the same issue. Anything that takes chunk order from
   `depends_on` would hand partials to `combine` out of order, breaking "first partial wins".
   *Fix (implemented):* the combine step orders partials by `ChunkSpec.index`. Consider
   zero-padding the chunk index in task IDs (`#chunk02`). **[fixed]** (task-ID format **[open]**)

5. **Chunker gap: a class that can't be split** (`chunking.py:58-63`). The spec doesn't say what
   happens when a class doesn't fit alone *and* either preamble plus class header already exceeds
   the budget (for example a huge class-level dict), or it has no children to split into.
   *Fix (implemented):* emit one `oversized=True` chunk holding preamble plus the whole class, with
   the class and all its descendants as targets. It then becomes CONTEXT_LIMIT like an oversized
   function. **[fixed]**

6. **A combine where every chunk failed reports success with an empty artifact**
   (`chunking.py:84-99`, `executor.py:9`). Dependents would then see an empty purpose and no
   records, and the file would *not* appear in their `missing_dependencies`.
   *Fix (implemented):* if every partial is `None`, the combine task fails (FAILED), so dependents
   correctly degrade, block or stop. This is a deviation from the scope doc, listed below. **[fixed]**

7. **Under `block` or `stop`, one oversized chunk loses the whole file** (`core.py:17-24`). The
   combiner is designed to tolerate failed chunks (`failed_chunks`, `missing_components`). But
   under `block` the combine task is BLOCKED by any CONTEXT_LIMIT chunk, and with it every writer
   of the file and every dependent. Under `stop` the whole run ends.
   *Suggestion:* let combine always use degrade-style readiness. I left this as specified: core
   readiness is uniform, and changing it would be a spec change. **[open]**

8. **The manifest doesn't record what went into the reducer** (`context.py:71-79`). After a
   reduction, `included` holds only a `reduced` item whose ref is the task ID, and the tier-1 refs
   that were compressed are recorded nowhere. Retrieval precision and recall can't be computed for
   reduced contexts, and nothing can recover it after the run.
   *Fix (implemented):* new field `ContextManifest.reduced_from: tuple[(kind, ref, tier, tokens)]`,
   defaulting to `()`, so positional construction still works. **[fixed]** (deviation, listed below)

9. **Store and journal write failures aren't specified** (`executor.py:18-22`). If
   `put_artifact` raises (Qdrant down), the spec doesn't say whether the task or the run fails.
   *Implemented:* an `Exception` from the store is recorded as a failed attempt of that task. The
   core's "any other exception → FAILED" rule applies, and the run continues under the failure
   policy. A journal error propagates: the journal is the source of truth, so the run stops and is
   marked "interrupted" if the journal is still writable. *Team to confirm.* If Qdrant is down
   entirely, every worker fails, so a store outage should probably stop the run instead. **[open]**

10. **Crash windows between journal writes** (`journal.py:6-10`). Saving the docstring, recording
    the attempt and saving the task state were separate commits. A crash between them left a
    "succeeded" attempt row next to a RUNNING state, and resume then journaled a second attempt
    with the same number.
    *Fix (implemented):* `RunJournal.batch()` groups each task's result writes into one SQLite
    transaction. For workers, the external store write still comes first, as the spec requires;
    the upsert is idempotent. **[fixed]**

11. **`ContextPolicy` runs on pool threads** (`executor.py:20-22` and the CLAUDE.md rule). That
    makes `GuardedContextPolicy.fallbacks` a counter shared across threads, and a MADoc-R context
    policy must be thread-safe.
    *Fix (implemented):* the guard's counter is protected by a lock. The thread-safety requirement
    is now documented in `policy.py`. **[fixed]**

12. **The passthrough oracle is narrower than the docstring.** `plan.py:68-78` allows
    `if`/`try` blocks and any `__all__` assignment. The golden oracle (`make_golden.py:26-38`)
    allows only a flat `Import`, `ImportFrom`, `Pass`, a constant expression and a plain
    `__all__ = ...`. No fixture hits the difference today. A repo whose `__init__.py` has
    `if TYPE_CHECKING:` or `__all__ += [...]` would make the oracle and the code disagree.
    *Fix:* align `make_golden.py` with the docstring, and add a fixture for it. **[open]**

13. **`bases` are stored in alphabetical order, not declaration (MRO) order**
    (`preprocess/stub.py:334`, `tuple(sorted({...}))`). Writer tier 1 picks "the method c
    overrides" by a breadth-first walk "in `bases` order" (`context.py:15-16`). With more than one
    internal base, it picks whichever base sorts first, which may not be the one Python resolves.
    *Fix (preprocessing team):* keep `bases` in declaration order. It is already deterministic,
    because it is source order. **[open]**

14. **Resume under `stop` together with repair** (`executor.py:91-96`, `core.py:72-77`). Restoring
    a stopped run re-applies the stop policy. A SUCCEEDED task that repair resets (its artifact is
    gone) is therefore SKIPPED instead of re-run, unless `retry_failed=True`.
    *Implemented as specified* (resumed cores always reach `is_finished()`). Document this, or clear
    `stopped` on repair. **[open]**

15. **Worker tier 1 only looks at direct prerequisites** (`context.py:26-28`). Re-exports through
    a non-passthrough module (a imports `X` from m, m re-exports it from n) resolve `calls` to n,
    which is not a direct prerequisite of a, so the reference is dropped. That lowers the
    retrieval recall MADoc-D is supposed to anchor.
    *Suggestion:* search transitive prerequisites outside the group. This is still deterministic,
    because they are all ancestors. Left as specified. **[open]**

16. **The stub preprocessor aborts on one unparsable file** (`preprocess/stub.py:93`, where
    `ast.parse` raises). The orchestrator side handles it: `is_passthrough_file` treats an
    unparsable file as content. The real preprocessor should skip and report bad files rather than
    fail the whole index. Preprocessing owner. **[open]**

17. **The executor docstring contradicts itself** (`executor.py:12-16` vs `:20-22`). Step 3 reads
    as if candidates and context are built on the main thread before submission. Step 4 and
    CLAUDE.md say context selection, the policy and the reducer run inside the submitted callable.
    *Implemented per step 4 and CLAUDE.md:* the main thread only decides, persists and changes
    state. **[doc]**

## (c) Nice to have

1. **Setup:** `python -m venv` picks up macOS's system Python 3.9. `pip install -e` then fails
   with a misleading "requires a setuptools-based build" message, because `requires-python` is
   ≥3.11. Say `python3.11 -m venv .venv` in CLAUDE.md and the README. **[open]**
2. **Large repos:** `RepoIndex.components_in` and `eligible_components` (`repo.py:73-81`) are
   O(C) per call. Planning (implemented) groups components by file once, and counts transitive
   descendants with integer bitsets, so it isn't O(F·C). Journal writes are batched.
   Real-repo scale is still untested. **[fixed]** (planning side)
3. **Baseline 2, own file in a cycle** (`context.py:34-36`). A file in a cycle is reachable from
   itself. *Implemented:* with `baseline2_include_own_file=False` the own file is excluded even
   then, which matches the intent of D3. **[fixed]**
4. **Default run IDs have one-second resolution** (`executor.py:88`). Two runs started in the same
   second on the same index and config collide (`ValueError`). Add milliseconds or a short random
   suffix if this matters. **[open]**
5. **Context-overflow shrink state lives in memory only.** After a resume, a task that already
   overflowed once gets another full-budget try. Harmless. **[open]**
6. **No manifest when tier 0 alone doesn't fit:** a CONTEXT_LIMIT raised before any agent call
   journals `manifest=None`. Recording the tier-0 token count would let evaluation report how far
   over the budget each failure was. **[open]**
7. **Partials only round-trip JSON-native data.** A worker putting sets or custom objects in
   `ComponentSemantics.data` makes `save_partial` raise instead of silently changing types.
   Document it in the worker contract. **[open]**
8. **Wording** **[doc]**:
   - §5.1 "constants-in-expressions" reads as if constant assignments are allowed, which
     contradicts "a constants-only module is not passthrough". Say "bare constant expressions".
   - §5.5 "writers go in source order" is really (group, file, line).
9. **Could be deferred (possibly over-engineered for now):**
   - The tier-1 reducer path has no real reducer yet (D7). It costs little and is tested, so keep it.
   - The `ContextPolicy` hook exists before any MADoc-R context policy does.
   - The `stop` policy is unlikely to be used for experiments.

   None of these is complex enough to be worth removing.
10. **Concurrency changes call order, not outputs.** With `max_concurrency > 1`, the order of
    agent calls and journal rows depends on completion timing. Contexts don't (item 3), and
    neither do docstrings from deterministic agents. Only `max_concurrency=1` repeats the call
    order exactly. Say so in the scope doc.

## Found during implementation

- **[fixed]** A task whose context was shrunk after an overflow must keep the shrunk budget on
  later attempts. Otherwise "once per task" doesn't hold: a transient error after the shrink would
  give the next attempt the full budget again. The executor now remembers shrunk tasks, and only an
  overflow *resubmission* skips the backoff sleep.
- **[fixed]** The reducer's usage is attached to the `ContextLimitReached` it raises when its
  output overshoots, so the tokens spent still reach the attempt row.

- **[open]** In baseline modes, every context item is tier 0, so the 75% overflow "shrink"
  rebuilds an identical prompt whenever tier 0 still fits the smaller budget. The resubmission
  is then a wasted LLM call that can only overflow again. Seen with the skeleton agents against
  the mock server's context-window emulation.
  *Fix:* if the shrunk context equals the original, go straight to CONTEXT_LIMIT.

## Found while building the skeletons

- **[fixed]** Relative paths inside factory `options` resolved against the current directory,
  not the spec file. The spec now offers an explicit `{spec_dir}` placeholder.
- **[fixed]** `madoc check` ran the store kit against the run's real store and namespace, and
  constructed that store. It now builds no real store, and checks the store only against
  `[store].check_options`. The kit uses unique file IDs, so it is safe to repeat.
- **[open, evaluation]** Retrieval ground truth: MADoc-D's tier 3 (callees at depth 2) is extra
  context that `madoc_d_tier1` doesn't list, so the skeleton evaluator scores MADoc-D at
  precision 0.84 and recall 1.0 on itsdangerous. Which relations count as relevant is the
  evaluation team's decision; `components.jsonl` exports the raw relations for that.
- **[note]** `LLMScheduler` runs on the main thread, so each LLM scheduling decision pauses
  dispatch. That's acceptable for a skeleton. A real MADoc-R scheduler that is slower than the
  agents will throttle the run; this is worth measuring (session wall time vs decisions).

- **[open, should fix]** Plan-time chunking counts only the file's *source*, but a worker's
  tier 0 is source **plus the targets' metadata**. On exc.py the metadata is larger than the
  source (869 vs 756 tokens), so with tight budgets an un-chunked file is CONTEXT_LIMIT at
  dispatch. Found with a 4k-context model (Ollama).
  *Fix:* decide chunking (and fit chunks) on `source + metadata_text(targets)`.
  `chunking.py:46-74` and `plan.py` build_plan; this is a spec change.
- **[open, runtime]** Ollama silently truncates prompts longer than its runtime context
  (default 4096): a ~7k-token prompt was reported as 2,050 prompt tokens, with no error. With
  Ollama, `context_window` must equal Ollama's context (`ollama ps`), or Ollama must be started
  with `OLLAMA_CONTEXT_LENGTH`. LM Studio and vLLM reject such prompts instead, which the client
  maps to ContextOverflowError.

## Status after implementation (phase 3)

- Full suite: 155 passed, 8 runs in a row. The four concurrency-sensitive executor tests passed
  30 runs in a row with no failures.
- `python -I tests/fixtures/golden/make_golden.py` reproduces the golden file exactly: no
  `git diff`.
- Smoke run on itsdangerous, using `FakeAgentsBundle`, `max_concurrency=4` and a 5 ms delay:
  - 7 workers and 72 writers, all succeeded; 79 LLM calls;
  - retries, reductions, context limits and fallbacks all 0; peak concurrency 4;
  - artifact reuse: `encoding` 25, `exc` 16, `serializer` 11, `signer` 9, `timed` 2, `_json` 1,
    `url_safe` 0.
- Fixed in the implementation: b2 (mitigated), b3, b4, b5, b6, b8, b9 (provisionally), b10, b11,
  c2, c3.
- Still open, for the team: b1, b2 (store keying), b4 (task-ID format), b7, b9 (confirm the
  policy), b12, b13, b14, b15, b16, and c1, c4–c8.

## Deviations from the scope doc

- `ContextManifest.reduced_from` was added (b8).
- A combine where every chunk failed is FAILED, not an empty success (b6).
- A class that can't be split becomes one oversized chunk (b5, a gap the spec doesn't cover).
- Context selection reads only this run's succeeded artifacts, and writers only read artifacts
  inside their dependency closure (b2, b3).
- A policy's valid context choice is reordered into candidate order, so MADoc-R and MADoc-D differ
  only in *which* items they pick, not in order.

## Integrating the teammates' worker and writer (Dec 2026)

Decision: their agents are the reference. The orchestrator was changed to fit
them, protected files included (authorised). Each change is listed here.

**Contract and orchestrator changes**
- `WorkerRequest`/`WriterRequest.artifacts`: the dependency artifacts a task may
  read. `ContextKind` gains `"file_artifact"`.
- `context_owner = "agent"`:
  - their agents build their own prompts, split files (≤12 components per part)
    and reduce long dependency context;
  - the orchestrator does no chunking, no passthrough contraction and no budget
    enforcement;
  - a `ContextOverflowError` becomes CONTEXT_LIMIT with no retry.
- Writers read whole files, as theirs do. A writer depends on the files its
  component refers to (their `referenced_components`, given in
  `metadata["reads_files"]`). Workers run only for those files and the files
  they depend on. On the sample this is exactly the 388 files their worker run
  explained, out of 569 in the full dependency closure.
- `worker_retry_missing = false` for their worker, which already re-asks once
  for components it left out.
- `index_check`: definitions nested inside functions or methods are now valid
  components. Their preprocessor records them, and a ChatDev sample target is one.
- Manifests record the artifacts each agent *actually looked up*, not what the
  orchestrator offered.

**Differences that remain (by design)**
- **Cycles.** Their fixed-order run handles the files of a dependency cycle one
  after another, so later files see records of earlier ones. MADoc-D runs a
  cycle's files without peer records: a cycle is one group, and its workers
  see only prerequisites outside it. Their order depends on the iteration
  order; ours does not.
- **Retries.** Their functions swallow model errors and never retry. The
  adapter maps their error strings back to types:
  - "context limit" becomes ContextOverflowError;
  - a call that got no response becomes a transient error, retried 3 times with
    10 s backoff;
  - an unusable reply becomes a final failure, as in their runs.
- **Platform.** MLX is macOS-only. On the CloudLab node the same models run as
  GGUF Q4_K_M under llama.cpp, so all systems are re-run there (see
  `docs/cloudlab.md`).

**Findings in their code and data (to raise with them)**
1. Their database (`data/madoc.db`) stores the original docstrings next to the
   cleaned sources. They are cleared before any prompt, and a test checks that no
   reference docstring reaches a request. Still, one wrong query would leak them.
2. Their cleaner removes blank lines, so line ranges differ from the original
   files. The itsdangerous IDs match the vendored fixture (our 72 ⊂ theirs), but
   the line numbers don't.
3. Their tables count unusable docstrings as failures. Errors are recorded only
   as strings, which our adapter has to parse ("context limit", "no response").
   A typed error field would be more robust.
4. `lms load --parallel` (used by their loader) and per-slot context
   behaviour are not in LM Studio's documentation. `scripts/team/load_models.sh`
   falls back if the flag is refused, and `madoc_agents.team_probe` checks that
   long prompts are read whole under parallel load.
5. `MemoryBudget` (22 GiB) assumes Apple unified memory. On a GPU it should be
   effectively off: set `MADOC_TEAM_MEMORY_GIB`.
6. Their packages `writer` and `chunker` use PEP 695 `type` statements, which
   need Python ≥ 3.12. They pin 3.14.
7. Their project is also named `madoc` (pyproject). Installing both
   projects in one environment would clash. We use their source on `sys.path`
   plus a separate locked environment for scoring.
8. The Dataset/Evaluation folder uses a different setup:
   - model: Qwen2.5-Coder-7B with 16k context and 512 output tokens;
   - sample: 30 MetaGPT components;
   - its own preprocessor.

   Which sample and preprocessor are final? We use the Worker+Writer team's
   database and 300-component sample, which their evaluation code also scores.

**Platform finding (Dec 3): the GGUF build of the writer breaks the docstring format**
- Baseline 1 on the 300-component sample on the CloudLab node (LM Studio, GGUF
  Q4_K_M, llama.cpp CPU): 69.0% usable vs 90.7% in their Mac/MLX run. 66
  components were usable only on the Mac, 1 only on the node. Most failures
  are code instead of a docstring (81), plus 12 replies cut off at max_tokens.
- The 66 were replayed one at a time on one Mac (M1 Pro), with identical prompt
  token counts: the MLX 4-bit writer gave 63/66 usable (21 replies identical
  to their run); the GGUF Q4_K_M writer gave 7/66 usable.
- So the drop follows the GGUF model/llama.cpp engine, not CloudLab or the
  CPU, and a GPU running GGUF (e.g. Great Lakes) would show it too. Untested:
  whether a less-compressed GGUF (Q8_0) avoids it. The worker (gemma-4-e4b) ran
  as GGUF on the node too, so that node's MADoc-D artifacts are suspect.
- Results must come from MLX (a Mac), or from an engine shown to match MLX
  on this replay (scripts/team/compare_with_mac.py --ids ...).

## Platform finding (Dec 3, Great Lakes): full-precision Gemma 4 also breaks the writer format

Verify job 204936 ran gemma-4-E2B-it (bf16, vLLM 0.34, one A40 shared through MPS) on the
same 66 writer prompts. The server read the same prompts (their recorded token count + 1,
the BOS token) and the probe read 111k-token prompts whole, but only **9/66** replies
were usable (42 "contains code", 15 "did not finish: length"); 14/20 on the 20 default
components (their Mac: 18/20).

| Writer build | Engine | Usable of 66 |
|---|---|---|
| MLX 4-bit (their Mac / your Mac) | LM Studio MLX | 66 / 63 |
| GGUF Q4_K_M | LM Studio llama.cpp | 7 |
| original bf16 | vLLM (Great Lakes) | 9 |

The failing replies echo the component's source with the docstring inserted (`class X:\n
"""..."""` and the body); even the 9 usable ones start with the `class` line. So the
format their `read_response` expects comes from the **MLX 4-bit build**, not from the model
in general: the GGUF note above is one case of this. Their results depend on that exact
build; worth telling the teammates and stating in the report.

## Platform finding (Dec 3, later): LM Studio's MLX engine reproduced outside LM Studio

To run the MLX 4-bit build on Great Lakes, the writer was served on the Mac with LM
Studio's **own** MLX engine (`mlx_engine`, bundled with LM Studio 1.15.2's MLX backend:
mlx 0.32.4, mlx_lm 0.31.4.dev132, mlx_vlm 0.8.0, transformers 5.24.0, Python 3.11)
through `madoc_agents.mlx_server`, and the 66 gate prompts were replayed against LM
Studio's own replies on the same Mac (`work/mac_mlx.jsonl`):

| Setting | Prompt tokens = LM Studio | Usable of 66 | Identical to LM Studio |
|---|---|---|---|
| engine's own HTTP server (`mlx_engine.server`) | no: +278 on every prompt | (not run) | - |
| tokenizer template, no repeat penalty | 66/66 | 65 | 12/66 (3/12 fresh) |
| tokenizer template, **repeat penalty 1.1** | 66/66 | 63-65 | **12/12 fresh**, 59/66 over a run |

- **LM Studio applies a repeat penalty of 1.1** (its default) although their client
  never sends one. It changes greedy output, so it is part of "the setup" their results
  depend on. Worth telling the teammates.
- The engine's own server renders a vision model's (Gemma 4's) system message as a
  Python list (`[{'type': 'text', ...}]`), 278 extra tokens. LM Studio does not use that
  path; it renders the template from the tokenizer, as `mlx_server` does.
- The remaining differences over a whole run (7/66) come from the engine's prompt-prefix
  cache and batching (a reply identical on a fresh server differed later), so LM Studio
  is not byte-deterministic either: their run and this Mac agree on 21/66 replies.
- On CUDA the weights and engine are the same but some mlx-vlm kernels are Metal-only
  and fall back to generic ones, so small numeric differences are expected. The
  STAGE=gate job measures whether the format survives.

**Result on Great Lakes (gate job 212927, Dec 4):** LM Studio's engine on mlx's CUDA backend
(one A40) gave **63/66** usable writer replies on the gate, the same as the Mac's LM Studio
replay (GGUF 7/66, vLLM bf16 9/66), and 18/20 on the 20 extra components (their Mac 18/20).
Prompt token counts match the Mac exactly; 18/66 replies are byte-identical (Metal and CUDA
kernels differ in rounding, so wording differs). Deviation to report: Apple GPU vs NVIDIA GPU.

**Second CUDA gap (verify job 215285):** LM Studio's engine applies JSON-schema constraints
(the worker's `response_format`) with a Metal-only kernel that has no fallback, so the worker
failed on CUDA while the writer (no schema) worked. `madoc_agents.mlx_server` replaces it off
Apple GPUs with plain mlx operations that compute the same mask (equal on 181 random cases;
greedy replies byte-identical to the Metal kernel's on the Mac). Same constraint, different
kernel: no deviation in behaviour expected.

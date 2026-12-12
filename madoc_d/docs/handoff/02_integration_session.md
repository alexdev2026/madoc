# Handoff: integrating teammates' agents into MADoc-D

*For a Claude Code session in `/Users/alexdev/Desktop/MaDoc/madoc-orchestrator`,
started once the teammates' worker and writer agents arrive. Read `CLAUDE.md`
first. This file is the state of play as of 2026-12-02, plus a step-by-step
integration plan.*

---

## 1. What exists (all committed; `git log --oneline` shows ~24 commits)

The deterministic orchestrator (MADoc-D) is implemented and tested: **235 tests
pass**, and the golden plan reproduces with no diff. Beyond the original scope,
the repo now has the seams and stand-ins teammates' parts plug into.

| Path | What it is |
|---|---|
| `src/madoc/contracts/` | Shared data contracts (RepoIndex, agent protocols and errors, ArtifactStore, TokenCounter). **Protected: do not edit.** |
| `src/madoc/orchestration/` | MADoc-D: `plan`, `chunking`, `core`, `context`, `validation`, `policy`, `journal`, `executor`, `metrics`. `config.py` and `render.py` are protected. |
| `src/madoc/interop/` | `index_files` (versioned `index.json` / `references.json`) and `index_check` (RepoIndex contract checker; `run()` validates first) |
| `src/madoc/runspec.py` | TOML run specs: every component named as `module:attr` + `options`; strict keys; `{spec_dir}` placeholder; `[store].check_options` |
| `src/madoc/cli.py` | `madoc run / export / check / check-index / stub-index / evaluate / mock-llm` |
| `src/madoc/testing/conformance.py` | Kits: `check_worker`, `check_writer`, `check_reducer`, `check_store`, `check_scheduling_policy`, `check_context_policy`. Each sends the exact requests a run sends (via `executor.build_context` / `build_request`). |
| `src/madoc/testing/mock_llm.py` | Mock OpenAI-compatible server: schema-driven replies, fault injection, context-window emulation, delay |
| `src/madoc/skeletons/` | STAND-INS: `llm.ChatClient`, `agents.Skeleton{Worker,Writer,Reducer}`, `store.SQLiteArtifactStore`, `policies` (LLMScheduler, WritersFirstScheduler, TierCapContextPolicy), `evaluate` |
| `docs/integration.md` | Per-teammate contract, checks and plug-in point; export schema; run-spec reference |
| `docs/review_notes.md` | Review findings ([fixed] / [open]), deviations from the scope doc, findings from real runs |
| `examples/*.toml` | Fake-agent specs, skeleton specs (mock server or LM Studio), `template_real_agents.toml` |
| `examples/ollama/small_*.toml` | Real-model specs (Ollama, qwen2.5-coder:7b, 4k context) on `examples/data/itsdangerous_small` (exc.py + encoding.py, 17 components) |
| `examples/data/` | `itsdangerous` (full, 72 components) and `itsdangerous_small` index + references (from the stub preprocessor) |
| `examples/runs/` | **gitignored.** Earlier Ollama run outputs: `ollama.sqlite`, `exports/ollama-*`, `ollama_report.json`. Useful as a baseline to compare against. |

### Rules that still apply (from CLAUDE.md)

- Don't edit `contracts/`, `config.py`, `render.py`, the existing `testing/`
  files, `preprocess/stub.py` or existing tests to make anything pass. Adding new
  tests or modules is fine.
- Never regenerate `tests/fixtures/golden/itsdangerous_plan.json` to make a test pass.
- The orchestrator stays standard-library only.
- Be deterministic: sort by stable IDs.
- Only the executor's main thread changes state.
- Never swallow a `BaseException` that isn't an `Exception`.
- Commit after each green step.

---

## 2. Environment facts (checked 2026-12-01/02)

- **Python:** use `.venv` (Python 3.11): `source .venv/bin/activate`. The system
  `python3` is 3.9 and can't install the package.
- **Local model:** Ollama is running at `http://localhost:11434/v1` with
  `qwen2.5-coder:7b`.
  - Its runtime context is **4,096 tokens** (`ollama ps` → CONTEXT). Ollama
    **silently truncates** longer prompts: a ~7k-token prompt was reported as
    2,050 prompt tokens, with no error.
  - So `context_window` must equal Ollama's context, or Ollama must be restarted
    with `OLLAMA_CONTEXT_LENGTH=16384 ollama serve` (ask the user first; it's
    their machine) and the spec raised to match.
  - The first call after idle takes ~20 s to load the model.
- **LM Studio** is not installed. **vLLM** is not available locally.
- **No-GPU testing:** `madoc mock-llm [--port 1234] [--context-chars N] [--delay-s S]`.
- **Real-model reference run** (skeleton agents, Ollama, the 17-component
  subset): all three systems 17/17.
  - Baseline 1: 3.4k input tokens, 45 s.
  - Baseline 2: 14.4k input tokens, 93 s.
  - MADoc-D: 13.9k input tokens, 160 s.
  - The largest prompt was 1,967 tokens, so nothing was truncated.

---

## 3. What the teammates' agents must satisfy

The full detail is in `docs/integration.md` §2. The essentials:

- **Interfaces:**
  - `WorkerAgent.analyze(WorkerRequest) -> AgentOutput[SemanticArtifact]`;
  - `WriterAgent.write(WriterRequest) -> AgentOutput[DocstringResult]`.
- **Synchronous**, and called concurrently from pool threads, so they must be thread-safe.
- **Coverage:** a worker must cover every `target_component_ids` entry. Chunk
  requests have `request.chunk` set and cover only that chunk's targets.
- **Writer output:** the docstring body only, no surrounding quotes, and no `"""`
  inside.
- **Typed errors**, never raw exceptions. An untyped exception fails the task
  with no retry:

  | Situation | Error |
  |---|---|
  | transient (timeout, 5xx, 429) | `TransientAgentError` |
  | bad output | `InvalidOutputError` |
  | prompt too long | `ContextOverflowError` |
  | permanent | `FatalAgentError` |

- **Usage:** a real `Usage` (tokens, `llm_calls=1` per call, latency).
- **JSON-native data:** `ComponentSemantics.data` must be JSON-native (it is
  journaled and rendered as JSON).
- **Optional `describe()`** returns a JSON-safe dict (model, prompt_version,
  temperature, max_tokens, ...). It is recorded with every run.
- **Construction:** built from a spec as `factory(**options)`.

---

## 4. Integration plan (do these in order; commit after each green step)

### Step 1: get their code in without touching orchestrator internals

- Find out how it's delivered (a separate package/repo, a zip, files).
  - Preferred: keep it outside `src/madoc/`, install it with
    `pip install -e <path>`, or reference it via `python_path = [...]` in the spec.
  - If it has to live in this repo, put it under a new `src/madoc_agents/` (or
    similar), not under `src/madoc/skeletons/`.
- Read their code fully before running it.
- Check for these mismatches:
  - async methods;
  - returning dicts instead of the dataclasses;
  - their own LLM client raising generic exceptions;
  - different constructor arguments;
  - expecting file paths instead of requests;
  - expecting references (they must **never** see references);
  - non-JSON data.
- If the interface differs, write a **thin adapter** in a new module
  (`src/madoc_agents/adapters.py` or in their package) that maps their API onto
  the protocols and maps their exceptions onto the error classes. Don't change
  contracts to fit them; raise contract changes with the user instead.
- If they built on `madoc.skeletons.llm.ChatClient`, error mapping and usage
  already work.

### Step 2: conformance, without a GPU first

```
madoc mock-llm --port 1234 &        # if their client is OpenAI-compatible
python -c "from madoc.testing.conformance import check_writer; from THEIR_MODULE import THEIR_WRITER as W; print(check_writer(W(base_url='http://localhost:1234/v1', model='mock')))"
```

- Then do the same against Ollama (`base_url=http://localhost:11434/v1`,
  `model=qwen2.5-coder:7b`).
- The mock replies are schema-driven. If their worker uses JSON-schema structured
  output, the mock produces valid instances. If they parse free text, the mock's
  fixed reply may not fit, so use Ollama for the real check.
- Fix every PROBLEM, then add a pytest (`tests/test_team_agents.py`) that runs
  the kits against the mock server, so regressions show up.

### Step 3: budgets must match their prompts and the model

- **Measure their real prompt overhead** (system prompt + instructions + schema)
  and set `prompt_overhead_tokens` to at least that, plus a margin.
- Set `worker_output_tokens` / `writer_output_tokens` to their `max_tokens`.
- For Ollama: overhead + outputs + input budgets must fit 4,096 (or the raised context).
- Run `madoc run SPEC --dry-run` first. It uses fake agents, but the budgets,
  chunking and CONTEXT_LIMITs are real.
- Known trap: plan-time chunking counts only source, not the tier-0 metadata
  (`docs/review_notes.md`). With small windows, a worker on a large file can hit
  CONTEXT_LIMIT at dispatch. The dry run shows it. The workaround is more worker
  input budget (smaller `worker_output_tokens` or a larger window).

### Step 4: wire specs and run small

- Copy `examples/ollama/small_madoc_d.toml` (and the two baseline specs) to new
  `examples/team/*.toml`. Point `[agents.worker]` / `[agents.writer]` at their
  factories, keeping the same budgets.
- Then:
  ```
  madoc check SPEC
  madoc run SPEC --dry-run
  madoc run SPEC --run-id team-madoc_d
  ```
  and the same for both baselines.
- Inspect a few docstrings by hand: `RunJournal(path).docstrings(run_id)`.
- `madoc evaluate examples/runs/exports/team-* [examples/runs/exports/ollama-*]`
  compares their agents with the skeleton ones on the same subset.

### Step 5: scale up

- Run full itsdangerous (`examples/data/itsdangerous`, 72 components) for all
  three modes. Chunking will kick in at a 4k window, which is a good real test.
- Expect tens of minutes on the M1 with Ollama, so run it in the background.
- Test interruption: Ctrl-C mid-run, then `--resume`. Persistent resume across
  processes needs the SQLite store in the spec (see `examples/skeleton_madoc_d.toml`).
- Then `madoc evaluate` across the systems.

### Step 6: record and report

- Add findings to `docs/review_notes.md` and update `docs/integration.md` if the
  contract understanding changed.
- Summarise for the user:
  - what plugged in cleanly;
  - what needed adapters;
  - budget settings;
  - run results;
  - anything to raise with teammates.

---

## 5. Open decisions to raise with the user and team

From `docs/integration.md`, "Open contract decisions":
- **B1:** `content_hash` ignores metadata.
- **B2:** store keying. Per-run namespaces in the SQLite skeleton are a first answer.
- **B3:** `bases` order.
- **B4:** generation settings in the config hash, or only in `describe()`.
- **B5:** a richer `StateView` for MADoc-R.
- **B6:** the `ComponentSemantics.data` schema. Their worker defines it de facto;
  record what it is.
- **B7:** a `madoc_r` mode, versus the derived system label.

Plus these, from `docs/review_notes.md`:
- the chunking-vs-metadata budget gap;
- Ollama truncation;
- the baseline overflow-shrink resending an identical prompt (a wasted call);
- the retrieval ground-truth definition;
- the LLM scheduler running on the main thread.

---

## 6. Command cheat sheet

```
source .venv/bin/activate
pytest -q                                              # 235 passed expected
madoc check SPEC                                       # index + conformance of every component in the spec
madoc run SPEC --dry-run                               # fake agents; real budgets and context limits
madoc run SPEC --run-id ID [--resume [--retry-failed]]
madoc export SPEC --run-id ID [--out DIR]
madoc evaluate EXPORT_DIR ... [--out report.json]      # SKELETON metrics
madoc stub-index ROOT --repo-id R --include GLOB ... --source-root src --out DIR
madoc mock-llm --port 1234 [--context-chars N] [--delay-s S]
python -I tests/fixtures/golden/make_golden.py && git diff --stat   # must show no change
```

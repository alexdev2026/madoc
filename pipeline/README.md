# MADoc: worker and writer agents, with the 300-component sample

> This is the pipeline's own guide, written for the package it was first shared in. In the team
> repository, `MADoc/` is this `pipeline/` folder, and `scripts/setup.sh` at the top level
> unpacks `data/` and runs `uv sync` for you.


This package has everything needed to run MADoc's worker and writer agents, fully locally in LM Studio, on the 300-component evaluation sample. Use it to build MADoc-D on top of the same agents, data and scoring as MADoc-R, so the two can be compared fairly.

```
README.md            this file
MADoc/               the project (pipeline/ in the team repository)
  data/madoc.db      the database: repositories, files, components, dependencies, and every saved run
  data/nltk_data/    WordNet, for the METEOR score
  data/repositories/itsdangerous/   only needed by some tests
  report/            notes on how the prompts and models were chosen (not in Git)
```

## 1. What you need

- **A Mac with Apple Silicon.** The models run on LM Studio's MLX engine. We used an M4 Pro with 48 GB. The three models take 13.3 GiB, and requests may use up to 22 GiB more (see "Memory" below).
- **LM Studio** 0.4.28 or later, with the MLX engine (we used 1.15.2), and its `lms` command at `~/.lmstudio/bin/lms`.
- **uv** (https://docs.astral.sh/uv/). It installs Python 3.14 and the packages.
- **git.** Scoring refuses to run if the code has uncommitted changes, so each result can be traced to a commit.

## 2. Set up the project

```bash
cd MADoc
uv sync
uv run pytest -q
```

All 856 tests should pass. They don't need LM Studio.

## 3. The models

| Role | Model | LM Studio key | Identifier in requests | Folder under `~/.lmstudio/models/` | Context | Parallel |
|---|---|---|---|---|---|---|
| Worker | Gemma 4 E4B, MLX 4-bit | `google/gemma-4-e4b` | `gemma-4-e4b` | `lmstudio-community/gemma-4-E4B-it-MLX-4bit` | 131,072 | 4 |
| Writer | Gemma 4 E2B, MLX 4-bit | `gemma-4-e2b-it-mlx` | `gemma-4-e2b` | `madoc/gemma-4-E2B-it-MLX-4bit` | 131,072 | 4 |
| Orchestrator and reducer | Qwen3.5 4B, MLX 4-bit | `qwen/qwen3.5-4b` | `qwen3.5-4b` | `lmstudio-community/Qwen3.5-4B-MLX-4bit` | 262,144 | 2 |

All of this is set in `MADoc/llm/models.py` (`PROFILES`). The code also reads each model's `tokenizer.json` from its folder to count tokens, so the folders must match.

### Download them

**Gemma 4 E4B and Qwen3.5 4B:** download them in LM Studio from its own model catalogue, `google/gemma-4-e4b` and `qwen/qwen3.5-4b`. Pick the MLX 4-bit versions. Use the catalogue entries, not other Hugging Face uploads. Only the catalogue entries let requests turn Qwen's thinking off, and LM Studio puts their files in the `lmstudio-community/` folders shown above.

**Gemma 4 E2B:** LM Studio's own download of this model stalled for us, so we put the files in a folder of our own. Do the same, so that the key and folder match `llm/models.py`:

```bash
uvx --from huggingface_hub hf download lmstudio-community/gemma-4-E2B-it-MLX-4bit --local-dir ~/.lmstudio/models/madoc/gemma-4-E2B-it-MLX-4bit
```

Then check that `lms ls` lists `gemma-4-e2b-it-mlx`. If LM Studio gives any model a different key or folder, change `model_key` or `folder` for that model in `llm/models.py`.

### Load them

```bash
uv run python -m llm.models load
```

This loads all three models with their full context and parallel setting, under the identifiers above. It then sends each model a tiny request to check that it replies without thinking first. It should end with "All models are loaded with their full context." Later you can check them with `uv run python -m llm.models check`. Unload them with `~/.lmstudio/bin/lms unload --all`.

Two settings matter:
- **Full context:** inputs are never truncated. An input that doesn't fit is a context-limit failure, or for the writer the reducer shortens the records.
- **No KV-cache quantization:** leave LM Studio's KV cache settings at their defaults.

### Memory

`orchestrator/budget.py` (`DEFAULT_LIMIT_GIB = 22.0`) holds back requests until their expected memory fits. Reading two long prompts at once once made the Mac swap 45 GB. On a Mac with less than 48 GB, lower that limit. Runs only get slower.

## 4. The data

`data/madoc.db` is a SQLite database. Read it through `storage.database.Database`, never directly.

- **Evaluation sample:** 300 components from code2flow (10), MemGPT (10), ChatDev (48), MetaGPT (115) and autogen (117). They were chosen once, from facts about the code only (`experiments/sample.py`), and the IDs are in `experiments/sample_components.json`. Load them with:

  ```python
  from config.paths import DATABASE_PATH
  from experiments.sample import get_sample
  from storage.database import Database

  with Database(DATABASE_PATH) as database:
      sample = get_sample(database)  # {repository_id: [component, ...]}
  ```

  Use `get_components(database, sample=True)` to get the components and the `_sample` suffix for run names.
- **Development components:** 98, in `experiments/development_components.json` (`experiments.targets.get_development`). **Tune prompts only on these, never on the evaluation sample.**
- **Saved runs.** Every generated docstring, worker record and model call is in the database by run ID:

  | Run ID | What it is |
  |---|---|
  | `madoc_workers_gemma-4-e4b_sample` | Worker records for the 388 files that the sample's writers need, plus all their dependencies (4,329 components; 2 left missing). |
  | `madoc_writer_gemma-4-e2b_sample` | MADoc's writer on the 300 components, using those records. |
  | `baseline_1_gemma-4-e2b_sample` | Baseline 1: the writer with the target's file only. |
  | `baseline_2_gemma-4-e2b_sample` | Baseline 2: the target's file plus the full source of all its dependency files. |
  | Other runs | Earlier experiments: prompt tuning, other models and the full dataset. |

  Read them with `database.get_docstrings(run_id)`, `database.get_artifacts(run_id)` and `database.get_agent_calls(run_id)`.

## 5. The agents

All model calls go through one `agents.calls.AgentCaller`, built with one `orchestrator.budget.MemoryBudget`. Share both across all of a run's threads. Every call is recorded in a list of `AgentCall`s (`log`).

The SQLite connection must not be used from other threads. So read sources and metadata in the main thread, run the agents in a thread pool, and save the results from the main thread. `experiments/run_madoc.py` shows how.

```python
from agents.calls import AgentCaller
from llm.client import ModelClient
from orchestrator.budget import MemoryBudget

caller = AgentCaller(ModelClient(timeout=3600), MemoryBudget())
```

### Worker: `agents.worker.analyse_file`

```python
from agents.worker import analyse_file
from agents.worker_prompt import SYSTEM_PROMPT

result = analyse_file(caller, SYSTEM_PROMPT, source, metadata, artifacts, log)
# result.artifact is a StoredFileArtifact (agents/schemas.py): the file's purpose,
# one record per component (behavior, parameters, returns, exceptions, side
# effects, dependency usage, edge cases, evidence, uncertainties), and the
# components it could not explain.
```

- **What it takes:**
  - `source`: the cleaned file, from `database.get_cleaned_source(file_id)`.
  - `metadata`: from `database.get_metadata(file_id)`.
  - `artifacts`: the records that exist so far, by file ID.
- **What the worker sees:** the file, plus the records of the file's direct dependencies, never their raw source. A dependency without a record is shown as "Not analysed yet". So explain files **after the files they depend on**. `experiments.compare_worker_prompts.run_workers` does this level by level, with files in a cycle handled one after another.
- **Large files** are split into parts of at most 12 components (`agents/chunker.py`), and the parts are combined afterwards (`agents/combiner.py`).
- **Replies follow a JSON schema** and are checked. Missing components are asked about once more. Whatever is still missing is recorded, not guessed.

### Writer: `agents.writer.write_docstring`

```python
from agents.writer import write_docstring

result = write_docstring(
    caller, component, component_source, file_source, metadata, artifacts, log
)
# result.docstring is a GeneratedDocstring. Its .docstring is None if the reply
# could not be used, and .error says why.
```

- **What the writer gets:**
  - The target's code.
  - The full cleaned file that contains it.
  - The worker records of the components the target uses. A class is shown with its methods.
- **What it never gets:** the static metadata, its own file's record, the original docstring, or raw dependency source.
- **Prompt:** `writer/prompt.py` (`SYSTEM_PROMPT`, the "guided" prompt chosen for Gemma 4 E2B), with the messages built in `writer/messages.py`. The baselines use the same prompt and settings, so only the context differs.
- **Reducer:** if the input doesn't fit, it (Qwen) shortens the records for that request (`agents/reducer.py`). On this sample it was never needed: the largest writer input was 22K tokens.

## 6. Run and score

MADoc with a fixed order, with no orchestrator: workers on every needed file in dependency order, then one writer request per component. Afterwards it scores the run and compares it with both baselines:

```bash
uv run python -m experiments.run_madoc --sample
```

The runs above are already saved, so this finds nothing left to do. To score them again without the models:

```bash
uv run python -m experiments.run_madoc --sample --score-only
uv run python -m experiments.run_baseline 1 --model gemma-4-e2b --sample --score-only
uv run python -m experiments.run_baseline 2 --model gemma-4-e2b --sample --score-only
```

Reports are written to `results/`, and the full per-docstring results to `data/results/`.

Two things to know:
- **Use new run IDs for new runs.** A saved run refuses to continue with a different prompt, model or settings. This also applies if your LM Studio reports the model a little differently. For MADoc-D, copy `experiments/run_madoc.py`, give the runs their own names (for example `madoc_d_writer_..._sample`), and replace the fixed order with your scheduler.
- **Commit before you score.** Results record the commit they were scored with, so scoring stops if there are uncommitted changes. Scoring rewrites its report in `results/`, which counts as a change too. Between two scoring commands, commit the new report, or undo it with `git checkout results/`.

Every docstring is scored the same way (`evaluation/`):
- **Usable:** the reply is a docstring, not code.
- **Google style.**
- **Parameter precision, recall and F1.**
- **Exception coverage.**
- **Returns/Yields correct.**
- **Similarity to the original docstring:** ROUGE-L, METEOR and BLEU-4.

## 7. Results so far (Gemma 4 E2B writer, 300-component sample)

| | Baseline 1 | Baseline 2 | MADoc (fixed order) |
|---|---|---|---|
| Usable docstrings | 272 | 274 (18 too long for the context) | **292** |
| Google style | 31.3% | **58.3%** | 56.7% |
| Parameter F1 | **0.936** | 0.830 | 0.910 |
| Exception coverage | **80.5%** | 61.0% | 75.6% |
| Returns/Yields correct | **90.3%** | 73.7% | 88.5% |
| ROUGE-L | 0.199 | 0.205 | **0.231** |
| METEOR | 0.246 | 0.233 | **0.279** |
| Time | 2 min 26 s | 55 min 18 s | workers 2 h 48 min + writer 6 min |

The full tables are in `results/comparison_madoc_gemma-4-e2b_sample.md`.

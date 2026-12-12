# MADoc: repository-level docstring generation with small local models

MADoc writes Google-style docstrings for every class, function and method in a Python
repository using only small models that run locally. A **worker** model (Gemma 4 E4B) first
explains each file; a **writer** model (Gemma 4 E2B) then writes each docstring from the
target's file plus the worker's notes on the code it depends on. Two orchestrators decide
the order of the work: **MADoc-D** (deterministic rules) and **MADoc-R** (an LLM agent,
Qwen3.5 4B). They are compared with two baselines: the target's code only (Baseline 1) and
the target plus the raw source of every dependency (Baseline 2).

## What is in this repository

| Folder | What it holds |
|---|---|
| `pipeline/` | Preprocessing (repositories → cleaned code, components, dependencies, in `data/madoc.db`), the worker and writer agents, Baselines 1 and 2, and the evaluation (usability, Google style, parameters, exceptions, returns, ROUGE-L / METEOR / BLEU). Its guide: [`pipeline/README.md`](pipeline/README.md). |
| `madoc_d/` | MADoc-D: the deterministic orchestrator (`src/madoc/orchestration/`), the adapter that runs the pipeline's agents under it (`src/madoc_agents/team.py`), run scripts for a Mac and for the Great Lakes cluster, and the LLM-as-a-judge evaluation (`scripts/judge/`). |
| `madoc_r/` | MADoc-R, the agentic orchestrator. *(to be added)* |
| `data/madoc-data.tar.gz` | The database (`madoc.db`: 13 repositories, their components and dependencies, and every saved run), WordNet for METEOR, and the itsdangerous sources some tests need. `scripts/setup.sh` unpacks it. |
| `scripts/` | `setup.sh` (one-time setup) and `demo.sh` (an end-to-end check with no models). |

## 1. Requirements

- macOS (Apple Silicon) or Linux, with `git`, `curl` and [uv](https://docs.astral.sh/uv/getting-started/installation/).
  uv installs Python 3.14 and every package; nothing is installed system-wide.
- About 3 GB of disk for the environments.
- **Only for real runs:** the models. On a Mac: [LM Studio](https://lmstudio.ai) 0.4.28 or
  later with its MLX engine, and 48 GB of memory for the full setup (worker, writer and
  reducer loaded at full context). On a cluster: one NVIDIA A40 (48 GB); see section 4.

## 2. Install and check (no models needed, about 5 minutes)

```bash
git clone https://github.com/alexdev2026/madoc.git
cd madoc
scripts/setup.sh     # unpacks the data, builds the environments, runs all test suites
scripts/demo.sh      # runs all three systems on 17 components with a mock model, then scores them
```

`setup.sh` ends with three passing test suites (pipeline, MADoc-D in its own environment and
with the team's agents). `demo.sh` starts a mock server in place of LM Studio, so the
docstrings it produces are placeholder text and its scores mean nothing: it shows that the
data, worker, writer, MADoc-D, both baselines and the scoring run end to end.

## 3. Run with real models on a Mac (LM Studio)

1. **Download and load the models** as described in section 3 of [`pipeline/README.md`](pipeline/README.md), then:

   ```bash
   cd pipeline
   uv run python -m llm.models load     # loads worker, writer and reducer at full context, checks them
   cd ..
   ```

2. **Run the systems** on the 300-component evaluation sample (resumable: run again to continue):

   ```bash
   madoc_d/scripts/team/run.sh sample baseline_1 baseline_2 madoc_d
   madoc_d/scripts/team/score.sh sample      # -> madoc_d/work/results/sample/comparison.md
   ```

   Rough times on an M4 Pro with 48 GB: Baseline 1 about 3 minutes, Baseline 2 about an hour
   and MADoc-D about 3 hours (most of it the worker pass).

## 4. Run on a GPU cluster (Great Lakes)

[`madoc_d/docs/greatlakes.md`](madoc_d/docs/greatlakes.md) is a step-by-step guide: setup,
a quality gate that checks the cluster's replies against the Mac's, and the runs
(`scripts/greatlakes/job.sbatch`). The sample takes about 4 GPU-hours on one A40.

## 5. LLM-as-a-judge

`madoc_d/scripts/judge/` grades docstrings against the code with Claude (blinded, rubric of six
criteria, Message Batches). It needs an Anthropic API account and costs real money (about
$0.20 for 1,443 docstrings with Claude Haiku 5.5). See the module docstrings of `judge.py`,
`build_inputs.py` and `analyze.py`; the offline tests run with:

```bash
cd madoc_d && .venv-team/bin/python -m pytest -q scripts/judge
```

## Authors

*(team names and who built which part)*

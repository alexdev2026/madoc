# MADoc: Multi-Agent Documentation Generation

Alanna Qiu, Alexander Devine, Gautham Santhosh and Mythri Srinivasa (University of Michigan)

MADoc writes Google-style docstrings for every class, function and method of a Python repository
using small models that run locally. A worker model (Gemma 4 E4B) analyzes each file once, in
dependency order, and a writer model (Gemma 4 E2B) documents each component from its file and the
worker's records of the code it uses. An orchestrator schedules the work, with fixed rules
(MADoc-D) or a reasoning LLM, Qwen3.5 4B (MADoc-R).

## How to run it

### 1. Requirements

- A Mac with Apple Silicon and 48 GB of memory (our runs used an M4 Pro).
- [uv](https://docs.astral.sh/uv/getting-started/installation/) and `git`. uv installs Python 3.14
  and every package.
- [LM Studio](https://lmstudio.ai) 0.4.28 or later, with its MLX engine.

### 2. Install

```bash
git clone https://github.com/alexdev2026/madoc.git
cd madoc
scripts/setup.sh
```

This unpacks the data, builds the environments and runs the tests (about 5 minutes).
To check that everything is wired up before downloading the models, run `scripts/demo.sh`: it
runs the systems on 17 components with a mock model, so its docstrings are placeholder text.

### 3. Download and load the models

In LM Studio, download the MLX 4-bit versions of `google/gemma-4-e4b` and `qwen/qwen3.5-4b` from
its model catalogue. Download Gemma 4 E2B with:

```bash
uvx --from huggingface_hub hf download lmstudio-community/gemma-4-E2B-it-MLX-4bit --local-dir ~/.lmstudio/models/madoc/gemma-4-E2B-it-MLX-4bit
```

Then load all three at full context:

```bash
cd madoc_r
uv run python -m llm.models load
```

It should end with "All models are loaded with their full context." More detail is in section 3
of [`pipeline/README.md`](pipeline/README.md).

### 4. Generate the docstrings

From `madoc_r/`, start with a quick run on a small repository (itsdangerous):

```bash
uv run python -m experiments.run_madoc_agent --itsdangerous   # MADoc-R
uv run python -m experiments.run_madoc                        # MADoc-D
```

Then run each on the 300-component evaluation sample:

```bash
uv run python -m experiments.run_madoc_agent --sample   # MADoc-R, about 3.5 h
uv run python -m experiments.run_madoc --sample         # MADoc-D, about 3 h
```

Runs save as they go, so a stopped run continues where it left off. Runs already saved in the
database are not generated again, only scored.

### 5. Find the results

Each run stores its docstrings in `madoc_r/data/madoc.db` and writes them, with their scores, to
`madoc_r/data/results/<run>/docstrings.jsonl`. A summary report goes to `madoc_r/results/`.

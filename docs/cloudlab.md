# Running the team's agents on CloudLab

This guide runs Baseline 1, Baseline 2 and MADoc-D on a CloudLab GPU node. The
systems use the teammates' worker, writer and reducer (Gemma 4 E4B / E2B, Qwen3.5-4B),
served by LM Studio. Each run goes through itsdangerous_small, then itsdangerous,
then the teammates' 300-component sample. Their evaluation scores the results.

Everything has been rehearsed on a Mac against a mock LM Studio, including the
whole sample run, resuming, and scoring. What remains untested is the real
models on Linux. Steps 6 and 7 check that before any long run.

## Why the numbers will differ from the teammates' table

Their runs used MLX on an Apple M4 Pro. MLX exists only on macOS. On Linux, LM
Studio runs the same models as GGUF files through llama.cpp: a Q4_K_M
quantisation instead of MLX 4-bit, and different kernels. So **all three
systems are re-run on the node** and compared with each other there. On the
sample, their saved Mac runs appear as extra reference rows only.

## 0. What you need

- A CloudLab account in an approved project. Log in at <https://www.cloudlab.us>.
  If the portal says your membership is still pending, ask the project leader
  (the professor) to approve it.
- An SSH key: on the Mac, run `ls ~/.ssh/id_ed25519.pub`. If there is none, run
  `ssh-keygen -t ed25519`. In the portal, open your name (top right), then
  **Manage SSH Keys**, and paste the `.pub` file. Keys apply to experiments
  started *after* you add them.
- The archive built in step 1 (about 26 MB: both repositories, their database and the WordNet data their METEOR score needs).

## 1. On the Mac: build the archive

```bash
cd ~/Desktop/MaDoc/madoc-orchestrator
scripts/team/pack.sh "$HOME/Desktop/MaDoc/MADoc - Worker + Writer/MADoc_writer_worker_sample/MADoc"
# -> ~/madoc-cloudlab.tar.gz: this repo (committed state) + their repo (with data/madoc.db)
```

Only committed files of this repository are packed. Their folder is copied
unchanged.

## 2. Start an experiment with a GPU node

1. In the portal, go to **Experiments → Start Experiment**. Choose the profile
   **small-lan**. Set **Number of nodes** to 1, the **OS image** to Ubuntu 22.04
   (`UBUNTU22-64-STD`), and **Optional physical node type** to a GPU type. Leave
   the rest at the defaults.
2. Choosing the GPU type:
   - Open **Resource Availability** (the "Hardware" pages list each cluster's
     node types) and pick a type that has a free node now.
   - Good choices: a single GPU with **24 GB or more**, for example a V100S
     32 GB, A30 24 GB or A100. All three models stay loaded at once with long
     contexts, about 5 + 3 + 3 GB of weights plus their caches.
   - A 12–16 GB GPU can work with `GPU=0.x` offload and lower parallelism, but it
     will be slow.
   - GPU nodes are in demand. If none are free, use **Reservations** to book one
     for the dates you need. A full sample run should take hours, not days, but
     reserve a day to be safe.
3. Name the experiment, then **Finish**. Wait until the node is "ready" (a few
   minutes).
4. Experiments **expire** (the default is 16 hours). You can extend from the
   experiment page, and longer extensions need a short justification. **Copy
   results off the node before it expires: everything on it is deleted.**

The experiment page shows an SSH command such as `ssh USER@NODE.cluster.cloudlab.us`.

## 3. On the node: disk and files

The root disk is small. Make the node's extra disk available at `/mydata`:

```bash
ssh USER@NODE.cluster.cloudlab.us
sudo /usr/local/etc/emulab/mkextrafs.pl /mydata && sudo chown -R $USER /mydata
df -h /mydata
```

Then, from the Mac:

```bash
scp ~/madoc-cloudlab.tar.gz USER@NODE.cluster.cloudlab.us:/mydata/
```

Then, on the node:

```bash
mkdir -p /mydata/madoc && tar -C /mydata/madoc -xzf /mydata/madoc-cloudlab.tar.gz
sudo apt-get update && sudo apt-get install -y tmux git curl
tmux new -s madoc         # reattach later with: tmux attach -t madoc
```

Work inside tmux from now on, so a dropped SSH connection doesn't stop anything.

## 4. NVIDIA driver (only if `nvidia-smi` fails)

```bash
nvidia-smi || { sudo apt-get install -y ubuntu-drivers-common && sudo ubuntu-drivers install && sudo reboot; }
```

After the reboot, reconnect, run `tmux new -s madoc`, and check that `nvidia-smi`
shows the GPU.

## 5. One-time setup

```bash
cd /mydata/madoc/madoc-orchestrator
scripts/team/cloudlab_setup.sh
```

This script:

- checks the GPU and the free disk space;
- installs `uv` and LM Studio's headless server (`llmster` and the `lms` CLI).
  Its files go under `/mydata/madoc/lmstudio`;
- downloads the three models as GGUF Q4_K_M, about 10 GB in total;
- downloads each model's `tokenizer.json`. Their code counts tokens with it, and
  GGUF downloads don't include it;
- builds the workspace (`scripts/team/prepare.sh`): Python 3.14, this package,
  their locked environment, the dataset indexes, and the test suite.

If `lms get` asks which file to download, pick the **Q4_K_M** one.

If `lms runtime ls` doesn't show a CUDA llama.cpp runtime as active, run
`~/.lmstudio/bin/lms runtime select` and choose it.

If a model key isn't found, run `lms search gemma-4` (or `qwen3.5`) and rerun with
the right keys, for example `WORKER_KEY=... WRITER_KEY=... REDUCER_KEY=... scripts/team/cloudlab_setup.sh`.

## 6. Load the models and verify them

```bash
export MADOC_TEAM_MEMORY_GIB=1000   # see "Settings" below
scripts/team/load_models.sh
```

This loads the models under the identifiers their code expects: `gemma-4-e4b`
(131,072 tokens, 4 parallel), `gemma-4-e2b` (131,072, 4) and `qwen3.5-4b`
(262,144, 2). Then it runs two checks.

- **`madoc check`** runs their `check_models`: each model must be loaded, with
  its full context and with thinking switched off. It also checks the database
  and the tokenizers.
- **The probe** sends prompts of about 2k, 30k and 100k tokens to each model,
  then four 30k prompts at once. It checks that the server reports reading each
  prompt **whole**.

  Ollama silently cut prompts at 4,096 tokens. llama.cpp may split one context
  length across parallel slots, giving each slot 131k ÷ 4. Either would make a
  run look fine while the models saw only part of the input.

Don't start the long runs until both checks pass. If the probe reports
`TRUNCATED` under the parallel test, try these in order:

- reload with a context length of 4 × 131,072 for the worker and writer, if the
  GPU has room (`lms load --estimate-only` shows the memory needed);
- or set parallel to 1. Then set `max_concurrency` in `examples/team/*.toml`
  to match, and expect slower runs.

If the probe says `MISCOUNTED`, the tokenizer doesn't match the model. Check
that `MADOC_TEAM_TOKENIZERS` points at `/mydata/madoc/tokenizers`.

## 7. Run

Run each step after the one before it succeeds:

```bash
cd /mydata/madoc/madoc-orchestrator
export MADOC_TEAM_MEMORY_GIB=1000
scripts/team/run.sh itsdangerous_small            # 17 components: minutes; sanity check
scripts/team/score.sh itsdangerous_small
scripts/team/run.sh itsdangerous                  # 72 components
scripts/team/score.sh itsdangerous
nohup scripts/team/run.sh sample > work/logs/sample.log 2>&1 &   # 300 components, 5 repositories
tail -f work/logs/sample.log                      # Ctrl-C stops watching, not the run
scripts/team/score.sh sample
```

To run only some systems: `scripts/team/run.sh sample madoc_d`.

**Resuming.** Run the same `run.sh` command again. A run whose journal already
exists is resumed, and finished tasks are kept. If LM Studio died mid-run and
tasks failed because of it:

1. run `scripts/team/load_models.sh`;
2. run `RETRY_FAILED=1 scripts/team/run.sh sample`.

**Watching.** Use `nvidia-smi -l 5` to see GPU use, `ls work/logs/` for each
run's log, and `~/.lmstudio/bin/lms log stream` for the server.

## 8. Copy the results back (before the experiment expires)

```bash
# on the Mac
rsync -av USER@NODE.cluster.cloudlab.us:/mydata/madoc/madoc-orchestrator/work/{results,runs,logs} \
      ~/Desktop/MaDoc/cloudlab-results/
```

`work/results/<dataset>/comparison.md` holds:

- the run table: docstrings produced, worker tasks, LLM calls, input and output
  tokens, wall time, retries, context limits and failed tasks;
- their quality tables, in the format of their own comparison.

`work/runs/` holds the journals and the evaluation exports. These are needed
for any rescoring later.

## Settings and why

| Setting | Value | Why |
|---|---|---|
| Model identifiers, context, parallel | e4b 131k×4, e2b 131k×4, qwen 262k×2 | their `llm/models.py` PROFILES; `check_models` refuses anything else |
| Output tokens, temperature, seed | theirs (unchanged) | their code builds every request |
| `MADOC_TEAM_MEMORY_GIB` | 1000 on a GPU node, 22 on their Mac | their `MemoryBudget` models unified memory growing with prompt length. llama.cpp on a GPU reserves the cache at load time, so the budget would only throttle needlessly |
| `max_concurrency` | 4 (MADoc-D, Baseline 1), 1 (Baseline 2) | matches their runs (Baseline 2 ran sequentially) |
| Retries | 3 attempts, 10 s backoff, connection errors only | an unusable reply is final, as in their runs |
| `MADOC_TEAM_TOKENIZERS` | `/mydata/madoc/tokenizers` | GGUF downloads don't include `tokenizer.json` |

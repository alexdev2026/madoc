# Running the team's agents on Great Lakes (MLX 4-bit, one A40 GPU)

## What runs, and how it differs from the teammates' Mac

The writer's docstring format depends on the exact model build: on the 66-component
quality gate, the MLX 4-bit build gives 63-66 usable replies, GGUF 7 and Google's
full-precision weights on vLLM 9 (`docs/review_notes.md`). So Great Lakes runs **the
same MLX 4-bit files with LM Studio's own MLX engine** (`mlx_engine`, copied from LM
Studio on the Mac with its library versions), on mlx's CUDA backend:

| Role | Their Mac | Great Lakes |
|---|---|---|
| worker gemma-4-e4b | LM Studio, MLX 4-bit | `lmstudio-community/gemma-4-E4B-it-MLX-4bit`, LM Studio's engine on CUDA |
| writer gemma-4-e2b | LM Studio, MLX 4-bit | `lmstudio-community/gemma-4-E2B-it-MLX-4bit` (same file as the Mac's, sha256 checked) |
| reducer qwen3.5-4b | LM Studio, MLX 4-bit | not loaded (see below) |

Their code is unchanged. `madoc_agents.mlx_server` serves each model with LM Studio's
engine, rendering prompts as LM Studio does, with LM Studio's default repeat penalty 1.1
(LM Studio applies it although their client does not ask). `madoc_agents.lmstudio_gateway`
makes it look like LM Studio to their client. On the Mac this setup gives replies
byte-identical to LM Studio's. mlx needs glibc 2.35 and Great Lakes has 2.28, so the
engine runs in an Ubuntu 24.04 Apptainer container.

Deviations to report:
- **Apple GPU (Metal) vs NVIDIA GPU (CUDA).** Same weights and engine, but some kernels
  differ, so a few replies may differ in wording. The quality gate measures it.
- **No reducer.** Their writer only calls it for an input over 131,072 tokens,
  which never happened on their sample (largest: 22k). On one GPU it is left
  out. Such an input would fail and be counted, not silently shortened.

The earlier vLLM setup (`BACKEND=vllm`, bf16 weights) is still there but fails the gate.

## Step 1. Hugging Face access (in a web browser, once)

The Gemma 4 models are downloaded from Hugging Face (huggingface.co, a website,
not LM Studio). Gemma 4 is Apache 2.0 licensed and not gated, so there is no
licence to accept; a token only makes downloads more reliable.

1. Make an account at <https://huggingface.co/join>, or sign in.
2. Create a token:
   1. Open <https://huggingface.co/settings/tokens> and click **Create new token**.
   2. Choose **Read** as the token type and name it `madoc`.
   3. Click **Create token**, then copy it. It starts with `hf_`, and you need it
      in step 4.

## Step 2. Build the archives (Terminal on your Mac)

```bash
cd ~/Desktop/MaDoc/madoc-orchestrator
scripts/team/pack.sh "$HOME/Desktop/MaDoc/MADoc - Worker + Writer/MADoc_writer_worker_sample/MADoc" ~/madoc-greatlakes.tar.gz
scripts/greatlakes/pack_mlx_engine.sh ~/madoc-mlx-engine.tar.gz
```

The first is the code (committed files only). The second (about 4 MB) is LM Studio's
MLX engine from this Mac's LM Studio, with a list of its library versions.

## Step 3. Copy it to Great Lakes (Terminal on your Mac)

Off campus, connect to the UMich VPN first. Replace `UNIQNAME` with yours.
You'll be asked for your UMich password and a Duo approval.

```bash
scp ~/madoc-greatlakes.tar.gz ~/madoc-mlx-engine.tar.gz UNIQNAME@greatlakes-xfer.arc-ts.umich.edu:
```

To do it in a browser instead: at <https://greatlakes.arc-ts.umich.edu>, open
**Files → Home Directory** and click **Upload**.

## Step 4. Setup (on a Great Lakes login node, once, about 30–60 min)

Log in from Terminal on your Mac (VPN off campus; password and Duo):

```bash
ssh UNIQNAME@greatlakes.arc-ts.umich.edu
```

To log in from a browser instead: at <https://greatlakes.arc-ts.umich.edu>, open
**Clusters → Great Lakes Shell Access**.

Find your Slurm account and a scratch folder:

```bash
my_accounts
ls -d /scratch/*_root/*/$USER 2>/dev/null
```

`my_accounts` lists your account name(s), for example `eecs598f26_class`.
Use the one with GPU access. The `ls` shows your scratch folder, if your account
has one.

Then paste this block, with your account name and Hugging Face token filled in
on the first two lines:

```bash
export ACCOUNT=your_account_name
export HF_TOKEN=hf_your_token
SCRATCH=$(ls -d /scratch/*_root/*/$USER 2>/dev/null | head -1)
export MADOC_HOME=${SCRATCH:-$HOME}/madoc
mkdir -p $MADOC_HOME && tar -C $MADOC_HOME -xzf ~/madoc-greatlakes.tar.gz
echo "export ACCOUNT=$ACCOUNT MADOC_HOME=$MADOC_HOME" >> ~/.bashrc
bash $MADOC_HOME/madoc-orchestrator/scripts/greatlakes/setup.sh 2>&1 | tee ~/madoc-setup.log
```

The `.bashrc` line remembers `ACCOUNT` and `MADOC_HOME` for later logins. The
setup script:

1. installs `uv`;
2. builds the orchestrator's environment and their scoring environment, and runs
   the tests;
3. builds the indexes for itsdangerous, the sample and the full set;
4. installs vLLM;
5. downloads the two Gemma models (16 GB and 10 GB) and their tokenizers.

It ends with `Setup done.` If it stops with an error, send `~/madoc-setup.log`.

If there's no scratch folder, it uses your home folder. Home quotas are about
80 GB, which is enough, but check with `home-quota`.

Then the MLX part (also on the login node, about 15–30 min; re-running is safe):

```bash
bash $MADOC_HOME/madoc-orchestrator/scripts/greatlakes/setup_mlx.sh 2>&1 | tee ~/madoc-setup-mlx.log
```

It pulls an Ubuntu 24.04 container, builds Python 3.11 with LM Studio's engine and
library versions in `$MADOC_HOME/mlx-venv`, and downloads the two MLX models (about
4 GB and 6 GB), checking that the writer file is the one your Mac uses. It ends with
`MLX setup done.`; send `~/madoc-setup-mlx.log` either way.

## Step 4b. Quality gate first (one short GPU job, about 15–30 min)

The writer alone, on the 66 test components:

```bash
cd $MADOC_HOME/madoc-orchestrator
sbatch --account=$ACCOUNT --time=00:40:00 --export=ALL,MADOC_HOME=$MADOC_HOME,BACKEND=mlx,STAGE=gate scripts/greatlakes/job.sbatch
```

When it's done: `grep -E "^===|driver|device|matmul|PROBLEM|usable:" madoc-*.log | tail -20`.
It passes with `usable: ... here N/66` and N about 60 or more.

## Step 5. Verify (one GPU job, about 30–60 min), after the gate passes

```bash
cd $MADOC_HOME/madoc-orchestrator
sbatch --account=$ACCOUNT --export=ALL,MADOC_HOME=$MADOC_HOME,STAGE=verify scripts/greatlakes/job.sbatch
squeue --me
```

`sbatch` prints `Submitted batch job 12345678`. `squeue --me` shows the job: `PD` means
waiting, `R` running; it disappears when done. Then:

```bash
grep -E "^===|: OK|PROBLEM|usable:|^OK|^FAIL|^\| (Baseline|MADoc)" madoc-*.log
```

What to look for:

| Line | Good | Stop if |
|---|---|---|
| `madoc check` | `writer: OK`, `worker: OK` | a problem is listed |
| probe | every line starts `OK` | `TRUNCATED` or `FAIL` |
| quality gate | `usable: ... here N/66` with N near 63 (your Mac's MLX result) | N is far lower (GGUF got 7) |
| itsdangerous_small | three table rows, all finished | missing rows |

Send me those lines either way.

## Step 6. The real runs (one job at a time)

```bash
cd $MADOC_HOME/madoc-orchestrator
sbatch --account=$ACCOUNT --time=12:00:00 --export=ALL,MADOC_HOME=$MADOC_HOME,STAGE=run,DATASET=sample scripts/greatlakes/job.sbatch
```

When it's done (check with `squeue --me`), submit the full set:

```bash
sbatch --account=$ACCOUNT --time=24:00:00 --export=ALL,MADOC_HOME=$MADOC_HOME,STAGE=run,DATASET=full scripts/greatlakes/job.sbatch
```

- **Resuming.** If a job reaches its time limit, submit the same command again.
  Finished work is kept.
- **Watching.** `tail -f madoc-JOBID.log`; Ctrl+C stops watching, not the job.
- **Results.** `work/results/sample/comparison.md` and
  `work/results/full/comparison.md`. Copy them back to your Mac:

  ```bash
  scp -r UNIQNAME@greatlakes-xfer.arc-ts.umich.edu:'$MADOC_HOME/madoc-orchestrator/work/results' ~/Desktop/MaDoc/greatlakes-results
  ```

  If `$MADOC_HOME` doesn't expand in that command, use the full path. On Great
  Lakes, `echo $MADOC_HOME` shows it.

## The generated docstrings, for other evaluations (e.g. human grading)

They are in the results folder you copy back (`work/results/DATASET/`):
- `score.db`: a copy of their database with the Great Lakes runs added as run IDs
  `madoc_export:Baseline 1`, `madoc_export:Baseline 2`, `madoc_export:MADoc-D`
  (table `generated_docstrings`, as their own runs). Their Mac runs are in it too.
- Flat files, any tool (Terminal on your Mac, Python 3 only):

  ```bash
  cd ~/Desktop/MaDoc/madoc-orchestrator
  python3 scripts/team/export_docstrings.py PATH/TO/work/results/sample ~/Desktop/MaDoc/greatlakes-results/docstrings-sample
  ```

  `components.jsonl` has one line per component (code without docstrings, the original
  docstring as reference, each system's docstring or the reason it failed);
  `docstrings.csv` has the same, one row per component and system.

## Cost (one A40)

| Job | Rough wall time = GPU-hours |
|---|---|
| verify | 0.5–1 |
| sample | 1–3 |
| full set | 6–15 |

These are rough. After the verify job, `my_job_statistics JOBID` shows the
actual time; check it before submitting the long jobs.

## If something fails

- **"did not start" for a model.** The log shows the end of vLLM's own log.
  - "out of memory": resubmit with `WORKER_MEM=0.45,WRITER_MEM=0.35` added to
    `--export`.
  - "gemma4 not recognized": vLLM or transformers is too old; send me the log.
- **`thinks before replying` in the check.** The model ignored "thinking off".
  Send me the log.
- **The job waits in `PD` for a long time.** The A40s are busy. `squeue --me -o "%R"` shows why.

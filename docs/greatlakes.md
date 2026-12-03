# Running the team's agents on Great Lakes (vLLM on A40 GPUs)

## Why vLLM, and what changes

The teammates ran their models with MLX on a Mac. On Linux, LM Studio only
offers GGUF builds (llama.cpp). On the same Mac, the GGUF writer produced usable
docstrings for 7 of 66 test components, against 63 for MLX (see
`docs/review_notes.md`). So Great Lakes runs the same three models with **vLLM**,
from the original Hugging Face weights:

| Role | Model | Their Mac | Great Lakes |
|---|---|---|---|
| worker | gemma-4-e4b | MLX 4-bit | `google/gemma-4-E4B-it`, bf16, GPU 0 |
| writer | gemma-4-e2b | MLX 4-bit | `google/gemma-4-E2B-it`, bf16, GPU 1 |
| reducer | qwen3.5-4b | MLX 4-bit | `Qwen/Qwen3.5-4B`, bf16, GPU 1 |

Their code is unchanged. `madoc_agents.lmstudio_gateway` answers in LM Studio's
format on port 1234: it lists the loaded models, turns thinking off and maps
vLLM's context errors to LM Studio's. Context lengths and parallelism match
their profiles (131k/131k/262k; 4/4/2).

**The models are uncompressed (bf16) instead of 4-bit.** Record this as a
deviation. The verify stage measures whether it behaves like their MLX runs
before any long run.

## 1. On your Mac: build the archive

```bash
cd ~/Desktop/MaDoc/madoc-orchestrator
scripts/team/pack.sh "$HOME/Desktop/MaDoc/MADoc - Worker + Writer/MADoc_writer_worker_sample/MADoc"
scp ~/madoc-cloudlab.tar.gz UNIQNAME@greatlakes-xfer.arc-ts.umich.edu:
```

The archive holds both repositories and their database (26 MB).

## 2. Hugging Face access (once)

Gemma 4 is gated:

1. Sign in at huggingface.co and accept the licence on the
   `google/gemma-4-E4B-it` model page. The same licence covers E2B.
2. Create a **read** token under Settings → Access Tokens.

## 3. On a Great Lakes login node: setup (once, about 30–60 min)

```bash
ssh UNIQNAME@greatlakes.arc-ts.umich.edu
my_accounts                                     # your Slurm account name(s)
export MADOC_HOME=/scratch/ACCOUNT_root/ACCOUNT/$USER/madoc   # or another big folder you own
mkdir -p $MADOC_HOME && tar -C $MADOC_HOME -xzf ~/madoc-cloudlab.tar.gz
export HF_TOKEN=hf_...
bash $MADOC_HOME/madoc-orchestrator/scripts/greatlakes/setup.sh
```

The setup script:

- installs `uv`;
- builds the orchestrator environment and their scoring environment, and the
  indexes for itsdangerous, the 300-component sample and the full set (3,669
  components);
- installs vLLM in `$MADOC_HOME/vllm-venv`;
- downloads the three models (about 30 GB) and their tokenizers.

## 4. Verify (one short GPU job)

```bash
cd $MADOC_HOME/madoc-orchestrator
sbatch --account=ACCOUNT --export=ALL,MADOC_HOME=$MADOC_HOME,STAGE=verify scripts/greatlakes/job.sbatch
squeue --me                                     # wait for it to finish
less madoc-JOBID.log
```

Read these lines in the log:

- **`madoc check`**: all OK. The three models are loaded at full context, with
  thinking off.
- **The probe**: every line OK. Long prompts are read whole, also 4 at once.
- **The quality gate** (the 66 components): `usable ... here N/66`. Your Mac's
  MLX run got 63, GGUF got 7. A result near 63 means this setup behaves like
  theirs. A low result means **stop**: the numbers would not be comparable.
- **The itsdangerous_small run**: all three systems finish.

## 5. Run

```bash
sbatch --account=ACCOUNT --time=12:00:00 \
       --export=ALL,MADOC_HOME=$MADOC_HOME,STAGE=run,DATASET=sample scripts/greatlakes/job.sbatch
sbatch --account=ACCOUNT --time=24:00:00 \
       --export=ALL,MADOC_HOME=$MADOC_HOME,STAGE=run,DATASET=full scripts/greatlakes/job.sbatch
```

Submit the second job after the first one ends, since you can run one job at a time.

- **Resuming.** If a job reaches its time limit, submit the same command again.
  Finished tasks are kept.
- **Some systems only.** Add `SYSTEMS="madoc_d"` (or `"baseline_1 baseline_2"`)
  to `--export`.
- **Results.** `work/results/<dataset>/comparison.md`. For the sample, it
  includes their Mac runs as reference rows. Copy it back with
  `scp -r UNIQNAME@greatlakes-xfer.arc-ts.umich.edu:$MADOC_HOME/madoc-orchestrator/work/results .`

## Cost

Each job uses 2 A40 GPUs, so it's billed for 2 GPUs. Rough GPU time:

| Stage | Wall time | GPU-hours |
|---|---|---|
| verify | ~0.5–1 h | ~1–2 |
| sample | ~1–2 h | ~2–4 |
| full set | ~5–10 h | ~10–20 |

These are estimates; vLLM's prefix cache should make Baseline 2's repeated
dependency context cheap. Use `my_job_statistics JOBID` or the ARC portal to
see the actual cost after the verify job, before submitting the long ones.

## If something fails

- **A vLLM server did not start.** The job log shows the end of
  `work/logs/job-JOBID/vllm-NAME.log`. Out of memory on GPU 1: lower the
  reducer's memory fraction (`0.35` in `job.sbatch`) or its context.
  "model type gemma4 not recognized": transformers is too old; rerun setup.
- **`madoc check` says thinking is on.** The chat template ignored
  `enable_thinking=false`. Tell me what the log shows.

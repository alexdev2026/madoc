# Running the team's agents on Great Lakes (vLLM, one A40 GPU)

## What runs, and how it differs from the teammates' Mac

On Linux, LM Studio only offers GGUF builds of the models. On the same Mac, the
GGUF writer gave usable docstrings for 7 of 66 test components, against 63 for
MLX (see `docs/review_notes.md`). So Great Lakes serves the models with
**vLLM**, from Google's original weights, on **one A40 GPU (48 GB)**:

| Role | Their Mac | Great Lakes |
|---|---|---|
| worker gemma-4-e4b | MLX 4-bit | `google/gemma-4-E4B-it`, bf16, about 50% of the GPU |
| writer gemma-4-e2b | MLX 4-bit | `google/gemma-4-E2B-it`, bf16, about 40% of the GPU |
| reducer qwen3.5-4b | MLX 4-bit | not loaded (see below) |

Their code is unchanged. `madoc_agents.lmstudio_gateway` makes vLLM look like
LM Studio to it.

Deviations to report:
- **Uncompressed (bf16) models instead of 4-bit.** The verify job measures
  whether they behave like the Mac runs.
- **No reducer.** Their writer only calls it for an input over 131,072 tokens,
  which never happened on their sample (largest: 22k). On one GPU it is left
  out. Such an input would fail and be counted, not silently shortened.

## Step 1. Hugging Face access (in a web browser, once)

The Gemma 4 models are downloaded from Hugging Face. Google requires each
account to accept their licence first.

1. Make an account at <https://huggingface.co/join>, or sign in.
2. Open <https://huggingface.co/google/gemma-4-E4B-it>. Near the top of the page
   there is a box about the licence. Click the button to accept it ("Acknowledge
   license" or "Agree and access repository"). The box then says you have access.
3. Do the same at <https://huggingface.co/google/gemma-4-E2B-it>.
4. Create a token:
   1. Open <https://huggingface.co/settings/tokens> and click **Create new token**.
   2. Choose **Read** as the token type and name it `madoc`.
   3. Click **Create token**, then copy it. It starts with `hf_`, and you need it
      in step 4.

## Step 2. Build the archive (Terminal on your Mac)

```bash
cd ~/Desktop/MaDoc/madoc-orchestrator
scripts/team/pack.sh "$HOME/Desktop/MaDoc/MADoc - Worker + Writer/MADoc_writer_worker_sample/MADoc" ~/madoc-greatlakes.tar.gz
```

## Step 3. Copy it to Great Lakes (Terminal on your Mac)

Off campus, connect to the UMich VPN first. Replace `UNIQNAME` with yours.
You'll be asked for your UMich password and a Duo approval.

```bash
scp ~/madoc-greatlakes.tar.gz UNIQNAME@greatlakes-xfer.arc-ts.umich.edu:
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
5. downloads the two Gemma models (about 25 GB) and their tokenizers.

It ends with `Setup done.` If it stops with an error, send `~/madoc-setup.log`.

If there's no scratch folder, it uses your home folder. Home quotas are about
80 GB, which is enough, but check with `home-quota`.

## Step 5. Verify (one GPU job, about 30–60 min)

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

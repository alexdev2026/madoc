# Handoff: run the MLX 4-bit build of the team's models on Great Lakes

Written Dec 3, 2026, at the end of a long session. The next session starts here.

## Status (Dec 3, evening session)

- **Engine:** `src/madoc_agents/mlx_server.py` serves a model with LM Studio's own
  `mlx_engine` (tokenizer-rendered prompt, repeat penalty 1.1 as LM Studio). On the Mac it
  reproduces LM Studio byte for byte (see review_notes, "LM Studio's MLX engine reproduced").
  Use it, not `mlx_vlm.server` or `mlx_engine.server` (+278 tokens).
- **Linux:** `scripts/greatlakes/pack_mlx_engine.sh` (Mac) packs LM Studio's Python layer and
  pinned versions; `setup_mlx.sh` (login node) builds it in an Ubuntu 24.04 Apptainer
  container. Rehearsed in Docker (arm64, mlx CPU): installs, imports, renders, serves.
- **Job:** `job.sbatch` has `BACKEND=mlx` (default) and `STAGE=gate` (writer only). Rehearsed
  on the Mac with fake apptainer/nvidia-smi/MPS: 65/66 gate, 18/20 extra.
- **Gate passed on Great Lakes (job 212927, Dec 4 03:18-03:30 UTC, ~12 min):** driver
  595.71.05, mlx 0.32.4 on the A40 (sm_86), NVRTC 18/18 headers; writer **63/66** usable
  (= the Mac's LM Studio replay; 18/66 byte-identical, CUDA vs Metal kernels), extra 20:
  18/20 (= their Mac). Prompt tokens identical. Rejects: MGXEnv and
  BufferedChatCompletionContext (code instead of docstring), JupyterKernelClient (hit
  max_tokens). No errors in the server or gateway logs.
- **Worker's json_schema path checked on the Mac** with the real engine (E2B standing in, 4
  requests at once, the worker's own `RESPONSE_FORMAT`): 4/4 valid `FileArtifact`.
- **Verify job 215285 (Dec 4, ~16 min):** both models up together under MPS (11.2 GB);
  `madoc check` OK for both; probe: every prompt read whole up to 111k tokens, alone and 4
  at once; gate again 63/66 (19 identical), extra 18/20. itsdangerous_small: Baseline 1
  17/17, Baseline 2 16/17 (one code-instead-of-docstring), MADoc-D 17/17 **but its worker
  task failed**: the worker's engine died on the first JSON-schema token with
  `[metal_kernel] No Metal back-end` (mlx_vlm/structured.py applies llguidance's mask with
  a Metal-only kernel and no fallback; every other Metal kernel in the engine has one).
  The Mac test of the schema path could not catch it (Metal is there).
- **Fix:** `mlx_server.portable_json_mask()` replaces that mask with plain mlx operations
  when Metal is absent (`--portable-json-mask` forces it on a Mac). Checked: equal to the
  Metal kernel on 181 random cases (bf16/f16/f32, ragged vocab sizes); greedy JSON-schema
  replies byte-identical to the Metal kernel's; in the Linux stand-in (mlx CPU) the original
  kernel fails as on CUDA and the fallback completes a constrained reply. Pitfall met: an
  mlx array made at load time belongs to the main thread's stream ("There is no Stream(gpu,
  0) in current thread" in the engine's thread), so the constant is made per call.
  `scripts/greatlakes/schema_check.py` now sends one worker JSON-schema request in every
  non-gate job, right after `madoc check` (which sends none).
- **Verify job 218065 (Dec 4 05:00-05:16 UTC) passed:** worker JSON-schema check OK (valid
  FileArtifact; 86 s, the first request compiles kernels); probes all read whole; gate 63/66,
  extra 18/20; itsdangerous_small: Baseline 1 17/17, Baseline 2 16/17, MADoc-D 17/17 with
  its worker task succeeded first try; no errors in either engine's log.
- **Sample job 219518 (Dec 4 05:18-09:16 UTC, ~4 h):** usable docstrings Baseline 1 269/300
  (Mac 90.7%), Baseline 2 274/300 (Mac 91.3%; 18 context limits, no reducer), MADoc-D 291/300
  (Mac fixed order 97.3%). Every quality metric within ~0-4 points of their Mac/MLX run.
  Wall time: B1 3.5 min, B2 22 min, MADoc-D 199 min (388 worker tasks, 1.0M output tokens).
  Results: ~/Desktop/MaDoc/greatlakes-results/sample-219518/work/results/sample/.
- **MADoc-D gets MADoc-R's writer rule (Dec 4):** `TeamWriter(rerun_unusable=True)`, on in
  every madoc_d spec: an unusable reply is asked again with the records only, then the
  target only, with the earlier reply and their feedback message (their report, section
  4.6; their code for it was not available, so built from the report with their own
  functions). Applied to finished runs by resuming with RETRY_FAILED=1 (only failed
  writers are redone; attempt 1 repeats at temperature 0). Rehearsed on the Great Lakes
  sample journals with the mock: 9 requests, 9 fixed, exports 291 -> 300.
- **Next:** DATASET=full: ~3,670 targets (12x the sample), so roughly 35-50 GPU-hours;
  resumable, so several jobs back to back.

## Goal

Run the teammates' worker and writer agents (unchanged) on Great Lakes with the **same MLX
4-bit model files** they use in LM Studio, so the results are comparable to theirs. "Works"
means **the 66-component quality gate gives about 60+ of 66 usable** (see below). After that,
run `DATASET=sample` (the poster) and then `DATASET=full` (the report, due about 9 days
after the poster).

## Why: what was tried and what it showed

| Writer gemma-4-e2b build | Engine | Where | Usable of 66 (gate) |
|---|---|---|---|
| MLX 4-bit, their `madoc/` copy | LM Studio MLX | teammates' M4 Pro | 66 |
| MLX 4-bit, `lmstudio-community/gemma-4-E2B-it-MLX-4bit` | LM Studio MLX | user's Mac | 63 |
| GGUF Q4_K_M | LM Studio llama.cpp | user's Mac, and CloudLab | 7 |
| original bf16 `google/gemma-4-E2B-it` | vLLM 0.34 | Great Lakes A40 (job 204936) | 9 |

- **The prompts are identical on every engine.** The token counts match the teammates'
  records exactly (vLLM is +1, the BOS token).
- **Non-MLX builds answer in the wrong format.** They echo the component's source with the
  docstring inserted (`class X:` + `"""..."""` + body). Their `writer/response.py`
  `read_response` rejects that as "contains code", or as "did not finish: length" when the
  echo exceeds `max_tokens` 1024.
- **Only the MLX 4-bit build answers with a bare docstring.** Details are in
  `docs/review_notes.md`, in the two "Platform finding (Dec 3)" sections.

## The model files

| Role | Profile (`work/team/llm/models.py`) | Hugging Face repo to use | Notes |
|---|---|---|---|
| writer | `GEMMA_E2B`: identifier `gemma-4-e2b`, 131,072 ctx, parallel 4 | `lmstudio-community/gemma-4-E2B-it-MLX-4bit` (single `model.safetensors`, 4.34 GB, sha256 `54dfb6c99a9778a6…`) | Identical to the user's Mac file (63/66). The teammates use a `madoc/gemma-4-E2B-it-MLX-4bit` copy, "SHA-256 checked", source not recorded. **Ask the teammate for its sha256**: if it differs, it may explain 66 vs 63. The config mixes 4-bit affine (group 64) with 8-bit MLP layers. |
| worker | `GEMMA`: identifier `gemma-4-e4b`, 131,072 ctx, parallel 4 | `lmstudio-community/gemma-4-E4B-it-MLX-4bit` (2 safetensors shards) | The folder their profile names |
| reducer | `QWEN`: `qwen3.5-4b`, 262,144 ctx | `lmstudio-community/Qwen3.5-4B-MLX-4bit` | Not loaded on one GPU; see below |

`mlx-community/gemma-4-e2b-it-4bit` is a **different** build (3.55 GB, another hash). Don't use it.

The repos are not gated. The user's `HF_TOKEN` works but is optional.

## The plan

### 1. Feasibility, on a login node (no GPU cost)

MLX's CUDA backend (`pip install "mlx[cuda12]"`, or `[cuda13]`) needs:

- glibc ≥ 2.35. **Great Lakes has 2.28**, so it has to run in a container.
- NVIDIA SM ≥ 7.5. The A40 is SM 8.6, so that's fine.
- Driver ≥ 550.54 for CUDA 12, or ≥ 580 for CUDA 13. **The Great Lakes driver version is
  not known yet**: print `nvidia-smi` in the first GPU job.

Steps:

- Check `which apptainer singularity` and `module avail apptainer singularity`. Great Lakes
  supports Apptainer/Singularity.
- Build or pull a `.sif` under `$MADOC_HOME`, for example `docker://ubuntu:24.04` or
  `docker://nvidia/cuda:12.x-runtime-ubuntu24.04`, then pip-install `mlx[cuda12]`,
  `mlx-lm`, `mlx-vlm` (Gemma 4 is multimodal; Google's MLX guide serves it with
  `mlx_vlm.server`) and `huggingface_hub` into a venv on the bind-mounted `$MADOC_HOME`.
  Pulling docker images needs no root; `apptainer build` from a definition file may need
  `--fakeroot`.
- Check what LM Studio itself runs. Its MLX engine is open source
  (`lmstudio-ai/mlx-engine`) and wraps mlx-lm and mlx-vlm. Matching its library versions and
  its Gemma 4 loading path makes it most likely to reproduce the Mac behaviour.
- Download the two lmstudio-community repos into `$MADOC_HOME/hf` with the Python
  `huggingface_hub.snapshot_download`, **not** the `hf` command (see "Lessons").

### 2. First GPU job: the writer only, then the gate

Keep it short (`--time=00:30:00`). The job:

1. prints `nvidia-smi`;
2. starts the MLX server for `gemma-4-e2b` inside the container (`apptainer exec --nv`);
3. sends one request;
4. runs the gate:

```bash
.venv-team/bin/python scripts/team/compare_with_mac.py --ids scripts/greatlakes/gate_components.txt --out gate.jsonl
```

The gate only calls the writer, so the worker isn't needed yet. It talks to their client
through `MADOC_TEAM_BASE_URL`, the gateway's address.

What the server has to provide for their client (`work/team/llm/client.py`), which is the
gateway's job where the server falls short:

- **The model list:** `GET /api/v0/models` with `state: "loaded"` and
  `loaded_context_length == 131072`. Their `check_models` needs this.
  `src/madoc_agents/lmstudio_gateway.py` already emulates it from the backend's
  `/v1/models`.
- **Request settings:** `/chat/completions` with temperature 0, seed 0, `max_tokens` 1024,
  `usage.prompt_tokens` / `completion_tokens`, and `finish_reason` `stop`/`length`.
- **Thinking off:** their client sends `reasoning_effort: "none"`. The gateway turns it into
  `chat_template_kwargs.enable_thinking=false`, which is vLLM's form. Check how the MLX
  server takes it: it may need the kwarg passed to `apply_chat_template` differently. The
  probe "Reply with the word OK" in `check_models` fails if any reasoning comes back.
- **Context errors:** a prompt over the context must fail with text containing "greater than
  the context length". The gateway maps vLLM's wording to this; MLX servers may not reject
  at all, so check that.
- **Several requests at once:** parallel 4. Check whether the MLX server batches or
  serialises. Serial is slower but correct.

### 3. The worker

The worker sends `response_format: {"type": "json_schema", ...}` (schema `file_artifact`).
Check whether the MLX server supports it. If it doesn't:

- add schema-constrained decoding (for example outlines or a logits processor);
- or keep the worker on vLLM bf16 (it starts and works: job 204936; its JSON is constrained
  anyway). Record that as a deviation, and check the worker artifacts against the teammates'
  run `madoc_workers_gemma-4-e4b_sample` in `work/team.db`.

Two processes on one GPU need **MPS**. The GPUs are `Exclusive_Process`, and
`job.sbatch` already starts MPS and that works (job 204936). MLX's CUDA memory behaviour
with a second process is untested.

### 4. Plug into `scripts/greatlakes/job.sbatch`

Add a switch, for example `BACKEND=mlx|vllm`, that starts the MLX server(s) instead of
`serve()`. Keep:

- the gateway, `madoc check` and the probe;
- the gate, the 20 extra components and the itsdangerous_small run (`STAGE=verify`);
- `STAGE=run` (resumable: resubmit the same command).

Then `STAGE=verify`, then `STAGE=run,DATASET=sample`, then `DATASET=full` with a longer
`--time`.

## How the user works (important)

- **The user runs every Great Lakes command and pastes the output.** Don't SSH to cluster
  nodes from the session: an earlier attempt was denied. Give **paste-ready** commands with
  exact steps, and say where each runs: the user's Mac Terminal, or a Great Lakes login node.
- **Getting code to Great Lakes:**
  1. Commit, then run
     `scripts/team/pack.sh "$HOME/Desktop/MaDoc/MADoc - Worker + Writer/MADoc_writer_worker_sample/MADoc" ~/madoc-greatlakes.tar.gz`.
     It packs committed files only and refuses with uncommitted changes.
  2. The user runs `scp ~/madoc-greatlakes.tar.gz alexdev@greatlakes-xfer.arc-ts.umich.edu:`.
  3. On Great Lakes: `source ~/.bashrc; tar -C $MADOC_HOME -xzf ~/madoc-greatlakes.tar.gz`.
     Built environments and downloads survive re-unpacking.
- **Getting results back:**

  On Great Lakes:

  ```bash
  cd $MADOC_HOME/madoc-orchestrator
  J=$(ls -t madoc-*.log | head -1 | sed 's/madoc-\(.*\)\.log/\1/')
  tar -czf ~/verify-$J.tar.gz madoc-$J.log work/logs/job-$J work/results/itsdangerous_small
  ```

  On the Mac:

  ```bash
  cd ~/Desktop/MaDoc/greatlakes-results
  scp 'alexdev@greatlakes-xfer.arc-ts.umich.edu:verify-*.tar.gz' .
  for f in verify-*.tar.gz; do mkdir -p "${f%.tar.gz}" && tar -xzf "$f" -C "${f%.tar.gz}"; done
  ```

  Then read `~/Desktop/MaDoc/greatlakes-results/verify-<job>/`. Earlier jobs are there:
  195587, 202628 and 204936.
- **Job submission:**
  `sbatch --account=$ACCOUNT --export=ALL,MADOC_HOME=$MADOC_HOME,STAGE=verify scripts/greatlakes/job.sbatch`.
  `ACCOUNT` and `MADOC_HOME` are in the user's `~/.bashrc`.

## Great Lakes facts (verified)

- **Account and folder:** account `cse592f26_class`. `MADOC_HOME` is
  `/scratch/cse592f26_class_root/cse592f26_class/alexdev/madoc`, which is the same place as
  `/gpfs/accounts/...`.
- **Budget:** about 320 GPU-hours and about $52 left on this account. It belongs to another
  class; the user says the resources are guaranteed. Jobs so far used about 1.5 GPU-hours.
- **Limits:** **one GPU at a time**, partition `spgpu`, A40 with 46 GB, compute mode
  `Exclusive_Process`. 349 GB RAM on the node.
- **Software:**
  - RHEL 8, glibc 2.28.
  - uv is in `~/.local/bin`.
  - The system `/usr/bin/python3.12` has **no Python.h**. Triton (vLLM) needs it, so use uv's
    managed Python (`UV_PYTHON_PREFERENCE=only-managed`).
  - vLLM 0.34.0 is in `$MADOC_HOME/vllm-venv`. The bf16 Gemma models are in `$MADOC_HOME/hf`;
    jobs set `HF_HUB_OFFLINE=1`.
- **What already works:** setup (`scripts/greatlakes/setup.sh`), MPS, the gateway, `madoc
  check`, and the probe (prompts up to 111k tokens read whole, 4 at once). In job 204936,
  vLLM's worker had 2.64 GiB of KV cache (158k tokens) at `--gpu-memory-utilization 0.5`.

## Lessons from this session (avoid repeating)

- **`set -euo pipefail` with `cmd | head -1`** can abort a script (SIGPIPE). Add `|| true`.
- **The `hf` command:** newer versions read a second `--exclude` value as a file name and
  print decorated output. Use the `huggingface_hub` Python API.
- **Copying from the HF cache:** files there may be read-only. Unlink the target, then use
  `shutil.copyfile`.
- **Gemma 4 is multimodal.** In vLLM, set `--limit-mm-per-prompt` image, audio **and video**
  to 0.
- **Test locally before each upload.** `job.sbatch` was rehearsed with a fake `vllm`
  (`python -m madoc_agents.team_mock --port P --model NAME`) and a fake `nvidia-smi`; see
  the commits on `scripts/greatlakes/`. A job that fails should fail fast: `wait_up` stops
  when the server process exits.
- **Archives:** macOS `tar` adds xattrs that Linux warns about. `pack.sh` uses
  `COPYFILE_DISABLE=1 --no-xattrs`.
- **Time estimates:** earlier estimates were too pessimistic. Give ranges and check after
  the first job.

- **Great Lakes' `/usr/local/bin/singularity` is a stub** that prints "Singularity is now only
  available via the modules system" and exits 0. Never trust PATH or exit codes for it:
  `scripts/greatlakes/container.sh` loads the module and checks for a version and a real
  `exec echo`. (The first setup_mlx.sh run on Dec 3 did nothing and still said "done".)

- **The Ubuntu container has no CA certificates**: Python HTTPS inside it fails with
  "unable to get local issuer certificate". setup_mlx.sh sets `SSL_CERT_FILE` to certifi's
  bundle from the venv (hf_xet honours it too). Login nodes also have no NVIDIA driver, so
  mlx's CUDA build cannot even be imported there; the GPU job checks it.

- **mlx's CUDA wheel needs the CUDA toolkit headers at run time** (it compiles kernels with
  NVRTC; it bundles CCCL/CuTe/CUTLASS only). Job 212175: driver 595.71.05, mlx on the A40
  fine, first generation failed "Can not find locations of CUDA headers". Fixed with
  `nvidia-cuda-runtime-cu12==12.9.79` and `CUDA_HOME` at it; `scripts/greatlakes/nvrtc_check.py`
  compiles mlx's kernel headers without a GPU (setup and job). Fallback if a kernel still
  misses a header: container `docker://nvidia/cuda:12.9.1-devel-ubuntu24.04` (5.2 GB).

## Constraints still in force

- **Teammates' setup:** treat the teammates' worker and writer code as ground truth, and
  don't modify their delivered folder. Work on `work/team` (a symlink) and the DB copy
  `work/team.db`.
- **Dependencies:** the orchestrator stays standard-library only; team dependencies go in
  the optional `[team]` extra. Never regenerate `tests/fixtures/golden/itsdangerous_plan.json`.
- **The user's Mac:**
  - Don't install software or download models on it without asking.
  - Leave Ollama alone (PID 1021).
  - LM Studio's server is on port **1235**. `gemma-4-e2b-gguf` may still be loaded there.
- **Privacy:** never send the user's email or personal details to external services.
- **Commits:** commit in green steps (`.venv-team/bin/python -m pytest -q`: 291 pass, and
  `.venv/bin/python -m pytest -q`). End messages with
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Key files

- `scripts/greatlakes/setup.sh` (login node), `job.sbatch` (GPU job),
  `gate_components.txt` (the 66 components)
- `src/madoc_agents/lmstudio_gateway.py` and `tests/test_lmstudio_gateway.py`
- `scripts/team/compare_with_mac.py` (the gate: replays the teammates' recorded writer
  requests and compares)
- `scripts/team/run.sh` / `score.sh`
- `src/madoc_agents/team_probe.py`, `team_mock.py`
- `docs/greatlakes.md` (the user-facing guide; update it for MLX), `docs/review_notes.md`

## Open items besides this

- Ask the teammate:
  - the sha256 and source of their `madoc/gemma-4-E2B-it-MLX-4bit` writer files;
  - whether their M4 Pro could run the sample or full set (the fallback if MLX on CUDA
    fails).
- CloudLab experiment (`clnode126.clemson.cloudlab.us`, GGUF results; Baseline 1 69%): copy
  anything wanted back, then terminate it. Its results aren't comparable.
- The final report for the user: what plugged in, adapters, settings, results against the
  teammates' runs, findings (including this format dependence on the MLX build), and
  questions for the teammates.

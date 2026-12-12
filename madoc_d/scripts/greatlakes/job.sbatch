#!/bin/bash
# One Great Lakes GPU job: start the models (worker + writer on ONE A40) behind the LM Studio-
# compatible gateway, then check, verify or run. Submit from madoc-orchestrator/:
#
#   sbatch --account=ACCOUNT --time=00:40:00 --export=ALL,MADOC_HOME=$MADOC_HOME,STAGE=gate scripts/greatlakes/job.sbatch
#   sbatch --account=ACCOUNT --export=ALL,MADOC_HOME=$MADOC_HOME,STAGE=verify scripts/greatlakes/job.sbatch
#   sbatch --account=ACCOUNT --time=12:00:00 \
#          --export=ALL,MADOC_HOME=$MADOC_HOME,STAGE=run,DATASET=full scripts/greatlakes/job.sbatch
#
# BACKEND=mlx   (default) LM Studio's MLX engine on mlx's CUDA backend, MLX 4-bit models as
#               on the teammates' Macs (scripts/greatlakes/setup_mlx.sh), in a container.
# BACKEND=vllm  vLLM with Google's bf16 models (setup.sh). Fails the gate (9/66).
# STAGE=gate    the writer only: GPU and MLX checks, one request, then the quality gate
#               and the 20 more components. Short; run it first.          (~15-30 min)
# STAGE=verify  model checks, then the quality gate: the 66 components that failed
#               with GGUF are replayed and compared with their Mac/MLX replies, then
#               itsdangerous_small runs for all three systems.        (~30-60 min)
# STAGE=run     scripts/team/run.sh $DATASET $SYSTEMS, then scoring. Resumable:
#               if the time limit ends the job, submit the same command again.
# DATASET: itsdangerous_small | itsdangerous | sample | full    SYSTEMS: default all three; several are
# separated by colons (sbatch --export splits on commas and spaces are awkward):
#   --export=ALL,MADOC_HOME=$MADOC_HOME,STAGE=run,DATASET=sample,SYSTEMS=baseline_1:madoc_d
# RETRY_FAILED=1: resumed runs give failed tasks new attempts. FRESH=1 (with SYSTEMS=madoc_d):
# MADoc-D from scratch, its earlier run moved to work/archive/ first.
#
# One A40 (48 GB): worker gemma-4-e4b (131,072 tokens, 4 at once, ~50% of the memory) and
# writer gemma-4-e2b (131,072 tokens, 4 at once, ~40%). The reducer (qwen3.5-4b) is not
# loaded: their writer only calls it for an input over 131,072 tokens, which never happened
# on their sample (largest: 22k). Such an input would fail and be recorded, not reduced.
# Override the memory split with WORKER_MEM / WRITER_MEM in --export if vLLM runs out.
#SBATCH --job-name=madoc
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=madoc-%j.log

set -uo pipefail
: "${MADOC_HOME:?pass MADOC_HOME with --export}"
STAGE="${STAGE:-verify}"
BACKEND="${BACKEND:-mlx}"
REPO="$MADOC_HOME/madoc-orchestrator"
VLLM="$MADOC_HOME/vllm-venv/bin/vllm"
SIF="$MADOC_HOME/mlx-ubuntu24.sif"
MLXPY="$MADOC_HOME/mlx-venv/bin/python"
SERVER=$([ "$BACKEND" = mlx ] && echo mlx || echo vllm)   # server log name: $LOGS/$SERVER-<model>.log
export HF_HOME="$MADOC_HOME/hf" HF_HUB_OFFLINE=1          # models were downloaded by setup.sh
export PATH="$HOME/.local/bin:$PATH"
export MADOC_HOME MADOC_TEAM_BASE_URL="http://127.0.0.1:1234/v1"
export MADOC_TEAM_TOKENIZERS="$MADOC_HOME/tokenizers"
export MADOC_TEAM_MEMORY_GIB=1000                        # their Mac memory budget; the servers limit to 4 at once
export MADOC_TEAM_NO_REDUCER=1                           # see above
LOGS="$REPO/work/logs/job-${SLURM_JOB_ID:-local}"
mkdir -p "$LOGS"
cd "$REPO"
echo "job ${SLURM_JOB_ID:-local} on $(hostname), stage $STAGE, backend $BACKEND, $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv

PIDS=()
MPS=""
cleanup() {
  [ ${#PIDS[@]} -gt 0 ] && kill "${PIDS[@]}" 2>/dev/null; wait 2>/dev/null
  [ -n "$MPS" ] && echo quit | nvidia-cuda-mps-control 2>/dev/null; rm -rf "$MPS"
}
trap cleanup EXIT

# Great Lakes GPUs allow one process each ("CUDA-capable device(s) is/are busy or
# unavailable" for the second; job 202628). vLLM runs one model per process, so the
# worker and writer share the GPU through NVIDIA MPS, which exists for exactly this.
echo "GPU compute mode: $(nvidia-smi --query-gpu=compute_mode --format=csv,noheader 2>/dev/null)"
if command -v nvidia-cuda-mps-control >/dev/null; then
  MPS="/tmp/madoc-mps-${SLURM_JOB_ID:-$$}"
  export CUDA_MPS_PIPE_DIRECTORY="$MPS/pipe" CUDA_MPS_LOG_DIRECTORY="$MPS/log"
  mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
  if nvidia-cuda-mps-control -d; then
    echo "MPS started: both models can use the GPU"
  else
    echo "MPS did not start; see $CUDA_MPS_LOG_DIRECTORY"; cat "$CUDA_MPS_LOG_DIRECTORY"/* 2>/dev/null; exit 1
  fi
else
  echo "nvidia-cuda-mps-control not found: two models cannot share this GPU"; exit 1
fi

serve() {  # GPU PORT MODEL NAME CONTEXT PARALLEL MEMORY_FRACTION
  CUDA_VISIBLE_DEVICES=$1 "$VLLM" serve "$3" --served-model-name "$4" --port "$2" --host 127.0.0.1 \
      --max-model-len "$5" --max-num-seqs "$6" --gpu-memory-utilization "$7" --seed 0 \
      --limit-mm-per-prompt '{"image": 0, "audio": 0, "video": 0}' > "$LOGS/vllm-$4.log" 2>&1 &
  PIDS+=($!)
}
# LM Studio's MLX engine (madoc_agents.mlx_server) inside the Ubuntu container, on the GPU.
# Repeat penalty 1.1 is LM Studio's default, which it applies although their client does not
# ask for it: with it, replies are byte-identical to LM Studio's (docs/review_notes.md).
# shellcheck source=container.sh
. "$REPO/scripts/greatlakes/container.sh"   # sets APPT; skips the cluster's do-nothing singularity stub
APPT=""; [ "$BACKEND" = mlx ] && { find_container_tool || true; }
# CUDA_HOME: the CUDA headers mlx compiles its kernels with (nvidia-cuda-runtime-cu12, setup_mlx.sh).
MLX=("$APPT" exec --nv --bind "$MADOC_HOME" "$SIF" env HF_HOME="$MADOC_HOME/hf" HF_HUB_OFFLINE=1
     CUDA_HOME="$MADOC_HOME/mlx-venv/lib/python3.11/site-packages/nvidia/cuda_runtime"
     PYTHONPATH="$REPO/src" "$MLXPY")
mlx() { "${MLX[@]}" "$@"; }
mlx_serve() {  # PORT HF_REPO NAME CONTEXT PARALLEL
  local dir
  dir=$(mlx -c "from huggingface_hub import snapshot_download as s; print(s('$2'))") \
    || { echo "  $2 is not downloaded (run setup_mlx.sh)"; exit 1; }
  # Not through the mlx function: $! must be the container process itself, so cleanup stops it.
  "${MLX[@]}" -m madoc_agents.mlx_server --model "$dir" --served-model-name "$3" --port "$1" \
      --context-length "$4" --parallel "$5" --seed 0 --repeat-penalty 1.1 > "$LOGS/$SERVER-$3.log" 2>&1 &
  PIDS+=($!)
}
wait_up() {  # PORT NAME   (the server started last)
  local pid="${PIDS[${#PIDS[@]}-1]}"
  for _ in $(seq 1 180); do
    curl -sf "http://127.0.0.1:$1/v1/models" >/dev/null && { echo "  $2 is up"; return 0; }
    kill -0 "$pid" 2>/dev/null || break   # it exited: no point waiting
    sleep 10
  done
  echo "  $2 did not start; see $LOGS/$SERVER-$2.log"; tail -30 "$LOGS/$SERVER-$2.log"; exit 1
}

GATEWAY=()
if [ "$BACKEND" = mlx ]; then
  [ -n "$APPT" ] || { echo "PROBLEM: no working apptainer/singularity (module load apptainer/singularity failed)"; exit 1; }
  echo "container tool: $APPT ($("$APPT" --version 2>&1 | head -1))"
  container_runs "$SIF" || { echo "PROBLEM: the container $SIF does not run; run scripts/greatlakes/setup_mlx.sh"; exit 1; }
  [ -x "$MLXPY" ] || { echo "PROBLEM: MLX environment missing: run scripts/greatlakes/setup_mlx.sh"; exit 1; }
  echo "=== MLX on the GPU (driver above; mlx's CUDA 12 build needs a recent one)"
  mlx - <<'PY' 2>&1 | grep -vi "warn" || true
import mlx.core as mx, importlib.metadata as md
print("  mlx", md.version("mlx"), "device", mx.default_device(), {k: v for k, v in mx.device_info().items()
      if k in ("device_name", "architecture", "memory_size")})
a = mx.random.normal((2048, 2048)); print("  matmul ok:", float((a @ a).sum()) == float((a @ a).sum()))
import mlx_engine  # noqa: F401
print("  mlx_engine imports")
PY
  # The check's output is shown above; it must have reached the end.
  mlx -c "import mlx.core as mx, mlx_engine; assert mx.default_device().type == mx.gpu" >/dev/null 2>&1 \
    || { echo "PROBLEM: mlx cannot use the GPU (see the error above)"; exit 1; }
  mlx scripts/greatlakes/nvrtc_check.py || { echo "PROBLEM: mlx cannot compile its GPU kernels; run setup_mlx.sh again"; exit 1; }
  echo "=== starting the MLX engine (LM Studio's mlx_engine; MLX 4-bit models)"
  if [ "$STAGE" != gate ]; then
    mlx_serve 8001 lmstudio-community/gemma-4-E4B-it-MLX-4bit gemma-4-e4b 131072 4
    wait_up 8001 gemma-4-e4b
    GATEWAY+=(--model "gemma-4-e4b=http://127.0.0.1:8001/v1@131072,arch=gemma4,quant=mlx-4bit,engine=mlx")
  fi
  mlx_serve 8002 lmstudio-community/gemma-4-E2B-it-MLX-4bit gemma-4-e2b 131072 4
  wait_up 8002 gemma-4-e2b
  GATEWAY+=(--model "gemma-4-e2b=http://127.0.0.1:8002/v1@131072,arch=gemma4,quant=mlx-4bit,engine=mlx")
else
  echo "=== starting vLLM (one GPU: the writer starts after the worker has taken its memory)"
  if [ "$STAGE" != gate ]; then
    serve 0 8001 google/gemma-4-E4B-it gemma-4-e4b 131072 4 "${WORKER_MEM:-0.50}"
    wait_up 8001 gemma-4-e4b
    GATEWAY+=(--model "gemma-4-e4b=http://127.0.0.1:8001/v1@131072,arch=gemma4")
  fi
  serve 0 8002 google/gemma-4-E2B-it gemma-4-e2b 131072 4 "${WRITER_MEM:-0.40}"
  wait_up 8002 gemma-4-e2b
  GATEWAY+=(--model "gemma-4-e2b=http://127.0.0.1:8002/v1@131072,arch=gemma4")
fi
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv

echo "=== gateway"
.venv-team/bin/python -m madoc_agents.lmstudio_gateway --port 1234 "${GATEWAY[@]}" > "$LOGS/gateway.log" 2>&1 &
PIDS+=($!)
sleep 3

gate() {
  echo "=== quality gate: the 66 components GGUF got wrong (their Mac/MLX: 66/66; your Mac MLX: 63/66; GGUF: 7/66; vLLM bf16: 9/66)"
  .venv-team/bin/python scripts/team/compare_with_mac.py --ids scripts/greatlakes/gate_components.txt \
      --out "$LOGS/gate.jsonl" | tee "$LOGS/gate.txt"
  echo "=== 20 more (code2flow, MemGPT; their Mac: 18/20)"
  .venv-team/bin/python scripts/team/compare_with_mac.py --out "$LOGS/gate20.jsonl" | tail -1
}

if [ "$STAGE" = gate ]; then
  echo "=== one request (thinking off, as their check asks)"
  curl -s --max-time 600 http://127.0.0.1:1234/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model":"gemma-4-e2b","messages":[{"role":"user","content":"Reply with the word OK"}],"temperature":0,"seed":0,"max_tokens":20,"reasoning_effort":"none"}'
  echo
  gate
  echo "=== gate done $(date -u +%FT%TZ). Gate summary:"; tail -1 "$LOGS/gate.txt"
  exit 0
fi

echo "=== madoc check (their check_models: loaded, full context, thinking off)"
.venv-team/bin/madoc check examples/team/itsdangerous_small_madoc_d.toml || exit 1
echo "=== worker JSON-schema reply (their check sends none)"
.venv-team/bin/python scripts/greatlakes/schema_check.py \
  || { echo "PROBLEM: the worker cannot give JSON-schema replies; see $LOGS/$SERVER-gemma-4-e4b.log"; exit 1; }

if [ "$STAGE" = verify ]; then
  echo "=== probe: long prompts read whole, alone and 4 at once"
  .venv-team/bin/python -m madoc_agents.team_probe --team-repo work/team --database work/team.db \
      --roles worker writer --tokens 2000 30000 100000 --parallel 4
  gate
  echo "=== itsdangerous_small, all three systems"
  rm -rf work/runs/itsdangerous_small
  scripts/team/run.sh itsdangerous_small && scripts/team/score.sh itsdangerous_small | sed -n '/## Runs/,/## All three/p'
  echo "=== verify done $(date -u +%FT%TZ). Gate summary:"; tail -1 "$LOGS/gate.txt"
else
  DATASET="${DATASET:?STAGE=run needs DATASET}"
  if [ "${FRESH:-0}" = 1 ]; then
    # MADoc-D from scratch: move its earlier journals, worker records, call logs and exports,
    # and the scored results, into work/archive/ (nothing is deleted); baselines are kept.
    case "$DATASET" in sample|full) ;; *) echo "PROBLEM: FRESH=1 is for DATASET=sample or full"; exit 1;; esac
    [ "${SYSTEMS:-}" = madoc_d ] || { echo "PROBLEM: FRESH=1 needs SYSTEMS=madoc_d"; exit 1; }
    ARCH="work/archive/${DATASET}-madoc_d-before-job-${SLURM_JOB_ID:-local}"
    echo "=== FRESH=1: moving MADoc-D's earlier $DATASET run to $ARCH"
    mkdir -p "$ARCH"
    [ -d "work/results/$DATASET" ] && cp -R "work/results/$DATASET" "$ARCH/results"
    for d in work/runs/"$DATASET"/*/; do
      r=$(basename "$d"); mkdir -p "$ARCH/runs/$r/calls" "$ARCH/runs/$r/exports"
      for f in "$d"madoc_d.sqlite* "$d"artifacts.sqlite*; do [ -e "$f" ] && mv "$f" "$ARCH/runs/$r/"; done
      [ -e "${d}calls/madoc_d.jsonl" ] && mv "${d}calls/madoc_d.jsonl" "$ARCH/runs/$r/calls/"
      for e in "$d"exports/*-madoc_d; do [ -e "$e" ] && mv "$e" "$ARCH/runs/$r/exports/"; done
    done
    find "$ARCH" -type f | sed "s|^$ARCH/|  moved: |" | head -40
  fi
  # shellcheck disable=SC2086
  SYSTEMS="${SYSTEMS:-}"
  scripts/team/run.sh "$DATASET" ${SYSTEMS//:/ }
  scripts/team/score.sh "$DATASET" || true
  echo "=== run stage done $(date -u +%FT%TZ)"
fi

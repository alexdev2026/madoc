#!/bin/bash
# One Great Lakes GPU job: start vLLM (worker + writer on ONE A40) behind the LM Studio-
# compatible gateway, then verify or run. Submit from madoc-orchestrator/:
#
#   sbatch --account=ACCOUNT --export=ALL,MADOC_HOME=$MADOC_HOME,STAGE=verify scripts/greatlakes/job.sbatch
#   sbatch --account=ACCOUNT --time=12:00:00 \
#          --export=ALL,MADOC_HOME=$MADOC_HOME,STAGE=run,DATASET=full scripts/greatlakes/job.sbatch
#
# STAGE=verify  model checks, then the quality gate: the 66 components that failed
#               with GGUF are replayed and compared with their Mac/MLX replies, then
#               itsdangerous_small runs for all three systems.        (~30-60 min)
# STAGE=run     scripts/team/run.sh $DATASET $SYSTEMS, then scoring. Resumable:
#               if the time limit ends the job, submit the same command again.
# DATASET: itsdangerous_small | itsdangerous | sample | full    SYSTEMS: default all three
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
REPO="$MADOC_HOME/madoc-orchestrator"
VLLM="$MADOC_HOME/vllm-venv/bin/vllm"
export HF_HOME="$MADOC_HOME/hf" HF_HUB_OFFLINE=1          # models were downloaded by setup.sh
export PATH="$HOME/.local/bin:$PATH"
export MADOC_HOME MADOC_TEAM_BASE_URL="http://127.0.0.1:1234/v1"
export MADOC_TEAM_TOKENIZERS="$MADOC_HOME/tokenizers"
export MADOC_TEAM_MEMORY_GIB=1000                        # vLLM reserves GPU memory up front
export MADOC_TEAM_NO_REDUCER=1                           # see above
LOGS="$REPO/work/logs/job-${SLURM_JOB_ID:-local}"
mkdir -p "$LOGS"
cd "$REPO"
echo "job ${SLURM_JOB_ID:-local} on $(hostname), stage $STAGE, $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv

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
wait_up() {  # PORT NAME   (the server started last)
  local pid="${PIDS[${#PIDS[@]}-1]}"
  for _ in $(seq 1 180); do
    curl -sf "http://127.0.0.1:$1/v1/models" >/dev/null && { echo "  $2 is up"; return 0; }
    kill -0 "$pid" 2>/dev/null || break   # it exited: no point waiting
    sleep 10
  done
  echo "  $2 did not start; see $LOGS/vllm-$2.log"; tail -30 "$LOGS/vllm-$2.log"; exit 1
}

echo "=== starting vLLM (one GPU: the writer starts after the worker has taken its memory)"
serve 0 8001 google/gemma-4-E4B-it gemma-4-e4b 131072 4 "${WORKER_MEM:-0.50}"
wait_up 8001 gemma-4-e4b
serve 0 8002 google/gemma-4-E2B-it gemma-4-e2b 131072 4 "${WRITER_MEM:-0.40}"
wait_up 8002 gemma-4-e2b
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv

echo "=== gateway"
.venv-team/bin/python -m madoc_agents.lmstudio_gateway --port 1234 \
    --model gemma-4-e4b=http://127.0.0.1:8001/v1@131072,arch=gemma4 \
    --model gemma-4-e2b=http://127.0.0.1:8002/v1@131072,arch=gemma4 > "$LOGS/gateway.log" 2>&1 &
PIDS+=($!)
sleep 3

echo "=== madoc check (their check_models: loaded, full context, thinking off)"
.venv-team/bin/madoc check examples/team/itsdangerous_small_madoc_d.toml || exit 1

if [ "$STAGE" = verify ]; then
  echo "=== probe: long prompts read whole, alone and 4 at once"
  .venv-team/bin/python -m madoc_agents.team_probe --team-repo work/team --database work/team.db \
      --roles worker writer --tokens 2000 30000 100000 --parallel 4
  echo "=== quality gate: the 66 components GGUF got wrong (their Mac/MLX: 66/66; your Mac MLX: 63/66; GGUF: 7/66)"
  .venv-team/bin/python scripts/team/compare_with_mac.py --ids scripts/greatlakes/gate_components.txt \
      --out "$LOGS/gate.jsonl" | tee "$LOGS/gate.txt"
  echo "=== 20 more (code2flow, MemGPT; their Mac: 18/20)"
  .venv-team/bin/python scripts/team/compare_with_mac.py --out "$LOGS/gate20.jsonl" | tail -1
  echo "=== itsdangerous_small, all three systems"
  rm -rf work/runs/itsdangerous_small
  scripts/team/run.sh itsdangerous_small && scripts/team/score.sh itsdangerous_small | sed -n '/## Runs/,/## All three/p'
  echo "=== verify done $(date -u +%FT%TZ). Gate summary:"; tail -1 "$LOGS/gate.txt"
else
  DATASET="${DATASET:?STAGE=run needs DATASET}"
  # shellcheck disable=SC2086
  scripts/team/run.sh "$DATASET" ${SYSTEMS:-}
  scripts/team/score.sh "$DATASET" || true
  echo "=== run stage done $(date -u +%FT%TZ)"
fi

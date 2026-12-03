#!/bin/bash
# One Great Lakes GPU job: start vLLM (3 models on 2 A40s) behind the LM Studio-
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
# GPU 0: worker  gemma-4-e4b  (131,072 tokens, 4 at once)
# GPU 1: writer  gemma-4-e2b  (131,072 tokens, 4 at once) + reducer qwen3.5-4b (262,144, 2 at once)
#SBATCH --job-name=madoc
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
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
LOGS="$REPO/work/logs/job-${SLURM_JOB_ID:-local}"
mkdir -p "$LOGS"
cd "$REPO"
echo "job ${SLURM_JOB_ID:-local} on $(hostname), stage $STAGE, $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv

PIDS=()
cleanup() { kill "${PIDS[@]}" 2>/dev/null; wait 2>/dev/null; }
trap cleanup EXIT

serve() {  # GPU PORT MODEL NAME CONTEXT PARALLEL MEMORY_FRACTION
  CUDA_VISIBLE_DEVICES=$1 "$VLLM" serve "$3" --served-model-name "$4" --port "$2" --host 127.0.0.1 \
      --max-model-len "$5" --max-num-seqs "$6" --gpu-memory-utilization "$7" --seed 0 \
      --limit-mm-per-prompt '{"image": 0, "audio": 0}' > "$LOGS/vllm-$4.log" 2>&1 &
  PIDS+=($!)
}
wait_up() {  # PORT NAME
  for _ in $(seq 1 180); do
    curl -sf "http://127.0.0.1:$1/v1/models" >/dev/null && { echo "  $2 is up"; return 0; }
    sleep 10
  done
  echo "  $2 did not start; see $LOGS/vllm-$2.log"; tail -30 "$LOGS/vllm-$2.log"; exit 1
}

echo "=== starting vLLM"
serve 0 8001 google/gemma-4-E4B-it gemma-4-e4b 131072 4 0.90
serve 1 8002 google/gemma-4-E2B-it gemma-4-e2b 131072 4 0.55
wait_up 8002 gemma-4-e2b            # the reducer shares GPU 1: start it after the writer has its memory
serve 1 8003 Qwen/Qwen3.5-4B qwen3.5-4b 262144 2 0.35
wait_up 8001 gemma-4-e4b
wait_up 8003 qwen3.5-4b
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv

echo "=== gateway"
.venv-team/bin/python -m madoc_agents.lmstudio_gateway --port 1234 \
    --model gemma-4-e4b=http://127.0.0.1:8001/v1@131072,arch=gemma4 \
    --model gemma-4-e2b=http://127.0.0.1:8002/v1@131072,arch=gemma4 \
    --model qwen3.5-4b=http://127.0.0.1:8003/v1@262144,arch=qwen3_5 > "$LOGS/gateway.log" 2>&1 &
PIDS+=($!)
sleep 3

echo "=== madoc check (their check_models: loaded, full context, thinking off)"
.venv-team/bin/madoc check examples/team/itsdangerous_small_madoc_d.toml || exit 1

if [ "$STAGE" = verify ]; then
  echo "=== probe: long prompts read whole, alone and 4 at once"
  .venv-team/bin/python -m madoc_agents.team_probe --team-repo work/team --database work/team.db \
      --tokens 2000 30000 100000 --parallel 4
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

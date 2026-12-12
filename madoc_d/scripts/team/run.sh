#!/usr/bin/env bash
# Run systems on a dataset, one after another; resumes any run that already started.
#   scripts/team/run.sh DATASET [SYSTEM ...]
#   DATASET: itsdangerous_small | itsdangerous | sample | full      SYSTEM: baseline_1 baseline_2 madoc_d (default: all three)
#   Writer-prompt experiments (sample only, specs in examples/team/variants/): madoc_d_contract
# Long runs: start inside tmux, or in the background:
#   nohup scripts/team/run.sh sample > work/logs/sample.log 2>&1 &
# RETRY_FAILED=1 also gives failed tasks new attempts when resuming (e.g. after LM Studio died).
set -uo pipefail
. "$(dirname "$0")/env.sh"
cd "$MADOC_REPO"
DATASET="${1:?usage: run.sh DATASET [SYSTEM ...]}"; shift
if [ $# -gt 0 ]; then SYSTEMS=("$@"); else SYSTEMS=(baseline_1 baseline_2 madoc_d); fi
case "$DATASET" in
  sample|full) PARTS=(${DATASET}_ChatDev ${DATASET}_MemGPT ${DATASET}_MetaGPT ${DATASET}_autogen ${DATASET}_code2flow) ;;
  itsdangerous|itsdangerous_small) PARTS=("$DATASET") ;;
  *) echo "unknown dataset $DATASET" >&2; exit 2 ;;
esac
mkdir -p work/logs
for system in "${SYSTEMS[@]}"; do
  for part in "${PARTS[@]}"; do
    spec="examples/team/${part}_${system}.toml"
    [ -f "$spec" ] || spec="examples/team/variants/${part}_${system}.toml"
    [ -f "$spec" ] || { echo "no spec for $part $system" >&2; exit 2; }
    journal="work/runs/${part/${DATASET}_/${DATASET}/}/${system}.sqlite"
    args=()
    if [ -f "$journal" ]; then
      args+=(--resume)
      [ "${RETRY_FAILED:-0}" = 1 ] && args+=(--retry-failed)
    fi
    log="work/logs/${part}_${system}.log"
    echo "[$(date -u +%FT%TZ)] $spec ${args[*]:-} (log $log)"
    "$MADOC" run "$spec" ${args[@]+"${args[@]}"} 2>&1 | tee -a "$log"
    status=${PIPESTATUS[0]}
    if [ "$status" = 130 ]; then echo "interrupted; re-run this script to resume"; exit 130; fi
    [ "$status" = 0 ] || echo "WARNING: $spec exited with $status (see $log)"
  done
done
echo "[$(date -u +%FT%TZ)] done. Score with: scripts/team/score.sh $DATASET"

#!/usr/bin/env bash
# Score a dataset's exports with the teammates' evaluation (their locked env).
#   scripts/team/score.sh DATASET          -> work/results/DATASET/comparison.md
# For the sample, their own saved Mac (MLX) runs are added as reference rows.
set -euo pipefail
. "$(dirname "$0")/env.sh"
cd "$MADOC_REPO"
DATASET="${1:?usage: score.sh DATASET}"
case "$DATASET" in
  sample|full) PARTS=(ChatDev MemGPT MetaGPT autogen code2flow) ;;
  itsdangerous|itsdangerous_small) PARTS=("") ;;
  *) echo "unknown dataset $DATASET" >&2; exit 2 ;;
esac
args=()
for pair in "Baseline 1=baseline_1" "Baseline 2=baseline_2" "MADoc-D=madoc_d" \
            "MADoc-D (contract prompt)=madoc_d_contract"; do
  label="${pair%%=*}"; system="${pair#*=}"; dirs=()
  for p in "${PARTS[@]}"; do
    if [ -z "$p" ]; then d="work/runs/$DATASET/exports/team-$DATASET-$system"
    else d="work/runs/$DATASET/$p/exports/team-$DATASET-$p-$system"; fi
    [ -f "$d/run.json" ] && dirs+=("$MADOC_REPO/$d")
  done
  if [ ${#dirs[@]} -eq ${#PARTS[@]} ]; then args+=(--system "$label=$(IFS=,; echo "${dirs[*]}")")
  elif [ ${#dirs[@]} -gt 0 ]; then echo "skipping $label: only ${#dirs[@]} of ${#PARTS[@]} parts exported" >&2; fi
done
[ ${#args[@]} -gt 0 ] || { echo "nothing exported yet for $DATASET" >&2; exit 1; }
if [ "$DATASET" = sample ]; then
  args+=(--sample
         --saved "Baseline 1 (their Mac/MLX run)=baseline_1_gemma-4-e2b_sample"
         --saved "Baseline 2 (their Mac/MLX run)=baseline_2_gemma-4-e2b_sample"
         --saved "MADoc fixed order (their Mac/MLX run)=madoc_writer_gemma-4-e2b_sample")
fi
"$MADOC_REPO/work/team-venv/bin/python" -I src/madoc_agents/team_score.py --team-repo work/team \
  --database work/team.db --out "work/results/$DATASET" "${args[@]}"

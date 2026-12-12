#!/usr/bin/env bash
# Load the three models as their code expects (identifiers, full context, parallel 4/4/2),
# start the server, and verify: `madoc check` (their check_models: loaded at full
# context, thinking off) and the probe (long prompts read whole, also 4 at once).
#   scripts/team/load_models.sh            # keys from `lms ls`; override with WORKER_KEY=... etc.
set -euo pipefail
. "$(dirname "$0")/env.sh"
cd "$MADOC_REPO"

# identifier | model key | context | parallel   (their llm/models.py PROFILES)
WORKER=("gemma-4-e4b" "${WORKER_KEY:-google/gemma-4-e4b}" 131072 4)
WRITER=("gemma-4-e2b" "${WRITER_KEY:-google/gemma-4-e2b}" 131072 4)
REDUCER=("qwen3.5-4b" "${REDUCER_KEY:-qwen/qwen3.5-4b}" 262144 2)
GPU="${GPU:-max}"

"$LMS" daemon up >/dev/null
"$LMS" unload --all || true
for m in WORKER WRITER REDUCER; do
  declare -n spec="$m"
  id="${spec[0]}"; key="${spec[1]}"; ctx="${spec[2]}"; par="${spec[3]}"
  echo "loading $key as $id (context $ctx, parallel $par, gpu $GPU)"
  # --parallel is what their own loader passes; older lms builds may not know it.
  if ! "$LMS" load "$key" --identifier "$id" --context-length "$ctx" --parallel "$par" --gpu "$GPU" -y; then
    echo "  retrying without --parallel: set Max Concurrent Predictions to $par yourself if needed" >&2
    "$LMS" load "$key" --identifier "$id" --context-length "$ctx" --gpu "$GPU" -y
  fi
done
PORT="$(printf '%s' "$MADOC_TEAM_BASE_URL" | sed -E 's#^[a-z]+://[^:/]+:([0-9]+).*#\1#')"
"$LMS" server start --port "$PORT"
"$LMS" ps || true
nvidia-smi --query-gpu=memory.used,memory.total --format=csv 2>/dev/null || true

echo; echo "=== madoc check (their check_models + database + tokenizers)"
"$MADOC" check examples/team/itsdangerous_small_madoc_d.toml
echo; echo "=== probe: long prompts read whole, alone and 4 at once"
"$MADOC_PY" -m madoc_agents.team_probe --team-repo work/team --database work/team.db --tokens 2000 30000 100000 --parallel 4

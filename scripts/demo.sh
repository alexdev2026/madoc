#!/usr/bin/env bash
# A two-minute check that everything is wired up, with no models: a mock LM Studio answers
# every request, and all three systems run on 17 components of itsdangerous, then are scored.
#   scripts/demo.sh
# The docstrings are the mock's placeholder text, so the scores mean nothing; the point is
# that preprocessing data, worker, writer, MADoc-D, baselines and scoring all run end to end.
# With real models, see README.md ("Run with real models").
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/madoc_d"
[ -x .venv-team/bin/python ] || { echo "run scripts/setup.sh first" >&2; exit 1; }
PORT="${PORT:-18234}"
export MADOC_TEAM_BASE_URL="http://127.0.0.1:$PORT/v1" MADOC_TEAM_NO_REDUCER=1
.venv-team/bin/python -m madoc_agents.team_mock --port "$PORT" \
  --loaded gemma-4-e4b=131072 gemma-4-e2b=131072 qwen3.5-4b=262144 > /dev/null 2>&1 &
MOCK=$!
trap 'kill $MOCK 2>/dev/null || true' EXIT
for _ in $(seq 1 50); do curl -sf "$MADOC_TEAM_BASE_URL/models" >/dev/null && break; sleep 0.2; done
rm -rf work/runs/itsdangerous_small work/results/itsdangerous_small
mkdir -p work/logs
echo "running Baseline 1, Baseline 2 and MADoc-D (log: madoc_d/work/logs/demo-run.log)"
scripts/team/run.sh itsdangerous_small baseline_1 baseline_2 madoc_d > work/logs/demo-run.log 2>&1
scripts/team/score.sh itsdangerous_small > work/logs/demo-score.log 2>&1
sed -n '/^## Runs/,/^## All three/p' work/results/itsdangerous_small/comparison.md | grep -v "^## All three"
echo "demo done: exports in madoc_d/work/runs/itsdangerous_small/exports/, scores in madoc_d/work/results/itsdangerous_small/"

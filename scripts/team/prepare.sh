#!/usr/bin/env bash
# Set up the workspace (Mac or Linux). Needs uv. Idempotent.
#   scripts/team/prepare.sh PATH_TO_THEIR_MADoc_REPO
# 1. work/team -> their repository; work/team.db = a COPY of their data/madoc.db
# 2. .venv-team: Python 3.14 + this package with the [dev,team] extras
# 3. work/team-venv: their locked environment (uv sync --frozen), for scoring
# 4. indexes for itsdangerous_small, itsdangerous and their 300-component sample
# 5. the test suite (mock LM Studio; no models needed)
set -euo pipefail
. "$(dirname "$0")/env.sh"
TEAM_REPO="$(cd "${1:?usage: prepare.sh PATH_TO_THEIR_MADoc_REPO}" && pwd)"
cd "$MADOC_REPO"
mkdir -p work
ln -sfn "$TEAM_REPO" work/team
[ -f work/team.db ] || cp work/team/data/madoc.db work/team.db

uv python install 3.14
[ -x .venv-team/bin/python ] || uv venv --python 3.14 .venv-team
VIRTUAL_ENV="$MADOC_REPO/.venv-team" uv pip install -q -e ".[dev,team]"
(cd work/team && uv sync --frozen -q)           # into $UV_PROJECT_ENVIRONMENT, not their folder

T=work/team; DB=work/team.db
"$MADOC_PY" -m madoc_agents.team_index --team-repo $T --database $DB --out work/data/itsdangerous_small \
  --repository itsdangerous --files src/itsdangerous/exc.py src/itsdangerous/encoding.py
"$MADOC_PY" -m madoc_agents.team_index --team-repo $T --database $DB --out work/data/itsdangerous \
  --repository itsdangerous --include 'src/*'
"$MADOC_PY" -m madoc_agents.team_index --team-repo $T --database $DB --out work/data/sample --sample
"$MADOC_PY" -m madoc_agents.team_index --team-repo $T --database $DB --out work/data/full --evaluation

"$MADOC_PY" -m pytest -q
echo "workspace ready in $MADOC_REPO/work"

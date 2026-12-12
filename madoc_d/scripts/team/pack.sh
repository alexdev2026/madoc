#!/usr/bin/env bash
# Pack everything a CloudLab node needs into one archive (run on your Mac):
#   scripts/team/pack.sh "/path/to/MADoc - Worker + Writer/MADoc_writer_worker_sample/MADoc" [out.tar.gz]
# Contents: this repository (committed state, with history) as madoc-orchestrator/,
# and their repository (with data/madoc.db and nltk_data, without any .venv) as team/.
set -euo pipefail
TEAM_REPO="${1:?usage: pack.sh PATH_TO_THEIR_MADoc_REPO [OUT]}"
OUT="${2:-$HOME/madoc-cloudlab.tar.gz}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
[ -f "$TEAM_REPO/agents/worker.py" ] || { echo "not their repository: $TEAM_REPO" >&2; exit 1; }
[ -f "$TEAM_REPO/data/madoc.db" ] || { echo "missing $TEAM_REPO/data/madoc.db" >&2; exit 1; }
if [ -n "$(git -C "$REPO" status --porcelain --untracked-files=no)" ]; then
  echo "commit your changes first: only committed files are packed" >&2; exit 1
fi
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
git clone -q "$REPO" "$STAGE/madoc-orchestrator"
rsync -a --exclude .venv --exclude __pycache__ --exclude .pytest_cache "$TEAM_REPO/" "$STAGE/team/"
COPYFILE_DISABLE=1 tar --no-xattrs -C "$STAGE" -czf "$OUT" madoc-orchestrator team   # no macOS labels: Linux tar warns about them
echo "wrote $OUT ($(du -h "$OUT" | cut -f1)). Copy it to the node, e.g.:"
echo "  scp $OUT USER@NODE:/mydata/"

#!/usr/bin/env bash
# One-time setup (macOS or Linux). Needs git and uv (https://docs.astral.sh/uv/). Idempotent.
#   scripts/setup.sh
# 1. unpacks the data (data/madoc-data.tar.gz) into pipeline/data/ and madoc_r/data/
# 2. pipeline and madoc_r: their locked environments (Python 3.14) and test suites
# 3. MADoc-D: its environments, the run indexes (itsdangerous, the 300-component sample,
#    the full evaluation set) and its test suite (madoc_d/scripts/team/prepare.sh)
# 4. the models' tokenizer files (a few MB, from Hugging Face), which token counting reads;
#    skipped if LM Studio already has the MLX models (their folders hold the same files)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
command -v uv >/dev/null || { echo "install uv first: https://docs.astral.sh/uv/getting-started/installation/" >&2; exit 1; }

echo "=== 1. data"
if [ -f pipeline/data/madoc.db ]; then echo "pipeline/data/madoc.db exists; not unpacked again"
else mkdir -p pipeline/data && tar -C pipeline -xzf data/madoc-data.tar.gz && echo "unpacked into pipeline/data/"; fi

if [ -f madoc_r/data/madoc.db ]; then echo "madoc_r/data/madoc.db exists; not unpacked again"
else mkdir -p madoc_r/data && tar -C madoc_r -xzf data/madoc-data.tar.gz && echo "unpacked into madoc_r/data/"; fi

echo "=== 2. pipeline (preprocessing, agents, baselines, evaluation) and madoc_r (MADoc-R)"
uv python install 3.14
(cd pipeline && uv sync --frozen -q && uv run pytest -q 2>&1 | tail -1)
(cd madoc_r && uv sync --frozen -q && uv run pytest -q 2>&1 | tail -1)

echo "=== 3. tokenizer files"
TOK="$ROOT/tokenizers"
for repo in lmstudio-community/gemma-4-E4B-it-MLX-4bit lmstudio-community/gemma-4-E2B-it-MLX-4bit \
            lmstudio-community/Qwen3.5-4B-MLX-4bit; do
  dir="$TOK/${repo#*/}"
  [ -f "$dir/tokenizer.json" ] || uvx -q --from huggingface_hub hf download "$repo" tokenizer.json --local-dir "$dir" >/dev/null 2>&1
  echo "  $dir/tokenizer.json"
done

echo "=== 4. MADoc-D"
MADOC_TEAM_TOKENIZERS="$TOK" madoc_d/scripts/team/prepare.sh "$ROOT/pipeline" 2>&1 | tail -3
echo "setup done. Next: scripts/demo.sh (no models needed)"

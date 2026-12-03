#!/usr/bin/env bash
# One-time setup on a Great Lakes LOGIN node (no GPU needed). Safe to re-run.
#   export MADOC_HOME=/scratch/<account>_root/<account>/$USER/madoc   # or any big folder you own
#   export HF_TOKEN=hf_...      # a Hugging Face token whose account accepted the Gemma 4 licence
#   bash madoc-orchestrator/scripts/greatlakes/setup.sh
# Expects the archive from scripts/team/pack.sh unpacked in $MADOC_HOME
# (madoc-orchestrator/ and team/).
#
# Installs: uv; Python 3.14 envs for the orchestrator and their scoring
# (scripts/team/prepare.sh); a Python 3.12 env with vLLM; the three models
# from Hugging Face (unquantized, bf16) and their tokenizers.
set -euo pipefail
: "${MADOC_HOME:?set MADOC_HOME to a large folder you own (e.g. under /scratch)}"
cd "$MADOC_HOME"
[ -d madoc-orchestrator ] && [ -d team ] || { echo "unpack the archive in $MADOC_HOME first" >&2; exit 1; }
export PATH="$HOME/.local/bin:$PATH"
export HF_HOME="$MADOC_HOME/hf"
export UV_CACHE_DIR="$MADOC_HOME/uv-cache"   # home folders are small
step() { printf '\n=== %s\n' "$*"; }

step "System"
{ ldd --version 2>&1 || true; } | head -1 || true
df -h "$MADOC_HOME" | tail -1 || true

step "uv"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh

step "Orchestrator + their scoring environment, indexes, tests"
bash madoc-orchestrator/scripts/team/prepare.sh "$MADOC_HOME/team"
(cd madoc-orchestrator && .venv-team/bin/python -m madoc_agents.team_index --team-repo work/team \
   --database work/team.db --out work/data/full --evaluation)

step "vLLM (Python 3.12) in $MADOC_HOME/vllm-venv"
if [ ! -x vllm-venv/bin/vllm ]; then
  uv venv --python 3.12 vllm-venv
  VIRTUAL_ENV="$MADOC_HOME/vllm-venv" uv pip install "vllm>=0.19" "transformers>=5.5" "huggingface_hub[cli]"
fi
vllm-venv/bin/python -c "import vllm, transformers; print('vllm', vllm.__version__, 'transformers', transformers.__version__)"

step "Models (bf16, from Hugging Face) -> $HF_HOME"
: "${HF_TOKEN:?set HF_TOKEN (Gemma 4 needs an account that accepted its licence on huggingface.co)}"
for repo in google/gemma-4-E4B-it google/gemma-4-E2B-it; do   # the reducer is not used on one GPU
  vllm-venv/bin/hf download "$repo" --exclude "*.gguf" "original/*" >/dev/null && echo "  $repo ok"
done

step "Tokenizers for their token counting -> $MADOC_HOME/tokenizers"
# Their code counts tokens with tokenizer.json from LM Studio's MLX folders. The
# MLX conversions copy the original tokenizer, so the original files are the same.
pairs="google/gemma-4-E4B-it:gemma-4-E4B-it-MLX-4bit google/gemma-4-E2B-it:gemma-4-E2B-it-MLX-4bit"
for pair in $pairs; do
  repo="${pair%%:*}"; folder="${pair#*:}"
  mkdir -p "tokenizers/$folder"
  cp "$(vllm-venv/bin/hf download "$repo" tokenizer.json)" "tokenizers/$folder/tokenizer.json"
done
ls tokenizers/*/tokenizer.json

cat <<EOF

Setup done. Next, the verification job (about 30-60 min on one A40):
  cd $MADOC_HOME/madoc-orchestrator
  sbatch --account=<your account> --export=ALL,MADOC_HOME=$MADOC_HOME,STAGE=verify scripts/greatlakes/job.sbatch
EOF

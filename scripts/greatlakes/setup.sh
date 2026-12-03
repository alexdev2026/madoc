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
bash madoc-orchestrator/scripts/team/prepare.sh "$MADOC_HOME/team"   # builds all indexes, then tests

step "vLLM (Python 3.12) in $MADOC_HOME/vllm-venv"
# vLLM compiles small GPU kernels (Triton) at startup, which needs Python's C headers
# (Python.h). The cluster's /usr/bin/python3.12 has none, so use uv's own Python build,
# which ships them; a venv made from the system Python is rebuilt.
has_headers() { vllm-venv/bin/python -c 'import sysconfig, os, sys; sys.exit(not os.path.isfile(os.path.join(sysconfig.get_paths()["include"], "Python.h")))' 2>/dev/null; }
if [ -x vllm-venv/bin/python ] && ! has_headers; then
  echo "  vllm-venv uses a Python without C headers; rebuilding it (cached packages make this quick)"
  rm -rf vllm-venv
fi
if [ ! -x vllm-venv/bin/vllm ]; then
  UV_PYTHON_PREFERENCE=only-managed uv venv --python 3.12 vllm-venv
  VIRTUAL_ENV="$MADOC_HOME/vllm-venv" uv pip install "vllm>=0.19" "transformers>=5.5" "huggingface_hub[cli]"
fi
vllm-venv/bin/python -c "import vllm, transformers; print('vllm', vllm.__version__, 'transformers', transformers.__version__)"
has_headers && echo "  Python.h found (needed by vLLM's kernel compiler)" || { echo "Python.h missing in vllm-venv" >&2; exit 1; }

step "Models (bf16, from Hugging Face) -> $HF_HOME, and their tokenizers -> $MADOC_HOME/tokenizers"
# The Python library, not the `hf` command, whose options and output change between versions.
# Their code counts tokens with tokenizer.json from LM Studio's MLX folders; the MLX
# conversions copy the original tokenizer, so the original file is the same.
vllm-venv/bin/python - <<'PY'
import shutil
from pathlib import Path
from huggingface_hub import snapshot_download
for repo, folder in [("google/gemma-4-E4B-it", "gemma-4-E4B-it-MLX-4bit"),
                     ("google/gemma-4-E2B-it", "gemma-4-E2B-it-MLX-4bit")]:
    path = Path(snapshot_download(repo))          # resumes; skips what is already downloaded
    size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e9
    assert (path / "model.safetensors").is_file() and (path / "tokenizer.json").is_file(), path
    dst = Path("tokenizers", folder, "tokenizer.json")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.unlink(missing_ok=True)       # an earlier copy may be read-only, like the cache file it came from
    shutil.copyfile(path / "tokenizer.json", dst)   # contents only, not the cache's read-only mode
    print(f"  {repo} ok ({size:.1f} GB)")
PY
ls tokenizers/*/tokenizer.json

cat <<EOF

Setup done. Next, the verification job (about 30-60 min on one A40):
  cd $MADOC_HOME/madoc-orchestrator
  sbatch --account=<your account> --export=ALL,MADOC_HOME=$MADOC_HOME,STAGE=verify scripts/greatlakes/job.sbatch
EOF

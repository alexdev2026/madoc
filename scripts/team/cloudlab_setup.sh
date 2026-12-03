#!/usr/bin/env bash
# One-time setup of a CloudLab GPU node (Ubuntu). Run from the unpacked archive:
#   cd /mydata/madoc/madoc-orchestrator && scripts/team/cloudlab_setup.sh
# Safe to re-run: each step is skipped when already done.
#
# MLX (their Mac engine) does not exist on Linux, so the same models run as GGUF
# through LM Studio's llama.cpp engine. Results are comparable WITHIN this node
# (all systems are re-run here), not number-for-number with their Mac table.
set -euo pipefail
export MADOC_HOME="${MADOC_HOME:-$(cd "$(dirname "$0")/../../.." && pwd)}"
. "$(dirname "$0")/env.sh"

# The catalogue keys to download (check `lms ls` afterwards; override if they differ).
WORKER_KEY="${WORKER_KEY:-google/gemma-4-e4b}"
WRITER_KEY="${WRITER_KEY:-google/gemma-4-e2b}"
REDUCER_KEY="${REDUCER_KEY:-qwen/qwen3.5-4b}"
QUANT="${QUANT:-q4_k_m}"   # closest GGUF match to their MLX 4-bit

step() { printf '\n=== %s\n' "$*"; }

step "GPU"
if ! command -v nvidia-smi >/dev/null || ! nvidia-smi >/dev/null 2>&1; then
  cat <<'EOF'
No working NVIDIA driver. Install one and reboot, then run this script again:
  sudo apt-get update && sudo apt-get install -y ubuntu-drivers-common
  sudo ubuntu-drivers install && sudo reboot
(CPU-only works too, but expect runs many times slower.)
EOF
  [ "${ALLOW_CPU:-0}" = 1 ] || exit 1
else
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
fi

step "Disk ($MADOC_HOME)"
df -h "$MADOC_HOME" | tail -1
avail_gb=$(df -Pk "$MADOC_HOME" | awk 'NR==2 {print int($4/1048576)}')
if [ "$avail_gb" -lt 40 ]; then
  echo "Only ${avail_gb} GB free here; models and runs need ~40 GB. On CloudLab, make the extra"
  echo "disk with: sudo /usr/local/etc/emulab/mkextrafs.pl /mydata && sudo chown \$USER /mydata"
  echo "then unpack the archive under /mydata and run this script from there."
  exit 1
fi

step "uv"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh

step "LM Studio (headless llmster), models stored under $MADOC_HOME/lmstudio"
if [ ! -x "$LMS" ]; then
  mkdir -p "$MADOC_HOME/lmstudio"
  [ -e "$HOME/.lmstudio" ] || ln -s "$MADOC_HOME/lmstudio" "$HOME/.lmstudio"   # keep models off the small root disk
  curl -fsSL https://lmstudio.ai/install.sh | bash
fi
"$LMS" daemon up
"$LMS" runtime ls || true
echo "If the active llama.cpp runtime above is not a CUDA one, run: $LMS runtime select"

step "Tokenizers (their token counting; GGUF downloads carry none) -> $MADOC_TEAM_TOKENIZERS"
for repo in lmstudio-community/gemma-4-E4B-it-MLX-4bit lmstudio-community/gemma-4-E2B-it-MLX-4bit \
            lmstudio-community/Qwen3.5-4B-MLX-4bit; do
  dest="$MADOC_TEAM_TOKENIZERS/${repo#*/}"
  [ -f "$dest/tokenizer.json" ] || uvx --from huggingface_hub hf download "$repo" tokenizer.json --local-dir "$dest"
done
ls "$MADOC_TEAM_TOKENIZERS"/*/tokenizer.json

step "Models (GGUF $QUANT). Answer the prompts if lms asks which file to download."
for key in "$WORKER_KEY" "$WRITER_KEY" "$REDUCER_KEY"; do
  "$LMS" get "$key@$QUANT" --gguf || "$LMS" get "$key" --gguf
done
"$LMS" ls

step "Workspace"
"$(dirname "$0")/prepare.sh" "$MADOC_HOME/team"

cat <<EOF

Setup done. Next: load the models and verify them:
  export MADOC_TEAM_MEMORY_GIB=1000   # GPU: KV cache is reserved at load time
  scripts/team/load_models.sh
EOF

# Source this (". scripts/team/env.sh") before running the team scripts by hand.
# Every script sources it too. Override any value by exporting it first.

# The orchestrator repository (this one).
export MADOC_REPO="${MADOC_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
# Where the big things live (CloudLab: a large scratch disk such as /mydata/madoc).
export MADOC_HOME="${MADOC_HOME:-$(cd "$MADOC_REPO/.." && pwd)}"

# LM Studio's OpenAI-compatible server.
export MADOC_TEAM_BASE_URL="${MADOC_TEAM_BASE_URL:-http://127.0.0.1:1234/v1}"
# Their MemoryBudget limit in GiB. 22 suits their 48 GB Mac (unified memory).
# On an NVIDIA GPU, llama.cpp reserves the KV cache when a model is loaded, so
# requests do not grow memory: set a high value so the budget never throttles.
export MADOC_TEAM_MEMORY_GIB="${MADOC_TEAM_MEMORY_GIB:-22}"
# Tokenizer files their token counting reads (<folder name>/tokenizer.json).
# GGUF downloads carry none, so setup.sh fetches them here. Unset on a Mac with
# their MLX models, where the LM Studio model folders already have them.
export MADOC_TEAM_TOKENIZERS="${MADOC_TEAM_TOKENIZERS:-$MADOC_HOME/tokenizers}"

export LMS="${LMS:-$HOME/.lmstudio/bin/lms}"
export PATH="$HOME/.local/bin:$HOME/.lmstudio/bin:$PATH"
export UV_PROJECT_ENVIRONMENT="$MADOC_REPO/work/team-venv"   # their locked env, outside their repo
MADOC_PY="$MADOC_REPO/.venv-team/bin/python"
MADOC="$MADOC_REPO/.venv-team/bin/madoc"

#!/usr/bin/env bash
# On a Great Lakes LOGIN node (no GPU needed), after setup.sh: set up LM Studio's MLX
# engine on mlx's CUDA backend, inside an Ubuntu 24.04 container (mlx needs glibc >= 2.35;
# the cluster has 2.28), and download the MLX 4-bit models LM Studio uses. Safe to re-run;
# each step says what it found and the script stops at the first one that fails.
#
#   bash $MADOC_HOME/madoc-orchestrator/scripts/greatlakes/setup_mlx.sh 2>&1 | tee ~/madoc-setup-mlx.log
#
# Needs ~/madoc-mlx-engine.tar.gz from scripts/greatlakes/pack_mlx_engine.sh (on the Mac).
# Creates in $MADOC_HOME: mlx-ubuntu24.sif (container), mlx-venv (Python 3.11 + the engine),
# and the models in hf/ (Hugging Face cache).
# SKIP_MODELS=1 skips the downloads; MLX_BACKEND=cpu installs mlx's CPU backend (rehearsals).
set -euo pipefail
: "${MADOC_HOME:?set MADOC_HOME (it is in ~/.bashrc after setup.sh)}"
ENGINE_TGZ="${ENGINE_TGZ:-$HOME/madoc-mlx-engine.tar.gz}"
MLX_BACKEND="${MLX_BACKEND:-cuda12}"
cd "$MADOC_HOME"
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="$MADOC_HOME/uv-cache" UV_PYTHON_INSTALL_DIR="$MADOC_HOME/uv-python"
export APPTAINER_CACHEDIR="$MADOC_HOME/apptainer-cache" APPTAINER_TMPDIR="$MADOC_HOME/apptainer-tmp"
export SINGULARITY_CACHEDIR="$APPTAINER_CACHEDIR" SINGULARITY_TMPDIR="$APPTAINER_TMPDIR"
mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
SIF="$MADOC_HOME/mlx-ubuntu24.sif"
VENV="$MADOC_HOME/mlx-venv"
step() { printf '\n=== %s\n' "$*"; }
fail() { echo "STOP: $*" >&2; exit 1; }

step "Host"
{ ldd --version 2>&1 || true; } | head -1 || true
df -h "$MADOC_HOME" | tail -1 || true

step "Apptainer"
# shellcheck source=container.sh
. "$(dirname "${BASH_SOURCE[0]}")/container.sh"
find_container_tool || fail "no working apptainer/singularity (tried: module load apptainer, module load singularity)"
echo "$APPT: $("$APPT" --version 2>&1 | head -1)"
run() { "$APPT" exec --bind "$MADOC_HOME" "$SIF" "$@"; }   # $HOME and /tmp are bound by default

step "Container (Ubuntu 24.04) -> $SIF"
container_runs "$SIF" || { rm -f "$SIF"; "$APPT" pull "$SIF" docker://ubuntu:24.04; }
container_runs "$SIF" || fail "the container does not run a command: $("$APPT" exec "$SIF" echo container-ok 2>&1 | tail -3)"
echo "inside: $(run ldd --version 2>&1 | head -1 || true)"
run test -x "$HOME/.local/bin/uv" || fail "uv ($HOME/.local/bin/uv) is not visible inside the container"

step "LM Studio's MLX engine from $ENGINE_TGZ"
[ -f "$ENGINE_TGZ" ] || fail "copy madoc-mlx-engine.tar.gz to your home folder first (see docs/greatlakes.md)"
rm -rf mlx-engine && mkdir mlx-engine && tar -C mlx-engine -xzf "$ENGINE_TGZ"
cat mlx-engine/MANIFEST.txt

step "Python 3.11 + pinned packages (mlx[$MLX_BACKEND]) -> $VENV"
REQ=mlx-engine/requirements.txt
if [ "$MLX_BACKEND" != cuda12 ] || [ "$(run uname -m)" != x86_64 ]; then
  # Another mlx backend; on arm64 Linux PyPI's torch is the CPU build already (no "+cpu" wheels).
  sed -e "s/^mlx\[cuda12\]==/mlx[$MLX_BACKEND]==/" \
      -e "$([ "$(run uname -m)" = x86_64 ] && echo 's/^$//' || echo 's/+cpu$//')" \
      mlx-engine/requirements.txt > mlx-engine/requirements-local.txt
  REQ=mlx-engine/requirements-local.txt
fi
# Checked inside the container, where it runs; an unfinished venv from an interrupted run is replaced.
run test -x "$VENV/bin/python" || run env UV_PYTHON_PREFERENCE=only-managed "$HOME/.local/bin/uv" venv --clear --python 3.11 "$VENV"
# mlx compiles kernels at run time (NVRTC 12.9) and needs the CUDA toolkit headers, which its wheel
# does not bundle ("Can not find locations of CUDA headers", job 212175): NVIDIA's runtime package
# of the same CUDA version has them; CUDA_HOME points there (job.sbatch too).
CUDA_EXTRA=(); [ "$MLX_BACKEND" = cuda12 ] && CUDA_EXTRA=(nvidia-cuda-runtime-cu12==12.9.79)
run "$HOME/.local/bin/uv" pip install --python "$VENV/bin/python" --only-binary :all: \
    --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match -r "$REQ" ${CUDA_EXTRA[@]+"${CUDA_EXTRA[@]}"}
SITE=$(run "$VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
[[ "$SITE" == "$VENV"/* && -d "$SITE" ]] || fail "unexpected site-packages folder: $SITE"
for d in mlx-engine/site-packages/*; do rm -rf "$SITE/$(basename "$d")"; cp -R "$d" "$SITE/"; done
echo "vendored into $SITE: $(ls mlx-engine/site-packages | tr '\n' ' ')"
# The Ubuntu image has no CA certificates, so HTTPS from Python in the container fails
# ("unable to get local issuer certificate"). Use certifi's bundle from the venv; Python and
# Hugging Face's Rust downloader (hf_xet) both read SSL_CERT_FILE.
CERTS=$(run "$VENV/bin/python" -m certifi)
[[ "$CERTS" == "$VENV"/* ]] || fail "certifi's certificate bundle not found in $VENV ($CERTS)"

step "Imports (mlx's CUDA build needs the NVIDIA driver: on a login node it is checked in the GPU job)"
run "$VENV/bin/python" - <<'PY'
import compileall, importlib.metadata as md, sys, sysconfig
print("python", sys.version.split()[0])
for p in ("mlx", "mlx-cuda-12", "mlx-cpu", "mlx_lm", "mlx_vlm", "outlines", "transformers", "torch", "tokenizers"):
    try:
        print(f"  {p} {md.version(p)}")
    except md.PackageNotFoundError:
        pass
site = sysconfig.get_paths()["purelib"]
ok = all(compileall.compile_dir(f"{site}/{p}", quiet=1) for p in ("mlx_engine", "mlx_lm", "mlx_vlm", "outlines"))
print("  vendored engine code compiles:", ok)
import transformers, torch, tokenizers  # noqa: E401,F401  (no GPU needed)
print("  transformers, torch, tokenizers import")
try:
    import mlx.core as mx
except ImportError as e:
    if "libcuda" not in str(e):
        raise
    print("  mlx: no NVIDIA driver on this node (libcuda.so.1); the GPU job checks mlx and mlx_engine")
else:
    print("  mlx default device:", mx.default_device())
    import mlx_engine  # noqa: F401  (imports mlx_lm, mlx_vlm, outlines)
    print("  mlx_engine imports")
sys.exit(0 if ok else 1)
PY

if [ "$MLX_BACKEND" = cuda12 ]; then
  step "mlx's kernel compiler (NVRTC) finds the CUDA headers (no GPU needed)"
  run env CUDA_HOME="$SITE/nvidia/cuda_runtime" "$VENV/bin/python" "$(dirname "${BASH_SOURCE[0]}")/nvrtc_check.py" \
    || fail "mlx would not be able to compile its GPU kernels (see above)"
fi

if [ "${SKIP_MODELS:-0}" = 1 ]; then
  echo "SKIP_MODELS=1: not downloading the models"
else
  step "Models (MLX 4-bit, as LM Studio) -> $MADOC_HOME/hf"
  run env HF_HOME="$MADOC_HOME/hf" SSL_CERT_FILE="$CERTS" "$VENV/bin/python" - <<'PY'
import hashlib
from pathlib import Path
from huggingface_hub import snapshot_download
# The writer file on the Mac that gave 63/66 in LM Studio.
WRITER_SHA256 = "54dfb6c99a9778a68dd5f3300f13930e65b567dab1ac54340001086bcf65a692"
for repo in ("lmstudio-community/gemma-4-E2B-it-MLX-4bit", "lmstudio-community/gemma-4-E4B-it-MLX-4bit"):
    path = Path(snapshot_download(repo))          # resumes; skips what is already downloaded
    size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e9
    print(f"  {repo}: {size:.2f} GB in {path}")
    if "E2B" in repo:
        h = hashlib.sha256()
        with open(path / "model.safetensors", "rb") as f:
            for block in iter(lambda: f.read(1 << 24), b""):
                h.update(block)
        ok = h.hexdigest() == WRITER_SHA256
        print(f"  writer model.safetensors sha256 {h.hexdigest()[:16]}... "
              f"{'= the Mac file' if ok else 'DIFFERS from the Mac file ' + WRITER_SHA256[:16]}")
        if not ok:
            raise SystemExit("STOP: the writer weights differ from the Mac's")
PY
fi

step "Prompt check: the writer's chat template, as LM Studio renders it (tokenizer only)"
run env HF_HOME="$MADOC_HOME/hf" HF_HUB_OFFLINE=1 "$VENV/bin/python" - <<'PY' || echo "  (skipped: model not downloaded)"
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(snapshot_download("lmstudio-community/gemma-4-E2B-it-MLX-4bit"))
text = tok.apply_chat_template([{"role": "system", "content": "SYS"}, {"role": "user", "content": "Hello"}],
                               tokenize=False, add_generation_prompt=True, enable_thinking=False)
print("  ", repr(text), len(tok.tokenize(text)), "tokens (the Mac: 16)")
PY

cat <<EOF

MLX setup done. Next, the short GPU job (writer + quality gate, about 15-30 min):
  cd $MADOC_HOME/madoc-orchestrator
  sbatch --account=\$ACCOUNT --time=00:40:00 --export=ALL,MADOC_HOME=$MADOC_HOME,BACKEND=mlx,STAGE=gate scripts/greatlakes/job.sbatch
EOF

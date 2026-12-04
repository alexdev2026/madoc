#!/usr/bin/env bash
# On the Mac: pack LM Studio's own MLX engine (the Python layer it runs MLX models with)
# for Linux, so Great Lakes runs the same code and library versions as LM Studio.
#
#   scripts/greatlakes/pack_mlx_engine.sh [OUT]        # default ~/madoc-mlx-engine.tar.gz
#
# The archive holds:
#   site-packages/    mlx_engine, mlx_lm, mlx_vlm, outlines exactly as LM Studio ships them
#                     (mlx_lm 0.31.4.dev132 and outlines 1.1.2.dev5 are not on PyPI)
#   requirements.txt  every other package of LM Studio's engine environment, pinned to its
#                     version, for pip on Linux (mlx with its CUDA 12 backend; CPU torch)
#   MANIFEST.txt      where it came from: LM Studio engine version, package versions
# Read by scripts/greatlakes/setup_mlx.sh. Pure Python only: compiled parts come from PyPI.
set -euo pipefail
OUT="${1:-$HOME/madoc-mlx-engine.tar.gz}"
BACKENDS="$HOME/.lmstudio/extensions/backends"
ENGINE=$(ls -d "$BACKENDS"/mlx-llm-mac-arm64-* 2>/dev/null | sort -V | tail -1 || true)
APP=$(ls -d "$BACKENDS"/vendor/_amphibian/app-mlx-generate-mac*-arm64@* 2>/dev/null | sort -V | tail -1 || true)
TORCH=$(ls -d "$BACKENDS"/vendor/_amphibian/framework-torch-mac-arm64@* 2>/dev/null | sort -V | tail -1 || true)
[ -n "$ENGINE" ] && [ -n "$APP" ] && [ -n "$TORCH" ] || { echo "LM Studio's MLX engine not found under $BACKENDS" >&2; exit 1; }
SP="$APP/lib/python3.11/site-packages"
TSP="$TORCH/lib/python3.11/site-packages"
VENDORED="mlx_engine mlx_lm mlx_vlm outlines"

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/site-packages"
for pkg in $VENDORED; do
  cp -R "$SP/$pkg" "$TMP/site-packages/"
  dist=$(ls -d "$SP/$pkg"-*.dist-info 2>/dev/null || true)
  [ -n "$dist" ] && cp -R "$dist" "$TMP/site-packages/"
done
# Bytecode is rebuilt on Linux; test folders are not needed.
find "$TMP/site-packages" \( -name __pycache__ -o -name tests \) -type d -prune -exec rm -rf {} +

version() { basename "$1" .dist-info | sed -E 's/^(.*)-([^-]+)$/\2/'; }
name() { basename "$1" .dist-info | sed -E 's/^(.*)-([^-]+)$/\1/'; }
{
  echo "# LM Studio's MLX engine environment, pinned for Linux by pack_mlx_engine.sh."
  echo "# From $(basename "$ENGINE"), $(basename "$APP"), $(basename "$TORCH")."
  for d in "$SP"/*.dist-info "$TSP"/*.dist-info; do
    n=$(name "$d"); v=$(version "$d")
    case "$n" in
      mlx_engine|mlx_lm|mlx_vlm|outlines) ;;       # vendored above
      mlx_metal) ;;                                 # Apple GPU backend; CUDA below
      mlx) echo "mlx[cuda12]==$v" ;;
      torch|torchvision) echo "$n==$v+cpu" ;;       # CPU builds: torch only seeds random numbers here
      pytest|iniconfig|pluggy) ;;                   # LM Studio's test tools
      *) echo "$n==$v" ;;
    esac
  done
} > "$TMP/requirements.txt"

{
  echo "LM Studio MLX engine: $(basename "$ENGINE")"
  echo "Environment: $(basename "$APP") + $(basename "$TORCH"), Python 3.11"
  echo "Packed: $(date -u +%FT%TZ)"
  for pkg in $VENDORED; do
    d=$(ls -d "$SP/$pkg"-*.dist-info 2>/dev/null || true)
    echo "vendored $pkg ${d:+$(version "$d")}"
  done
} > "$TMP/MANIFEST.txt"

COPYFILE_DISABLE=1 tar --no-xattrs -C "$TMP" -czf "$OUT" site-packages requirements.txt MANIFEST.txt
echo "wrote $OUT ($(du -h "$OUT" | cut -f1))"
cat "$TMP/MANIFEST.txt"

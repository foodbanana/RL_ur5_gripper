#!/usr/bin/env bash
# Install (or update) the project environment on the GPU server, inside the workspace folder only.
#
#   source scripts/server/env.sh <gpu>
#   bash scripts/server/setup.sh
#
# Run once after cloning, and again after a `git pull` that changed uv.lock. Steps:
#   1. uv binary (pinned version, checksum checked) into <ws>/bin; the shared ~/.local/bin/uv is not used
#   2. Git LFS for this repo only (`--local`; plain `git lfs install` would edit the shared ~/.gitconfig)
#   3. `uv sync --locked --extra isaacsim --extra wandb` (exact versions from uv.lock; wandb for train.sh --logger wandb)
#   4. the Isaac Sim FastFinder patch (INSTALL.md section 4)
set -euo pipefail

: "${DGR_WS:?run 'source scripts/server/env.sh <gpu>' first}"

UV_VERSION=0.12.17
UV_SHA256=fa82fd8dde8e8eefdecada6aa0889666556cfceb690d06e0c3bca49eb3070a63
UV_ASSET=uv-x86_64-unknown-linux-gnu

echo "== 1/4 uv $UV_VERSION"
if [[ -x "$DGR_WS/bin/uv" && "$("$DGR_WS/bin/uv" --version | awk '{print $2}')" == "$UV_VERSION" ]]; then
  echo "already installed: $DGR_WS/bin/uv"
else
  tmp="$(mktemp -d "$DGR_WS/.uv-download.XXXXXX")"
  trap 'rm -rf "$tmp"' EXIT
  curl -fsSL -o "$tmp/$UV_ASSET.tar.gz" \
    "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/$UV_ASSET.tar.gz"
  (cd "$tmp" && echo "$UV_SHA256  $UV_ASSET.tar.gz" | sha256sum -c -)
  tar -xzf "$tmp/$UV_ASSET.tar.gz" -C "$tmp"
  install -m 755 "$tmp/$UV_ASSET/uv" "$tmp/$UV_ASSET/uvx" "$DGR_WS/bin/"
fi
if [[ "$(command -v uv)" != "$DGR_WS/bin/uv" ]]; then
  echo "uv on PATH is $(command -v uv), expected $DGR_WS/bin/uv (source env.sh again)" >&2
  exit 1
fi
uv --version

cd "$DGR_REPO"
echo "== 2/4 Git LFS (this repo only)"
git lfs install --local
git lfs pull
echo "LFS files: $(git lfs ls-files | wc -l)"

# The disk is shared with other projects: the first install needs about 26 GB (.venv; the uv cache shares its
# files by hard links) plus a few GB of Kit caches later. Leave others room: refuse below 60 GB free.
MIN_FREE_GB=60
free_gb="$(df --output=avail -BG "$DGR_WS" | tail -1 | tr -dc '0-9')"
if [[ ! -d "$DGR_REPO/.venv" && "$free_gb" -lt "$MIN_FREE_GB" ]]; then
  echo "only ${free_gb} GB free on the shared disk (need ${MIN_FREE_GB}); not installing" >&2
  exit 1
fi

echo "== 3/4 uv sync --locked --extra isaacsim --extra wandb (first time: about 25 GB download, ${free_gb} GB free)"
uv sync --locked --extra isaacsim --extra wandb

echo "== 4/4 Isaac Sim patch"
bash scripts/fix_isaacsim_fastfinder.sh

echo "== done"
uv run --no-sync python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), \
'visible GPUs', torch.cuda.device_count(), torch.cuda.get_device_name(0))"
df -h "$DGR_WS" | tail -1
du -sh "$DGR_WS" 2>/dev/null | tail -1

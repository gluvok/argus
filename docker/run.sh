#!/usr/bin/env bash
# Runs a command inside the argus-build:dev toolchain image with the repo at
# /work. The cargo registry and target/ live in named volumes, so host files
# stay clean and rebuilds are incremental. Every cargo call must pass --locked.
#
# Build the image first:
#   docker build --platform linux/arm64 -f docker/Dockerfile --target test -t argus-build:dev .
# Usage:
#   docker/run.sh cargo test --locked --workspace
#   docker/run.sh docker/verify.sh
set -euo pipefail

if [[ $# -eq 0 ]]; then
  echo "usage: docker/run.sh <command> [args...]" >&2
  exit 2
fi

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${ARGUS_BUILD_IMAGE:-argus-build:dev}"
# Separate checkouts (git worktrees) building at the same time must not share
# one target/ volume, since every checkout is mounted at the same /work path.
TARGET_VOLUME="${ARGUS_TARGET_VOLUME:-argus-cargo-target}"

TTY=()
if [[ -t 0 && -t 1 ]]; then
  TTY=(-t)
fi

exec docker run --rm -i ${TTY[@]+"${TTY[@]}"} \
  --platform linux/arm64 \
  --mount "type=bind,source=${REPO},target=/work" \
  --mount "type=volume,source=argus-cargo-registry,target=/usr/local/cargo/registry" \
  --mount "type=volume,source=${TARGET_VOLUME},target=/work/target" \
  --env CARGO_TERM_COLOR="${CARGO_TERM_COLOR:-auto}" \
  --workdir /work \
  "${IMAGE}" "$@"

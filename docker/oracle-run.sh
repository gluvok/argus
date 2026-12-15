#!/usr/bin/env bash
# Oracle runner: two-phase, least-privilege docker runs for model export/checks.
#
#   docker/oracle-run.sh prefetch   phase 1: network ON, repo read-only, scratch rw
#   docker/oracle-run.sh export     phase 2: network NONE, repo read-only, models/ + scratch rw
#   docker/oracle-run.sh            both phases (prefetch, then export)
#
# Build first: docker build --platform linux/arm64 -f docker/oracle.Dockerfile -t argus-oracle .
# Scratch dir (host) defaults to a per-user dir outside the repo; override with ORACLE_SCRATCH.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${ORACLE_IMAGE:-argus-oracle}"
SCRATCH="${ORACLE_SCRATCH:-${TMPDIR:-/tmp}/argus-oracle-scratch}"
IMAGE_PATH="tests/images/4.jpg"

mkdir -p "$SCRATCH"
SCRATCH="$(cd "$SCRATCH" && pwd)"

COMMON=(
  --rm
  --platform linux/arm64
  --read-only
  --tmpfs /tmp:rw,size=512m
  --mount "type=bind,source=${REPO},target=/src,readonly"
  --mount "type=bind,source=${SCRATCH},target=/scratch"
  --env HOME=/tmp
  --env YOLO_CONFIG_DIR=/tmp/ultralytics
  --workdir /src
)

phase1_prefetch() {
  # Network ON: only this phase talks to the internet.
  docker run "${COMMON[@]}" \
    --cap-drop ALL --security-opt no-new-privileges \
    "$IMAGE" python -I tools/oracle/prefetch_yolo26n.py models/manifest.toml /scratch
}

phase2_export() {
  # Network NONE: the .pt is unpickled here, so it must have passed the sha256 check.
  docker run "${COMMON[@]}" \
    --network none \
    --cap-drop ALL --security-opt no-new-privileges \
    --mount "type=bind,source=${REPO}/models,target=/src/models" \
    --env YOLO_AUTOINSTALL=False \
    --env YOLO_OFFLINE=1 \
    --env YOLO_VERBOSE=False \
    "$IMAGE" python -I tools/oracle/export_yolo26n.py \
      models/manifest.toml /scratch /src/models yolo26n_openvino_model "$IMAGE_PATH"
}

case "${1:-all}" in
  prefetch) phase1_prefetch ;;
  export)   phase2_export ;;
  all)      phase1_prefetch; phase2_export ;;
  *) echo "usage: $0 [prefetch|export|all]" >&2; exit 2 ;;
esac

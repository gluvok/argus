#!/usr/bin/env bash
# Oracle runner: two-phase, least-privilege docker runs for model export/checks.
#
#   docker/oracle-run.sh prefetch   phase 1: network ON, repo read-only, scratch rw
#   docker/oracle-run.sh export     phase 2: network NONE, repo read-only, models/ + scratch rw
#   docker/oracle-run.sh            both phases (prefetch, then export)
#
# Argus golden oracles (never touch models/yolo26n.onnx):
#   docker/oracle-run.sh argus-prefetch  network ON: Fast-ALPR + RapidOCR model files into scratch
#   docker/oracle-run.sh argus-record    network NONE: record G = crates/anpr/tests/golden
#   docker/oracle-run.sh argus           both (prefetch, then record)
# ORACLE_GOLDEN_DIR overrides the output dir (the determinism check writes elsewhere).
# ORACLE_PREFETCH_ARGS / ORACLE_RECORD_ARGS pass extra flags to prefetch_argus.py
# (e.g. --allow-unlisted) / record_argus.py (e.g. --limit 3 for a quick trial).
# The argus phases run as the calling user and mount only the paths each one needs.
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
GOLDEN="${ORACLE_GOLDEN_DIR:-${REPO}/crates/anpr/tests/golden}"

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

# Argus phases: no whole-repo mount; each mount is read-only unless noted.
ARGUS_BASE=(
  --rm
  --platform linux/arm64
  --read-only
  --user "$(id -u):$(id -g)"
  --cap-drop ALL
  --security-opt no-new-privileges
  --tmpfs /tmp:rw,size=512m
  --mount "type=bind,source=${REPO}/tools/oracle,target=/src/tools/oracle,readonly"
  --mount "type=bind,source=${REPO}/models/manifest.toml,target=/src/models/manifest.toml,readonly"
  --mount "type=bind,source=${SCRATCH},target=/scratch"
  --env HOME=/scratch/home
  --env PYTHONHASHSEED=0
)

argus_prefetch() {
  # Network ON: only this phase talks to the internet. Scratch is the only writable mount.
  mkdir -p "$SCRATCH/home" "$SCRATCH/rapidocr"
  # shellcheck disable=SC2086  # ORACLE_PREFETCH_ARGS is a space-separated flag list
  docker run "${ARGUS_BASE[@]}" --workdir /src \
    "$IMAGE" python -I tools/oracle/prefetch_argus.py models/manifest.toml /scratch ${ORACLE_PREFETCH_ARGS:-}
}

argus_record() {
  # Network NONE. Writable: the golden dir (/out), scratch, and tmpfs /work + /tmp.
  # /work is the cwd the app expects: yolo26n_openvino_model next to a writable .cache.
  mkdir -p "$GOLDEN" "$SCRATCH/home"
  local app_tree tests_tree
  app_tree="$(git -C "$REPO" rev-parse HEAD:app)"
  tests_tree="$(git -C "$REPO" rev-parse HEAD:tests)"
  # shellcheck disable=SC2086  # ORACLE_RECORD_ARGS is a space-separated flag list
  docker run "${ARGUS_BASE[@]}" \
    --network none \
    --tmpfs /work:rw,size=256m,mode=1777 \
    --mount "type=bind,source=${REPO}/app,target=/src/app,readonly" \
    --mount "type=bind,source=${REPO}/tests,target=/src/tests,readonly" \
    --mount "type=bind,source=${REPO}/models/yolo26n.onnx,target=/src/models/yolo26n.onnx,readonly" \
    --mount "type=bind,source=${REPO}/yolo26n_openvino_model,target=/work/yolo26n_openvino_model,readonly" \
    --mount "type=bind,source=${GOLDEN},target=/out" \
    --env YOLO_AUTOINSTALL=False \
    --env YOLO_OFFLINE=1 \
    --env YOLO_VERBOSE=False \
    --env "ARGUS_APP_TREE_SHA=${app_tree}" \
    --env "ARGUS_TESTS_TREE_SHA=${tests_tree}" \
    --workdir /work \
    "$IMAGE" python -I /src/tools/oracle/record_argus.py \
      --src /src --manifest /src/models/manifest.toml --scratch /scratch --out /out ${ORACLE_RECORD_ARGS:-}
}

case "${1:-all}" in
  prefetch) phase1_prefetch ;;
  export)   phase2_export ;;
  all)      phase1_prefetch; phase2_export ;;
  argus-prefetch) argus_prefetch ;;
  argus-record)   argus_record ;;
  argus)          argus_prefetch; argus_record ;;
  *) echo "usage: $0 [prefetch|export|all|argus-prefetch|argus-record|argus]" >&2; exit 2 ;;
esac

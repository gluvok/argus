#!/usr/bin/env bash
# The V loop: models present, format, lint (warnings are errors), test. Run
# inside the build image: docker/run.sh docker/verify.sh
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIFEST="${REPO}/models/manifest.toml"
MODELS_DIR="${ARGUS_MODELS_DIR:-${REPO}/models}"

# The model-backed tests (fast_alpr, rapidocr, http, parity) load every model
# in the manifest, and the third-party ones are not committed. Stop here with
# the fix instead of a wall of test failures.
check_models_present() {
  if [[ ! -f "$MANIFEST" ]]; then
    echo "verify: ${MANIFEST} is missing" >&2
    exit 1
  fi
  local listed=0
  local missing=()
  local file
  # The `file` of each [[model]] entry ([[upstream]] entries are not loaded).
  while IFS= read -r file; do
    listed=$((listed + 1))
    if [[ ! -f "${MODELS_DIR}/${file}" ]]; then
      missing+=("$file")
    fi
  done < <(awk '
    /^\[\[/ { in_model = ($0 == "[[model]]"); next }
    in_model && /^file[ \t]*=/ {
      value = $0
      sub(/^[^"]*"/, "", value)
      sub(/".*$/, "", value)
      print value
    }
  ' "$MANIFEST")
  if [[ "$listed" -eq 0 ]]; then
    echo "verify: no [[model]] entries found in ${MANIFEST}" >&2
    exit 1
  fi
  if [[ ${#missing[@]} -gt 0 ]]; then
    echo "verify: model file(s) missing from ${MODELS_DIR}: ${missing[*]}" >&2
    echo "verify: run scripts/fetch-models.sh" >&2
    exit 1
  fi
}

check_models_present
cargo fmt --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace

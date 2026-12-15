#!/usr/bin/env bash
# The V loop: format, lint (warnings are errors), test. Run inside the build
# image: docker/run.sh docker/verify.sh
set -euo pipefail

cargo fmt --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace

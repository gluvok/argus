# syntax=docker/dockerfile:1
# Argus Rust images (arm64, Debian 13 Trixie = Raspberry Pi OS glibc 2.41).
#
#   --target test     argus-build:dev, the toolchain image docker/run.sh uses
#   --target runtime  debian:trixie-slim + ffmpeg + ca-certificates + argus + models/
#
# Every base is pinned by digest (multi-arch index digest; --platform picks arm64).

# ---------------------------------------------------------------------------
# build: Rust toolchain + native build deps + verified ONNX Runtime + cargo-deny
# ---------------------------------------------------------------------------
FROM --platform=linux/arm64 rust:1.100.1-trixie@sha256:df62ac7989cb1de3fe91497ed50fdb5148534baafcb75bdabef0a5f7b965f7a2 AS build

# cmake + clang: aws-lc-sys (reqwest rustls) and the vendored libjpeg-turbo
# 3.1.0 that turbojpeg-sys builds from source (static; aarch64 NEON needs no
# NASM, `require-simd` fails the build if SIMD were ever dropped).
# xz-utils: ONNX Runtime archive. binutils: objdump for docker/check-glibc.sh.
RUN apt-get update \
 && apt-get install -y --no-install-recommends cmake clang xz-utils binutils \
 && rm -rf /var/lib/apt/lists/*

# Toolchain from rust-toolchain.toml, installed now so no container run ever
# downloads one.
COPY rust-toolchain.toml /tmp/toolchain/rust-toolchain.toml
RUN cd /tmp/toolchain \
 && rustup toolchain install \
 && cargo --version && cargo clippy --version && cargo fmt --version \
 && rm -rf /tmp/toolchain

# Static ONNX Runtime 1.31.0 for aarch64-unknown-linux-gnu: the exact archive
# ort-sys 2.0.0-rc.15 would download (URL + sha256 from its build/download/
# dist.tsv). Fetched here, verified, and linked via ORT_LIB_LOCATION; the
# `ort` crate is built without `download-binaries`, so a hash mismatch fails
# this layer and nothing is fetched at cargo time. The archive is a raw LZMA2
# stream (64 MiB dictionary) wrapping a tar; the sha256 covers the download.
ARG ORT_URL=https://cdn.pyke.io/0/pyke:ort-rs/ms@1.31.0/aarch64-unknown-linux-gnu.tar.lzma2
ARG ORT_SHA256=380c1b63eedf5671e7b39e4aa0f6c377ecc351c3a7b01ae708a707e73fb54709
RUN curl --proto '=https' --tlsv1.2 -fsSL -o /tmp/ort.tar.lzma2 "${ORT_URL}" \
 && echo "${ORT_SHA256}  /tmp/ort.tar.lzma2" | sha256sum -c - \
 && mkdir -p /opt/onnxruntime \
 && xz --format=raw --lzma2=dict=64MiB -dc /tmp/ort.tar.lzma2 | tar -x -C /opt/onnxruntime \
 && rm /tmp/ort.tar.lzma2 \
 && test -f /opt/onnxruntime/libonnxruntime.a
ENV ORT_LIB_LOCATION=/opt/onnxruntime

# cargo-deny (advisories/bans/sources gate), prebuilt release pinned by sha256.
ARG CARGO_DENY_VERSION=0.22.3
ARG CARGO_DENY_SHA256=7058ed596d0c395c793f8b9da2a5f9c1701bcf80988bead0e3774b30fc15b68d
RUN curl --proto '=https' --tlsv1.2 -fsSL -o /tmp/cargo-deny.tgz \
      "https://github.com/EmbarkStudios/cargo-deny/releases/download/${CARGO_DENY_VERSION}/cargo-deny-${CARGO_DENY_VERSION}-aarch64-unknown-linux-musl.tar.gz" \
 && echo "${CARGO_DENY_SHA256}  /tmp/cargo-deny.tgz" | sha256sum -c - \
 && tar -xzf /tmp/cargo-deny.tgz -C /tmp \
 && install -m 0755 "/tmp/cargo-deny-${CARGO_DENY_VERSION}-aarch64-unknown-linux-musl/cargo-deny" /usr/local/cargo/bin/cargo-deny \
 && rm -rf /tmp/cargo-deny.tgz "/tmp/cargo-deny-${CARGO_DENY_VERSION}-aarch64-unknown-linux-musl" \
 && cargo deny --version

# ---------------------------------------------------------------------------
# test: the argus-build:dev image. Source is bind-mounted at /work by run.sh.
# ---------------------------------------------------------------------------
FROM build AS test
WORKDIR /work

# ---------------------------------------------------------------------------
# release: builds the release binary from a source copy.
# ---------------------------------------------------------------------------
FROM build AS release
WORKDIR /src
COPY Cargo.toml Cargo.lock rust-toolchain.toml clippy.toml ./
COPY crates ./crates
COPY models/manifest.toml ./models/manifest.toml
RUN --mount=type=cache,id=argus-cargo-registry,target=/usr/local/cargo/registry \
    --mount=type=cache,id=argus-release-target,target=/src/target \
    cargo build --locked --release -p argus \
 && install -m 0755 target/release/argus /usr/local/bin/argus

# ---------------------------------------------------------------------------
# runtime: what runs on the Pi (Raspberry Pi OS Trixie equivalent).
# ---------------------------------------------------------------------------
FROM --platform=linux/arm64 debian:trixie-slim@sha256:8aa5a7bf5a1955bddbe7d74fcdd0b91ab30e74362a8b73af672b0481b35b44a0 AS runtime
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg ca-certificates \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --system --uid 10001 --no-create-home --shell /usr/sbin/nologin argus
COPY --from=release /usr/local/bin/argus /usr/local/bin/argus
# The source files may be 0600 (mktemp) and the process runs as uid 10001, so the
# models must be world-readable. `a=rX`, not `0444`: with an octal mode BuildKit
# also strips the x bit from the directories, which then cannot be entered.
# (Symbolic modes need a recent Dockerfile frontend; the `syntax=docker/dockerfile:1`
# line at the top pulls the current 1.x one, as `RUN --mount` above already needs.)
COPY --chmod=a=rX models/ /opt/argus/models/
WORKDIR /opt/argus
ENV ARGUS_MODELS_DIR=/opt/argus/models
USER argus
EXPOSE 8000
ENTRYPOINT ["/usr/local/bin/argus"]

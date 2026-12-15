# Oracle image: reproducible Python/ultralytics environment used to export and
# check models. Source is NOT copied in; it is bind-mounted read-only at /src
# by docker/oracle-run.sh, so the venv lives outside /src.
FROM --platform=linux/arm64 python:3.14-trixie@sha256:40c1ebb9cd00eeb3d5d741f460f7dadeda104d878ea6ee80d3168273e37096f5

ARG UV_VERSION=0.11.29
RUN pip install --no-cache-dir "uv==${UV_VERSION}"

ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    PATH="/opt/venv/bin:${PATH}" \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /build
COPY pyproject.toml uv.lock ./

# The lock resolves PyPI torch for linux, which drags in the CUDA 13 stack
# (45 nvidia-*/cuda-* entries, many GB). The oracle is CPU-only, so install
# everything from the lock with hashes EXCEPT torch, torchvision, triton and
# nvidia-*/cuda-* (nvidia-ml-py is kept: tiny pure-Python NVML bindings that
# ultralytics declares as a dependency). torch and torchvision then come from
# the PyTorch CPU index; the PyPI torchvision wheel links libtorch_cuda and
# fails to load against CPU torch.
RUN uv venv /opt/venv \
 && uv export --frozen --all-groups --no-emit-project --format requirements.txt \
      | awk '/^[A-Za-z0-9]/ { skip = ($0 ~ /^((torch|torchvision|triton)(==| )|(nvidia|cuda)-)/ && $0 !~ /^nvidia-ml-py/) } !skip' \
      > /tmp/requirements.txt \
 && ! grep -E '^((torch|torchvision|triton)(==| )|(nvidia|cuda)-)' /tmp/requirements.txt | grep -vq '^nvidia-ml-py' \
 && uv pip install --python /opt/venv/bin/python --require-hashes --no-deps -r /tmp/requirements.txt

# torch 2.15.0 is the version pinned in uv.lock. torchvision 0.29.2 (the lock's
# version) has no CPU wheel on the PyTorch index (newest is 0.29.1), so the
# nearest published CPU build is used. Both wheels are pinned by the sha256 the
# index publishes for them; the lock does not hash them.
ARG TORCH_VERSION=2.15.0
ARG TORCH_CPU_SHA256=01bdc7d291e3f6b5c03cf72d8a1718a5012d9fad5f380e67b563b0a76592055a
ARG TORCHVISION_VERSION=0.29.1
ARG TORCHVISION_CPU_SHA256=192a46d1ccb8118810cef0c3852d90f4ba5160bfcb09c674062d3753b9b97719
RUN grep -A1 "^name = \"torch\"$" uv.lock | grep -q "version = \"${TORCH_VERSION}\"" \
 && printf '%s\n' \
      "torch==${TORCH_VERSION}+cpu --hash=sha256:${TORCH_CPU_SHA256}" \
      "torchvision==${TORCHVISION_VERSION}+cpu --hash=sha256:${TORCHVISION_CPU_SHA256}" > /tmp/torch.txt \
 && uv pip install --python /opt/venv/bin/python --require-hashes --no-deps \
      --index-url https://download.pytorch.org/whl/cpu -r /tmp/torch.txt

# Build-time guards: CPU-only torch, torchvision ops load (ultralytics NMS uses
# torchvision.ops.nms), consistent deps, no CUDA packages.
RUN python -c "import torch, torchvision; assert not torch.cuda.is_available(); b = torch.rand(4, 4).sort(1).values; keep = torchvision.ops.nms(b, torch.rand(4), 0.5); assert keep.numel() > 0; print('torch', torch.__version__, 'torchvision', torchvision.__version__, 'nms ok')" \
 && uv pip check --python /opt/venv/bin/python \
 && ! uv pip list --python /opt/venv/bin/python | grep -Ei '^(nvidia-|cuda-)' | grep -vi '^nvidia-ml-py' \
 && python -c "import ultralytics, onnx, onnxslim, openvino, onnxruntime; print('ultralytics', ultralytics.__version__)"

WORKDIR /src

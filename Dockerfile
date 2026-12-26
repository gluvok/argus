FROM ghcr.io/astral-sh/uv:python3.14-trixie-slim
WORKDIR /app
# Compiled here once, or every new container would compile all packages again at its first start.
ENV PATH=/app/.venv/bin:$PATH UV_COMPILE_BYTECODE=1
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-cache
COPY yolo26n_openvino_model ./yolo26n_openvino_model
COPY app ./app
# 0.0.0.0 inside the container only: argus.container publishes it on 127.0.0.1.
CMD ["fastapi", "run", "--host", "0.0.0.0"]

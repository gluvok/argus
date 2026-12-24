FROM ghcr.io/astral-sh/uv:python3.14-trixie-slim
WORKDIR /app
ENV PATH=/app/.venv/bin:$PATH
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-cache
COPY yolo26n_openvino_model ./yolo26n_openvino_model
COPY app ./app
# Bake in the Fast-ALPR models; warm-up returns False instead of raising, hence the assert.
RUN python -c "from app.services.detector import VehicleDetector as v; from app.services.ocr import warm_up_ocr as w; assert v.warm_up() and w()"
# 0.0.0.0 inside the container only: argus.container publishes it on 127.0.0.1.
CMD ["fastapi", "run", "--host", "0.0.0.0"]

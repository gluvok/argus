"""Application lifecycle management and model pre-warming."""

import asyncio
import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.core import constants
from app.core.logging import logger
from app.services.detector import VehicleDetector
from app.services.ocr import warm_up_ocr


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    """Manage application lifecycle: configure env, init semaphore, and warm up AI models."""
    yolo_dir = os.path.abspath(constants.YOLO_CONFIG_DIR)
    os.makedirs(yolo_dir, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = yolo_dir
    os.environ.setdefault("CI", "true")

    app.state.inference_semaphore = asyncio.Semaphore(constants.MAX_CONCURRENT_INFERENCES)

    logger.info(f"Starting {constants.PROJECT_NAME} v{constants.VERSION}...")
    try:
        VehicleDetector.warm_up()
        warm_up_ocr()
        logger.info("AI models initialized, pre-warmed, and verified successfully.")
    except (RuntimeError, ValueError, OSError, AttributeError, ImportError) as exc:
        logger.warning(f"Non-fatal warning warming models during startup: {exc}")

    yield
    logger.info(f"Shutting down {constants.PROJECT_NAME}...")

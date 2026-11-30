"""Application lifecycle management and model pre-warming."""

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.core import constants
from app.core.logging import logger
from app.services.detector import VehicleDetector
from app.services.ocr import warm_up_ocr


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    """Manage application lifecycle: init semaphore and warm up AI models."""
    app.state.inference_semaphore = asyncio.Semaphore(constants.MAX_CONCURRENT_INFERENCES)

    logger.info(f"Starting {constants.PROJECT_NAME} v{constants.VERSION}...")
    try:
        detector_ok = VehicleDetector.warm_up()
        ocr_ok = warm_up_ocr()
        if detector_ok and ocr_ok:
            logger.info("AI models initialized, pre-warmed, and verified successfully.")
        else:
            logger.warning(f"Non-fatal: model warm-up incomplete (detector={detector_ok}, ocr={ocr_ok}).")
    except (RuntimeError, ValueError, OSError, AttributeError, ImportError) as exc:
        logger.warning(f"Non-fatal warning warming models during startup: {exc}")

    yield
    logger.info(f"Shutting down {constants.PROJECT_NAME}...")

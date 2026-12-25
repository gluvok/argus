"""Application lifecycle management and model pre-warming."""

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.core import constants
from app.core.logging import logger
from app.services.warmup import warm_up_models


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    """Manage application lifecycle: init semaphore and warm up AI models."""
    app.state.inference_semaphore = asyncio.Semaphore(constants.MAX_CONCURRENT_INFERENCES)

    logger.info(f"Starting {constants.PROJECT_NAME} v{constants.VERSION}...")
    if warm_up_models():
        logger.info("AI models initialized, pre-warmed, and verified successfully.")
    else:
        logger.warning("Non-fatal: model warm-up incomplete.")

    yield
    logger.info(f"Shutting down {constants.PROJECT_NAME}...")

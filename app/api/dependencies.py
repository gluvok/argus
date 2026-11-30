"""FastAPI dependencies for request handling and concurrency throttling."""

import asyncio
from typing import Annotated

from fastapi import Depends, Request


def get_semaphore(request: Request) -> asyncio.Semaphore:
    """Return application-scoped asyncio semaphore limiting concurrent AI pipeline executions."""
    return request.app.state.inference_semaphore


type InferenceSemaphore = Annotated[asyncio.Semaphore, Depends(get_semaphore)]

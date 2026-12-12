"""FastAPI app factory. Run: uv run uvicorn app.main:app --reload --app-dir apps/api"""

from __future__ import annotations

import asyncio
import contextlib
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.limits import RateLimit
from app.api.routes import router
from app.api.service import Service
from app.config import REPO_ROOT

PURGE_EVERY_S = 6 * 3600


async def _purge_loop(service: Service) -> None:
    while True:
        await asyncio.to_thread(service.purge_expired)
        await asyncio.sleep(PURGE_EVERY_S)


def create_app(service: Service | None = None, **service_kw: Any) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if service is None:  # the real server, not a test: keys come from .env (never logged)
            load_dotenv(REPO_ROOT / ".env")
        app.state.service = service or Service(**service_kw)
        purge = asyncio.create_task(_purge_loop(app.state.service))
        yield
        purge.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await purge

    app = FastAPI(title="CircuitSight API", version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        # FRONTEND_ORIGINS: comma-separated, e.g. the Vercel URL in prod
        allow_origins=[
            o.strip()
            for o in os.environ.get("FRONTEND_ORIGINS", "http://localhost:3000").split(",")
            if o.strip()
        ],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    # a class behind one school IP must fit; the total caps the LLM bill
    app.state.upload_limit = RateLimit(per_client=60, total=300, window_s=600)
    app.state.tutor_limit = RateLimit(per_client=200, total=1000, window_s=600)
    app.include_router(router)
    return app


app = create_app()

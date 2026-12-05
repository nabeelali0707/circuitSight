"""FastAPI app factory. Run: uv run uvicorn app.main:app --reload --app-dir apps/api"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.api.service import Service


def create_app(service: Service | None = None, **service_kw: Any) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.service = service or Service(**service_kw)
        yield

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
    app.include_router(router)
    return app


app = create_app()

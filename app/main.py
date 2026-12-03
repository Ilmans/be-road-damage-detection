from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

import app.models  # noqa: F401
from app.api.routes import router
from app.database import Base, engine
from app.storage import STORAGE_ROOT, ensure_storage_directories
from segmentation import load_model


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    ensure_storage_directories()
    Base.metadata.create_all(bind=engine)
    app.state.model = load_model()
    yield
    engine.dispose()


app = FastAPI(
    title="Road Damage Detection API",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
app.include_router(router)
ensure_storage_directories()
app.mount("/storage", StaticFiles(directory=STORAGE_ROOT), name="storage")

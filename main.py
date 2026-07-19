import asyncio
import logging
import os

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from core import settings, job_manager
from routers import process_router, stream_router, result_router

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger("dar.backend")


@asynccontextmanager
async def lifespan(app: FastAPI):
    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
    logger.info("DAR backend ready. Upload dir: %s", settings.UPLOAD_DIR)

    async def _evict_loop():
        while True:
            await asyncio.sleep(120)
            job_manager.evict_expired(settings.JOB_TTL_SECONDS)

    evict_task = asyncio.create_task(_evict_loop())
    yield
    evict_task.cancel()


app = FastAPI(
    title="DAR — Dynamic Ad Replacement API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(process_router, tags=["Pipeline"])
app.include_router(stream_router, tags=["Stream"])
app.include_router(result_router, tags=["Result"])


@app.get("/health", tags=["Health"])
async def health():
    return {"status": "ok"}

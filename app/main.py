"""
FastAPI entry point for the Beaver Text-to-SQL API.

Run locally:
    uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
"""

from dotenv import load_dotenv

from app.config import PROJECT_ROOT

# Load .env before any cached settings / imports read secrets
load_dotenv(PROJECT_ROOT / ".env", override=True)

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.api.routes import router
from app.logging_config import setup_logging, get_logger
from app.services.schema_loader import data_store

setup_logging()
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Pre-load Beaver schemas on startup so first request is faster."""
    try:
        data_store.load()
        logger.info("startup_complete", extra={"detail": "Beaver data loaded"})
    except FileNotFoundError as e:
        logger.warning(
            "startup_data_missing",
            extra={"error": str(e), "hint": "python scripts/download_beaver_data.py"},
        )
    yield


app = FastAPI(
    title="Beaver Text-to-SQL API",
    description="Enterprise text-to-SQL microservice using the BEAVER benchmark dataset.",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(router)


@app.get("/")
def root():
    return {
        "service": "Beaver Text-to-SQL API",
        "docs": "/docs",
        "endpoints": ["POST /retrieve", "POST /generate-sql", "POST /benchmark", "GET /health"],
    }


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=400, content={"detail": exc.errors()})


@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    logger.error("unhandled_error", extra={"path": request.url.path, "error": str(exc)})
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})

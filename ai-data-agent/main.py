"""FastAPI entry point. Run with:  uvicorn main:app --reload"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from api import routes_agent, routes_dataset, routes_health
from config.settings import get_settings
from utils.errors import AppError

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(_: FastAPI):
    get_settings().ensure_dirs()
    yield


app = FastAPI(title="AI Data Analysis Agent", version="1.0.0", lifespan=lifespan)
app.include_router(routes_health.router)
app.include_router(routes_dataset.router)
app.include_router(routes_agent.router)


@app.exception_handler(AppError)
async def app_error_handler(_: Request, exc: AppError):
    return JSONResponse(status_code=exc.status_code, content={"error": exc.message})

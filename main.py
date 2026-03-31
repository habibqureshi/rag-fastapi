import asyncio
import time
import os
from fastapi import Depends, FastAPI, Request

from custom_logger import get_logger_no_request
from fastapi.middleware.cors import CORSMiddleware
from middleware.authentication_middleware import AuthenticationMiddleware
from middleware.authorization_middleware import AuthorizationMiddleware
from routers import user_router, auth_router, document_router
from dependencies.bearer import require_bearer_except_public_routes
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
from configs import CORS_ORIGINS
from database import init_db, close_db
from error_handling import (
    format_exception_short,
    setup_minimal_errors,
    register_unhandled_exception_handler,
)
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

setup_minimal_errors()

logger = get_logger_no_request(__name__)
limiter = Limiter(key_func=get_remote_address)


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_minimal_errors()
    try:
        await init_db()
    except Exception as e:
        get_logger_no_request("uvicorn.error").error(format_exception_short(e))
        os._exit(1)
    # Pre-warm embedder and vector store so first request doesn't block on model download
    try:
        from rag.config import get_vector_store
        logger.info("Pre-warming embedder and vector store (downloading models if needed)...")
        await asyncio.to_thread(get_vector_store)  # also loads embedder for dimension
        logger.info("Embedder and vector store ready.")
    except Exception as e:
        logger.warning("Pre-warm failed (first request will load models): %s", format_exception_short(e))
    yield
    await close_db()


app = FastAPI(
    title="FastAPI RAG backend",
    description="FastAPI RAG backend",
    version="0.1.0",
    contact={
        "name": "RAG",
        "url": "https://rag.com",
        "email": "info@rag.com",
    },
    license={"name": "MIT License"},
    lifespan=lifespan,
    swagger_ui_parameters={"defaultModelsExpandDepth": -1},
    dependencies=[Depends(require_bearer_except_public_routes)],
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(AuthenticationMiddleware)
app.add_middleware(AuthorizationMiddleware)
app.include_router(user_router.router)
app.include_router(auth_router.router)
app.include_router(document_router.router)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.time()
    response = await call_next(request)
    duration = time.time() - start
    logger.info(f"{request.method} {request.url.path} → {response.status_code} ({duration:.2f}s)")
    return response


@app.get("/health")
async def health(request: Request):
    logger.info("GET /health → 200 ok")
    return {"status": "ok"}


register_unhandled_exception_handler(app)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={
            "error": "Validation Error",
            "details": [
                {"field": error["loc"][1], "message": error["msg"]} for error in exc.errors()
            ],
        },
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8012,
        reload=True,
        log_level="info",
    )

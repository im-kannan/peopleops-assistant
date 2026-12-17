from time import perf_counter

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from loguru import logger
from starlette.requests import Request

from app.api.routes import invalid_request_body, router
from app.config import settings
from app.services.startup import lifespan

app = FastAPI(
    title="Veltrix PeopleOps Assistant",
    version="1.0.0",
    description="HR policy retrieval and employee leave assistance.",
    lifespan=lifespan,
)
app.include_router(router)
app.add_exception_handler(RequestValidationError, invalid_request_body)


@app.middleware("http")
async def log_request_duration(request: Request, call_next):
    started = perf_counter()
    status_code = 500
    response = None
    try:
        response = await call_next(request)
        status_code = response.status_code
        elapsed = perf_counter() - started
        response.headers["X-Process-Time"] = f"{elapsed:.3f}"
        return response
    finally:
        elapsed = perf_counter() - started
        if request.method == "POST" and request.url.path == "/chat":
            if (
                status_code == 504
                or elapsed > settings.CHAT_REQUEST_TIMEOUT_SECONDS
            ):
                logger.warning(
                    "HTTP request exceeded deadline: method={} path={} "
                    "status_code={} duration_seconds={:.3f} deadline_seconds={}.",
                    request.method,
                    request.url.path,
                    status_code,
                    elapsed,
                    settings.CHAT_REQUEST_TIMEOUT_SECONDS,
                )
            else:
                logger.info(
                    "HTTP request completed: method={} path={} status_code={} "
                    "duration_seconds={:.3f} deadline_seconds={}.",
                    request.method,
                    request.url.path,
                    status_code,
                    elapsed,
                    settings.CHAT_REQUEST_TIMEOUT_SECONDS,
                )
        else:
            logger.info(
                "HTTP request completed: method={} path={} status_code={} "
                "duration_seconds={:.3f}.",
                request.method,
                request.url.path,
                status_code,
                elapsed,
            )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        port=settings.API_PORT,
        host=settings.API_HOST,
        workers=settings.API_WORKERS,
    )

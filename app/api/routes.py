import asyncio

from fastapi import APIRouter, Header, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.api.chat import process_chat
from app.api.schemas import ChatRequest, ChatResponse
from app.config import settings

router = APIRouter()


async def invalid_request_body(
    _request: Request,
    _exc: RequestValidationError,
) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={"detail": "The request body is missing or invalid."},
    )


@router.get("/health")
async def health(request: Request) -> JSONResponse:
    if getattr(request.app.state, "ready", False):
        return JSONResponse(status_code=200, content={"status": "ok"})
    return JSONResponse(status_code=503, content={"status": "not_ready"})


@router.post("/chat", status_code=status.HTTP_200_OK, tags=["Chat"])
async def chat(
    payload: ChatRequest,
    request: Request,
    employee_id: str | None = Header(
        default=None,
        alias="X-Employee-Id",
        description="Authenticated Veltrix employee ID",
    ),
) -> ChatResponse:
    if not getattr(request.app.state, "ready", False):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The service is not ready.",
        )

    content_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if content_type != "application/json":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Content-Type must be application/json.",
        )
    if not employee_id or not employee_id.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="X-Employee-Id header is required.",
        )

    try:
        return await asyncio.wait_for(
            asyncio.to_thread(
                process_chat,
                payload,
                employee_id.strip(),
                request.app.state,
            ),
            timeout=settings.CHAT_REQUEST_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError as exc:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail=(
                "Chat processing exceeded the "
                f"{settings.CHAT_REQUEST_TIMEOUT_SECONDS}-second request deadline."
            ),
        ) from exc

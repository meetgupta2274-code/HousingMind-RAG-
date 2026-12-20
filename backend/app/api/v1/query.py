"""Question answering endpoints.

POST /api/v1/query         -> one JSON response when the answer is complete
POST /api/v1/query/stream  -> Server-Sent Events, the answer arrives token by token:
    event: filters  data: AppliedFilters
    event: stats    data: StatsResult | null
    event: sources  data: SourceListing[]
    event: token    data: {"text": "..."}      (many)
    event: done     data: {timings, usage, finish_reason, request_id}
    event: error    data: {code, message, request_id}   (instead of done, if it fails)
"""

import json
import logging
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Request
from pydantic import BaseModel
from sse_starlette import EventSourceResponse, ServerSentEvent

from app.core.errors import AppError, ServiceUnavailableError
from app.core.logging import request_id_var
from app.schemas.common import ErrorResponse
from app.schemas.query import QueryRequest, QueryResponse
from app.services.container import Services
from app.services.pipeline import QueryPipeline

logger = logging.getLogger(__name__)
router = APIRouter(tags=["query"])

_ERRORS: dict[int | str, dict[str, Any]] = {
    429: {"model": ErrorResponse, "description": "The AI service is rate limited"},
    502: {"model": ErrorResponse, "description": "The AI service failed"},
    503: {"model": ErrorResponse, "description": "A dependency is not available"},
}


def get_pipeline(request: Request) -> QueryPipeline:
    services: Services | None = request.app.state.services
    if services is None:
        raise ServiceUnavailableError("The service is starting or misconfigured. Try again soon.")
    return services.pipeline


def _jsonable(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    return value


@router.post("/query", response_model=QueryResponse, responses=_ERRORS)
async def query(body: QueryRequest, request: Request) -> QueryResponse:
    pipeline = get_pipeline(request)
    parts: dict[str, Any] = {}
    tokens: list[str] = []
    async for event in pipeline.run(body.question.strip()):
        if event.event == "token":
            tokens.append(event.data)
        else:
            parts[event.event] = event.data
    done = parts["done"]
    return QueryResponse(
        answer="".join(tokens),
        filters=parts["filters"],
        stats=parts["stats"],
        sources=parts["sources"],
        timings=done["timings"],
        usage=done["usage"],
        request_id=request_id_var.get(),
    )


@router.post(
    "/query/stream",
    responses={200: {"content": {"text/event-stream": {}}}, **_ERRORS},
    response_class=EventSourceResponse,
)
async def query_stream(body: QueryRequest, request: Request) -> EventSourceResponse:
    pipeline = get_pipeline(request)  # fail fast with a normal JSON error if not ready
    request_id = request_id_var.get()

    async def events() -> AsyncIterator[ServerSentEvent]:
        # the request id context var is not guaranteed inside the streaming task: set it again
        token = request_id_var.set(request_id)
        try:
            async for event in pipeline.run(body.question.strip()):
                if await request.is_disconnected():
                    logger.info("client disconnected, stopping")
                    return
                if event.event == "token":
                    data: Any = {"text": event.data}
                elif event.event == "done":
                    data = {**_jsonable(event.data), "request_id": request_id}
                else:
                    data = _jsonable(event.data)
                yield ServerSentEvent(data=json.dumps(data, ensure_ascii=False), event=event.event)
        except AppError as exc:
            yield _error_event(exc.code, exc.message, request_id)
        except Exception:
            logger.exception("stream failed")
            yield _error_event("internal_error", "Something went wrong.", request_id)
        finally:
            request_id_var.reset(token)

    # ping keeps proxies (Render, CloudFront) from closing a quiet connection
    return EventSourceResponse(
        events(), ping=15, headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )


def _error_event(code: str, message: str, request_id: str) -> ServerSentEvent:
    payload = {"code": code, "message": message, "request_id": request_id}
    return ServerSentEvent(data=json.dumps(payload), event="error")

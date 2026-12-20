"""Infrastructure endpoints, kept outside the versioned API so load balancers and
uptime monitors never need to change their URLs.

- GET/HEAD /health : liveness, the process is up. Cheap, touches nothing.
- GET      /ready  : readiness, all dependencies answer. 503 if any check fails.
"""

from fastapi import APIRouter, Request, Response

from app import __version__
from app.core.config import Settings
from app.core.readiness import Readiness
from app.schemas.common import HealthResponse, ReadyResponse

router = APIRouter(tags=["infra"])


@router.api_route("/health", methods=["GET", "HEAD"], response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse()


@router.get(
    "/ready",
    response_model=ReadyResponse,
    responses={503: {"model": ReadyResponse, "description": "A dependency is not ready"}},
)
async def ready(request: Request, response: Response) -> ReadyResponse:
    readiness: Readiness = request.app.state.readiness
    settings: Settings = request.app.state.settings
    checks = await readiness.run()
    all_ok = all(result.ok for result in checks.values())
    if not all_ok:
        response.status_code = 503
    return ReadyResponse(
        status="ready" if all_ok else "not_ready",
        version=__version__,
        environment=settings.environment,
        checks=checks,
    )

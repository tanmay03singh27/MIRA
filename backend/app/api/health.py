from fastapi import APIRouter

from backend.app.api.deps import ServiceDep
from backend.app.schemas import Health

router = APIRouter(tags=["status"])


@router.get("/health", response_model=Health)
def health(service: ServiceDep):
    models = service.registry.statuses()
    return {"status": "ok" if all(m["status"] == "ready" for m in models) else "degraded", "models": models}

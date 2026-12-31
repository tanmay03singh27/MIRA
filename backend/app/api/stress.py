from fastapi import APIRouter, Request

from backend.app.api.deps import RESPONSES, ServiceDep, in_pool
from backend.app.schemas import StressInput, StressPrediction

router = APIRouter(tags=["stress"], responses=RESPONSES)


@router.post("/predict/stress", response_model=StressPrediction)
async def predict_stress(request: Request, service: ServiceDep, scores: StressInput):  # type: ignore[valid-type]
    return await in_pool(request, lambda: service.stress(scores.model_dump()))  # type: ignore[attr-defined]

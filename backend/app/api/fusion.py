from typing import Annotated

from fastapi import APIRouter, File, Form, Request, UploadFile
from pydantic import ValidationError

from backend.app.api.deps import RESPONSES, ServiceDep, Threshold, in_pool, read_upload
from backend.app.errors import InvalidInput, describe_validation
from backend.app.schemas import CombinedPrediction, StressInput

router = APIRouter(tags=["combined"], responses=RESPONSES)


@router.post("/predict/combined", response_model=CombinedPrediction)
async def predict_combined(
    request: Request,
    service: ServiceDep,
    image: Annotated[UploadFile | None, File()] = None,
    audio: Annotated[UploadFile | None, File()] = None,
    stress: Annotated[str | None, Form(description="JSON object with the same fields as /predict/stress")] = None,
    uncertain_threshold: Threshold = None,
    disagreement_threshold: Threshold = None,
):
    if image is None and audio is None and stress is None:
        raise InvalidInput("Send at least one of: image, audio, stress.")
    scores = None
    if stress is not None:
        try:
            scores = StressInput.model_validate_json(stress).model_dump()
        except ValidationError as exc:
            raise InvalidInput(describe_validation(exc.errors())) from exc
    s = service.settings
    photo = await read_upload(image, s.max_image_bytes, "image") if image else None
    sound = await read_upload(audio, s.max_audio_bytes, "audio") if audio else None
    return await in_pool(request, lambda: service.combined(photo, sound, scores, uncertain_threshold, disagreement_threshold))

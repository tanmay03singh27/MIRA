from typing import Annotated

from fastapi import APIRouter, File, Request, UploadFile

from backend.app.api.deps import RESPONSES, ServiceDep, Threshold, in_pool, read_upload
from backend.app.schemas import VoicePrediction

router = APIRouter(tags=["voice"], responses=RESPONSES)


@router.post("/predict/voice", response_model=VoicePrediction)
async def predict_voice(request: Request, service: ServiceDep, audio: Annotated[UploadFile, File()], uncertain_threshold: Threshold = None):
    data = await read_upload(audio, service.settings.max_audio_bytes, "audio")
    return await in_pool(request, lambda: service.voice(data, uncertain_threshold))

from typing import Annotated, Literal

from fastapi import APIRouter, File, Form, Request, UploadFile

from backend.app.api.deps import RESPONSES, ServiceDep, Threshold, in_pool, read_upload
from backend.app.schemas import FaceExplanation, FacePrediction

router = APIRouter(tags=["face"], responses=RESPONSES)
Emotion = Literal["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]


@router.post("/predict/face", response_model=FacePrediction)
async def predict_face(request: Request, service: ServiceDep, image: Annotated[UploadFile, File()], uncertain_threshold: Threshold = None):
    data = await read_upload(image, service.settings.max_image_bytes, "image")
    return await in_pool(request, lambda: service.face(data, uncertain_threshold))


@router.post("/explain/face", response_model=FaceExplanation)
async def explain_face(request: Request, service: ServiceDep, image: Annotated[UploadFile, File()], label: Annotated[Emotion | None, Form()] = None):
    data = await read_upload(image, service.settings.max_image_bytes, "image")
    return await in_pool(request, lambda: service.explain_face(data, label))

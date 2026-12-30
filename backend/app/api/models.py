from dataclasses import asdict

from fastapi import APIRouter

from backend.app.api.deps import ServiceDep
from backend.app.ml.stress import FEATURES
from backend.app.schemas import ModelsInfo

router = APIRouter(tags=["status"])


@router.get("/models", response_model=ModelsInfo)
def models(service: ServiceDep):
    """Manifest, measured metrics, the stress form's fields, and the active limits."""
    s = service.settings
    statuses = {m["id"]: m for m in service.registry.statuses()}
    return {
        "models": [{**e.spec, "status": statuses[i]["status"], "message": statuses[i]["message"]} for i, e in service.registry.entries.items()],
        "metrics": service.metrics(),
        "stress_features": [asdict(f) for f in FEATURES],
        "limits": {
            "image_bytes": s.max_image_bytes,
            "audio_bytes": s.max_audio_bytes,
            "audio_seconds": s.max_audio_seconds,
            "min_audio_seconds": s.min_audio_seconds,
        },
        "thresholds": {"uncertain": s.uncertain_threshold, "disagreement": s.disagreement_threshold},
    }

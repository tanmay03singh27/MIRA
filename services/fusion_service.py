"""Transparent evidence aggregation; this is not a learned fusion model."""

def _usable(result):
    return bool(result) and not result.get("error")


def fuse_predictions(face_result=None, audio_result=None, tabular_result=None):
    """Present independent model outputs together without synthesizing a score."""
    evidence = []
    if _usable(face_result):
        evidence.append({"modality": "Facial image", "result": face_result["emotion"], "probabilities": face_result.get("probabilities")})
    if _usable(audio_result):
        evidence.append({"modality": "Audio", "result": audio_result["emotion"], "probabilities": audio_result.get("probabilities"), "decision_scores": audio_result.get("decision_scores")})
    if _usable(tabular_result):
        evidence.append({"modality": "Questionnaire", "result": tabular_result["predicted_class"], "probabilities": tabular_result.get("probabilities")})
    if evidence:
        summary = "Separate evidence sources available: " + "; ".join(f"{item['modality']}: {item['result']}" for item in evidence) + ". These outputs are not combined by a trained fusion model."
    else:
        summary = "No model output is available yet. Add trained models and valid inputs to view independent evidence."
    return {"facial_emotion": face_result if _usable(face_result) else None,
            "audio_emotion": audio_result if _usable(audio_result) else None,
            "mental_health_assessment": tabular_result if _usable(tabular_result) else None,
            "evidence": evidence, "evidence_summary": summary,
            "errors": [r["error"] for r in (face_result, audio_result, tabular_result) if r and r.get("error")]}

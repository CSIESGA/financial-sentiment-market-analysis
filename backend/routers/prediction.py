import logging
from fastapi import APIRouter, HTTPException
from backend.schemas import PredictRequest, PredictResponse
from backend.services.model_service import service, NAMES

router = APIRouter(prefix="/api")
logger = logging.getLogger(__name__)

@router.get("/models")
def models():
    return service.status()

@router.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    results, errors = [], {}
    for m in NAMES if request.model == "all" else [request.model]:
        try:
            results.append(service.predict(m, request.text))
        except FileNotFoundError:
            errors[m] = "Local model artifacts unavailable"
        except Exception:
            logger.exception("Model %s inference failed", m)
            errors[m] = "Model inference failed; check local server logs"
    if not results:
        raise HTTPException(503, detail=errors)
    return dict(results=results,errors=errors)

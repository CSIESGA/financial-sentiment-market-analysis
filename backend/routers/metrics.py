from fastapi import APIRouter, HTTPException
from backend.services import results_service as service

router = APIRouter(prefix="/api")

def safe_read(fn):
    try:
        return fn()
    except (OSError, ValueError, KeyError, TypeError):
        raise HTTPException(503, "Aggregate research results unavailable") from None

@router.get("/metrics/internal")
def internal():
    return safe_read(service.internal)

@router.get("/metrics/external")
def external():
    return safe_read(service.external)

@router.get("/overview")
def overview():
    return safe_read(service.overview)

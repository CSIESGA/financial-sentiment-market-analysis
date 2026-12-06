from fastapi import APIRouter
from backend.services import results_service
from .metrics import safe_read

router = APIRouter(prefix="/api/market")

@router.get("/summary")
def summary():
    return safe_read(results_service.market)

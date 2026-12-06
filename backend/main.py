from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from backend.routers import prediction, metrics, market

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
app = FastAPI(title="FinSent — Financial Sentiment Analytics", version="1.0", docs_url=None, redoc_url=None)
for router in (prediction.router, metrics.router, market.router):
    app.include_router(router)

@app.get("/api/health")
def health():
    return {"status":"ok","mode":"local CPU / offline"}

@app.get("/", include_in_schema=False)
def index():
    return FileResponse(FRONTEND / "index.html")

for asset in ("css","js"):
    app.mount("/" + asset, StaticFiles(directory=FRONTEND / asset), name=asset)

@app.get("/docs", include_in_schema=False)
def docs():
    return FileResponse(FRONTEND / "api-docs.html")

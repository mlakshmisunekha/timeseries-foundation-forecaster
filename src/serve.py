"""
serve.py
FastAPI inference server for Chronos forecaster with Prometheus metrics.

Usage:
    python src/serve.py --model models/chronos-finetuned
"""

import argparse
import os
import time
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from prometheus_fastapi_instrumentator import Instrumentator
from prometheus_client import Counter, Histogram
from pydantic import BaseModel

from forecaster import Forecaster
from anomaly import detect_anomalies

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_forecaster: Forecaster | None = None

ANOMALY_COUNTER = Counter("anomaly_detections_total", "Total anomalies detected")
FORECAST_LATENCY = Histogram("forecast_latency_seconds", "Forecast request latency")


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _forecaster
    model_path = os.environ.get("MODEL_PATH", "models/chronos-finetuned")
    _forecaster = Forecaster(model_path)
    yield


app = FastAPI(title="Timeseries Foundation Forecaster", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
Instrumentator().instrument(app).expose(app)   # /metrics endpoint


class ForecastRequest(BaseModel):
    series: list[float]
    horizon: int = 14
    confidence_levels: list[int] = [80, 95]
    dates: list[str] | None = None
    detect_anomalies_in_history: bool = False


@app.post("/forecast")
async def forecast(req: ForecastRequest):
    if _forecaster is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    if len(req.series) < 4:
        raise HTTPException(status_code=400, detail="Need at least 4 data points")

    start = time.time()
    result = _forecaster.forecast(req.series, req.horizon)
    FORECAST_LATENCY.observe(time.time() - start)

    response = {
        "forecast_horizon": req.horizon,
        "forecasts": result.to_dict(dates=req.dates),
        "anomalies_in_history": [],
    }

    if req.detect_anomalies_in_history and len(req.series) > 64:
        anomalies = detect_anomalies(req.series, _forecaster, dates=req.dates)
        ANOMALY_COUNTER.inc(len(anomalies))
        response["anomalies_in_history"] = anomalies

    return response


@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": _forecaster is not None}


if __name__ == "__main__":
    import uvicorn
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/chronos-finetuned")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    os.environ["MODEL_PATH"] = args.model
    uvicorn.run("serve:app", host="0.0.0.0", port=args.port, reload=False)

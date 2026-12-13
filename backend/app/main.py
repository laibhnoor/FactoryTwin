"""FactoryTwin AI - prediction API.

Run locally:   uvicorn app.main:app --reload --port 8000
Interactive docs: http://localhost:8000/docs
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .ml import ModelService, OP_COLS, SENSOR_COLS

service: ModelService | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global service
    service = ModelService(fd=os.getenv("FD", "FD001"))
    service.fleet()          # warm the cache so the first dashboard load is instant
    yield


app = FastAPI(title="FactoryTwin AI", version="1.0.0",
              description="Predictive maintenance API: remaining useful life, uncertainty, anomaly detection "
                          "and explanations for turbofan engines (NASA C-MAPSS).",
              lifespan=lifespan)

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# ------------------------------------------------------------------ schemas
class CycleReading(BaseModel):
    cycle: int = Field(..., ge=1)
    os1: float
    os2: float
    os3: float
    s1: float; s2: float; s3: float; s4: float; s5: float; s6: float; s7: float
    s8: float; s9: float; s10: float; s11: float; s12: float; s13: float; s14: float
    s15: float; s16: float; s17: float; s18: float; s19: float; s20: float; s21: float


class PredictRequest(BaseModel):
    engine_id: int = 0
    readings: list[CycleReading] = Field(..., min_length=1,
                                         description="Sensor history of one engine, one item per cycle")


# ------------------------------------------------------------------ endpoints
@app.get("/api/health", tags=["system"])
def health():
    return {"status": "ok", "dataset": service.fd if service else None}


@app.get("/api/config", tags=["system"])
def config():
    """Sensors, thresholds, maintenance policy and model comparison metrics."""
    return service.config()


@app.get("/api/fleet", tags=["fleet"])
def fleet(status: Optional[str] = Query(None, description="CRITICAL, WARNING, WATCH or HEALTHY")):
    """Status of every engine in the fleet, sorted by risk (lowest RUL lower bound first)."""
    engines = service.fleet()["engines"]
    if status:
        engines = [e for e in engines if e["status"] == status.upper()]
    engines = sorted(engines, key=lambda e: e["rul_lower"])
    counts = {s: sum(e["status"] == s for e in service.fleet()["engines"])
              for s in ["CRITICAL", "WARNING", "WATCH", "HEALTHY"]}
    return {"dataset": service.fd, "counts": counts, "engines": engines}


@app.get("/api/engines/{engine_id}", tags=["fleet"])
def engine(engine_id: int):
    """Full detail for one engine: prediction, interval, explanation, health-index and sensor history."""
    data = service.fleet()
    raw = data["test"][data["test"].unit == engine_id]
    if raw.empty:
        raise HTTPException(404, f"Engine {engine_id} not found")
    return service.analyse(raw, data["truth"], detail=True)[0]


@app.post("/api/predict", tags=["prediction"])
def predict(req: PredictRequest, detail: bool = False):
    """Predict RUL, interval, status and explanation for a NEW engine from its raw sensor history."""
    df = pd.DataFrame([r.model_dump() for r in req.readings])
    if df.cycle.duplicated().any():
        raise HTTPException(422, "Duplicate cycle numbers in readings")
    df.insert(0, "unit", req.engine_id)
    df = df[["unit", "cycle"] + OP_COLS + SENSOR_COLS]
    return service.analyse(df, detail=detail)[0]

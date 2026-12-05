"""REST API serving the registered flood-warning classifier."""

import datetime as dt
import json
import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse, RedirectResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field, model_validator

from flood.inference import load_predictor, required_history
from flood.monitoring import (
    EXCEPTIONS,
    LATENCY,
    MODEL_INFO,
    MODEL_LOADED,
    PREDICTIONS,
    PROBABILITY,
    REQUESTS,
    DriftMonitor,
    RetrainTrigger,
)

VERSION = "2.0.0"


class JsonFormatter(logging.Formatter):
    def format(self, record):
        message = record.getMessage()
        try:
            payload = json.loads(message)
        except ValueError:
            payload = {"message": message}
        if not isinstance(payload, dict):
            payload = {"message": message}
        return json.dumps(
            {
                "time": dt.datetime.fromtimestamp(record.created, dt.timezone.utc).isoformat(),
                "level": record.levelname,
                "logger": record.name,
                **payload,
            }
        )


def configure_logging():
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger("flood")
    root.handlers[:] = [handler]
    root.setLevel(os.environ.get("LOG_LEVEL", "INFO"))
    root.propagate = False


log = logging.getLogger("flood.api")


class Observation(BaseModel):
    date: dt.date
    discharge: float = Field(ge=0, le=150000, description="River discharge (m³/s)")
    rainfall: float = Field(ge=0, le=2000, description="Daily rainfall (mm)")
    temperature: float = Field(ge=220, le=340, description="2 m air temperature (K)")
    soil_moisture: float = Field(ge=0, le=1, description="Topsoil moisture (m³/m³)")


class PredictRequest(BaseModel):
    reach_id: str = Field(examples=["indus_kotri"])
    date: Optional[dt.date] = Field(
        None,
        description="Issue date to forecast from, using the bundled observation archive.",
        examples=["2022-08-25"],
    )
    observations: Optional[list[Observation]] = Field(
        None,
        max_length=400,
        description="Your own consecutive daily observations, ending on the issue date.",
    )

    @model_validator(mode="after")
    def one_source(self):
        if self.date is not None and self.observations is not None:
            raise ValueError("Provide either date or observations, not both")
        return self


def settings_monitor(reference):
    trigger = RetrainTrigger(
        repository=os.environ.get("RETRAIN_GITHUB_REPOSITORY"),
        token=os.environ.get("RETRAIN_GITHUB_TOKEN"),
        cooldown_seconds=float(os.environ.get("RETRAIN_COOLDOWN_HOURS", "24")) * 3600,
    )
    return DriftMonitor(
        reference["drift"]["profile"],
        window=int(os.environ.get("DRIFT_WINDOW", "500")),
        min_samples=int(os.environ.get("DRIFT_MIN_SAMPLES", "50")),
        check_every=int(os.environ.get("DRIFT_CHECK_EVERY", "25")),
        psi_threshold=float(os.environ.get("DRIFT_PSI_THRESHOLD", "0.2")),
        share_threshold=float(os.environ.get("DRIFT_SHARE_THRESHOLD", "0.5")),
        trigger=trigger,
    )


def create_app(loader=load_predictor, monitor_factory=settings_monitor):
    configure_logging()

    @asynccontextmanager
    async def lifespan(app):
        app.state.started = time.time()
        app.state.predictor = None
        app.state.monitor = None
        app.state.load_error = None
        try:
            predictor = loader()
            app.state.predictor = predictor
            app.state.monitor = monitor_factory(predictor.bundle["reference"])
            MODEL_LOADED.set(1)
            MODEL_INFO.info({key: str(value) for key, value in predictor.metadata.items()})
            log.info(json.dumps({"event": "model_loaded", **predictor.metadata}))
        except Exception as error:
            MODEL_LOADED.set(0)
            app.state.load_error = str(error)
            log.error(json.dumps({"event": "model_load_failed", "error": str(error)}))
        yield

    app = FastAPI(
        title="Sindh–Punjab Flood Warning API",
        version=VERSION,
        description="Forecasts whether Indus river discharge will exceed the GloFAS 2-year "
        "return-period threshold 3–7 days ahead at Taunsa, Guddu, Sukkur and Kotri.",
        lifespan=lifespan,
    )
    log_path = os.environ.get("PREDICTION_LOG_PATH")

    @app.middleware("http")
    async def observe(request: Request, call_next):
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        except Exception:
            route = request.scope.get("route")
            EXCEPTIONS.labels(getattr(route, "path", "unmatched")).inc()
            raise
        finally:
            elapsed = time.perf_counter() - start
            route = request.scope.get("route")
            endpoint = getattr(route, "path", "unmatched")
            REQUESTS.labels(request.method, endpoint, str(status)).inc()
            LATENCY.labels(request.method, endpoint).observe(elapsed)
            if endpoint != "/metrics":
                log.info(
                    json.dumps(
                        {
                            "event": "request",
                            "method": request.method,
                            "path": request.url.path,
                            "endpoint": endpoint,
                            "status": status,
                            "latency_ms": round(elapsed * 1000, 2),
                        }
                    )
                )

    def predictor_or_503(request):
        predictor = request.app.state.predictor
        if predictor is None:
            raise HTTPException(503, f"Model unavailable: {request.app.state.load_error}")
        return predictor

    @app.get("/", include_in_schema=False)
    def root():
        return RedirectResponse("/docs")

    @app.get("/health")
    def health(request: Request):
        predictor = request.app.state.predictor
        body = {
            "status": "ok" if predictor else "unavailable",
            "model_loaded": predictor is not None,
            "model": predictor.metadata if predictor else None,
            "error": request.app.state.load_error,
            "uptime_seconds": round(time.time() - request.app.state.started, 1),
            "api_version": VERSION,
        }
        return JSONResponse(body, status_code=200 if predictor else 503)

    @app.get("/model")
    def model(request: Request):
        predictor = predictor_or_503(request)
        return {
            **predictor.metadata,
            "estimator": type(getattr(predictor.model, "estimator", predictor.model)).__name__,
            "decision_threshold": predictor.decision_threshold,
            "features": predictor.features,
            "horizons_days": predictor.options["horizons"],
            "required_history_days": required_history(predictor.options),
        }

    @app.get("/reaches")
    def reaches(request: Request):
        predictor = predictor_or_503(request)
        result = []
        for reach in predictor.bundle["reference"]["reaches"]:
            first, last = predictor.archive_range(reach["id"])
            result.append(
                {
                    **reach,
                    "flood_threshold_m3s": round(predictor.thresholds[reach["id"]], 3),
                    "archive_first_issue_date": first,
                    "archive_last_issue_date": last,
                }
            )
        return result

    @app.get("/reaches/{reach_id}/history")
    def history(
        request: Request,
        reach_id: str,
        start: Optional[dt.date] = Query(None),
        end: Optional[dt.date] = Query(None),
    ):
        predictor = predictor_or_503(request)
        if reach_id not in predictor.thresholds:
            raise HTTPException(404, f"Unknown reach: {reach_id}")
        rows = predictor.history[predictor.history.reach_id == reach_id]
        if start:
            rows = rows[rows.date >= pd.Timestamp(start)]
        if end:
            rows = rows[rows.date <= pd.Timestamp(end)]
        rows = rows.assign(date=rows.date.dt.strftime("%Y-%m-%d"))
        return {
            "reach_id": reach_id,
            "flood_threshold_m3s": predictor.thresholds[reach_id],
            "observations": rows.drop(columns="reach_id").to_dict(orient="records"),
        }

    @app.post("/predict")
    def predict(request: Request, body: PredictRequest):
        predictor = predictor_or_503(request)
        if body.reach_id not in predictor.thresholds:
            raise HTTPException(
                422, f"Unknown reach_id; choose one of {sorted(predictor.thresholds)}"
            )
        start = time.perf_counter()
        if body.observations is not None:
            history_frame = pd.DataFrame([item.model_dump() for item in body.observations])
            history_frame["date"] = pd.to_datetime(history_frame.date)
            if history_frame.date.duplicated().any():
                raise HTTPException(422, "Observations contain duplicate dates")
            source = "request"
        else:
            issue = body.date
            if issue is None:
                issue = dt.date.fromisoformat(predictor.archive_range(body.reach_id)[1])
            try:
                history_frame = predictor.archived(body.reach_id, issue)
            except LookupError as error:
                raise HTTPException(404, str(error))
            source = "archive"
        try:
            result, features = predictor.predict(body.reach_id, history_frame)
        except ValueError as error:
            raise HTTPException(422, str(error))
        for item in result["forecasts"]:
            PREDICTIONS.labels(
                body.reach_id, str(item["horizon_days"]), str(item["warning"]).lower()
            ).inc()
            PROBABILITY.observe(item["probability"])
        request.app.state.monitor.observe(features.iloc[0].to_dict())
        result.update(
            input_source=source,
            model={
                key: predictor.metadata.get(key)
                for key in ["source", "name", "version", "stage", "run_id"]
                if predictor.metadata.get(key) is not None
            },
        )
        event = {
            "event": "prediction",
            "reach_id": body.reach_id,
            "issue_date": result["issue_date"],
            "input_source": source,
            "warning": result["warning"],
            "probabilities": [item["probability"] for item in result["forecasts"]],
            "model_version": predictor.metadata.get("version"),
            "inference_ms": round((time.perf_counter() - start) * 1000, 2),
        }
        log.info(json.dumps(event))
        if log_path:
            path = Path(log_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a") as stream:
                stream.write(
                    json.dumps({**event, "features": features.iloc[0].to_dict()}) + "\n"
                )
        return result

    @app.get("/monitoring/drift")
    def drift(request: Request):
        predictor_or_503(request)
        report = request.app.state.monitor.report()
        report["retraining_trigger_configured"] = getattr(
            request.app.state.monitor.trigger, "configured", False
        )
        return report

    @app.get("/metrics", include_in_schema=False)
    def metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()

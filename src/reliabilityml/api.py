import pandas as pd
import math
import logging
import sqlite3
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.exception_handlers import http_exception_handler
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, field_validator, model_validator
from starlette.exceptions import HTTPException as StarletteHTTPException
from reliabilityml import config
from reliabilityml.model_runtime import get_model, loaded_model_identity
from reliabilityml.monitoring_contract import event_provenance
from reliabilityml.monitoring import initialize_storage, record_prediction

from reliabilityml.features import SENSORS
from reliabilityml.inference import predict_endpoint_rul
from reliabilityml.dashboard_data import router as dashboard_router
from reliabilityml.dashboard_evidence import router as evidence_router
from reliabilityml.dashboard_monitoring import router as monitoring_router

logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app):
    config.get_api_key()
    config.get_v2_db_path()
    yield


app = FastAPI(title="ReliabilityML FD001", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
app.include_router(dashboard_router)
app.include_router(evidence_router)
app.include_router(monitoring_router)
STATIC = Path(__file__).with_name("static")
PUBLIC_GET_PATHS = frozenset(("/health", "/dashboard", "/dashboard/app.js", "/dashboard/style.css"))


def reject(request: Request, status: int, category: str, detail: str):
    request.state.error_category = category
    raise HTTPException(status_code=status, detail=detail)


@app.middleware("http")
async def identify_request(request: Request, call_next):
    request.state.request_id = uuid4().hex
    request.state.error_category = "none"
    try:
        if request.method == "GET" and request.url.path in PUBLIC_GET_PATHS:
            response = await call_next(request)
        else:
            try:
                key = config.get_api_key()
            except ValueError:
                request.state.error_category = "configuration_unavailable"
                response = JSONResponse(status_code=503, content={"detail": "Service configuration unavailable"})
            else:
                credentials = request.headers.getlist("x-api-key")
                if (len(credentials) != 1
                        or config.API_KEY_PATTERN.fullmatch(credentials[0]) is None
                        or not secrets.compare_digest(credentials[0], key)):
                    request.state.error_category = "unauthorized"
                    response = JSONResponse(status_code=401, content={"detail": "Unauthorized"})
                else:
                    try:
                        config.get_v2_db_path()
                    except (ValueError, OSError):
                        request.state.error_category = "configuration_unavailable"
                        response = JSONResponse(status_code=503, content={"detail": "Service configuration unavailable"})
                    else:
                        response = await call_next(request)
    except Exception:
        request.state.error_category = "internal_error"
        response = JSONResponse(status_code=500, content={"detail": "Internal server error"})
    response.headers["X-Request-ID"] = request.state.request_id
    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Content-Security-Policy"] = (
        "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
        "img-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'"
    )
    category = request.state.error_category
    if category == "none" and response.status_code >= 400:
        category = "http_error"
    logger.info(
        "request_complete request_id=%s status=%s category=%s",
        request.state.request_id, response.status_code, category,
    )
    return response


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, error: RequestValidationError):
    # Pydantic's default response may echo input values or attacker-chosen keys.
    request.state.error_category = "invalid_input"
    return JSONResponse(status_code=422, content={"detail": "Invalid request"})


@app.exception_handler(StarletteHTTPException)
async def http_error(request: Request, error: StarletteHTTPException):
    # FastAPI reports undecodable request bytes as 400 rather than a validation
    # error. Keep malformed prediction input consistent with the 422 contract.
    if error.status_code == 400 and request.url.path == "/predict":
        request.state.error_category = "invalid_input"
        return JSONResponse(status_code=422, content={"detail": "Invalid request"})
    return await http_exception_handler(request, error)


class Observation(BaseModel):
    cycle: int = Field(gt=0)
    setting_1: float
    setting_2: float
    sensors: dict[str, float]

    @field_validator("cycle", mode="before")
    @classmethod
    def reject_boolean_cycle(cls, value):
        if isinstance(value, bool):
            raise ValueError("Cycle must be an integer")
        return value


class PredictionRequest(BaseModel):
    engine_id: int = Field(gt=0)
    history: list[Observation] = Field(
        min_length=1,
        description=(
            "Observations ordered by consecutive cycles 1..N. Default maximum: "
            "512; configured with RELIABILITYML_MAX_HISTORY_SIZE."
        ),
    )

    @field_validator("engine_id", mode="before")
    @classmethod
    def reject_boolean_engine_id(cls, value):
        if isinstance(value, bool):
            raise ValueError("Engine ID must be an integer")
        return value

    @model_validator(mode="before")
    @classmethod
    def limit_history(cls, value):
        """Bound work before validating individual observations.

        Deliberately stricter than V1: oversized and unordered histories are
        rejected; cycles must arrive as 1..N rather than being silently sorted.
        Boolean identifiers/cycles are rejected instead of coercing True to 1.
        """
        try:
            limit = config.get_max_history_size()
        except (ValueError, TypeError):
            raise HTTPException(status_code=503, detail="Service configuration unavailable")
        if isinstance(value, dict) and isinstance(value.get("history"), list):
            if len(value["history"]) > limit:
                raise ValueError("History exceeds configured observation limit")
        return value


def available_model(request: Request):
    try:
        model = get_model()
        if not callable(getattr(model, "predict", None)):
            raise TypeError("Model does not support prediction")
        return model
    except Exception:
        reject(request, 503, "model_unavailable", "Model unavailable")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/dashboard", include_in_schema=False)
def dashboard_shell():
    return FileResponse(STATIC / "index.html", media_type="text/html")


@app.get("/dashboard/app.js", include_in_schema=False)
def dashboard_script():
    return FileResponse(STATIC / "app.js", media_type="application/javascript")


@app.get("/dashboard/style.css", include_in_schema=False)
def dashboard_styles():
    return FileResponse(STATIC / "style.css", media_type="text/css")


@app.get("/ready")
def ready(request: Request):
    """Load the configured model once, then reuse the inference cache.

    Verifies model loading and the prediction interface, without running a
    prediction. Failed loads remain retryable, as in V1.
    """
    available_model(request)
    try:
        initialize_storage(config.get_v2_db_path())
    except (sqlite3.Error, OSError, ValueError):
        reject(request, 503, "persistence_unavailable", "Prediction persistence unavailable")
    return {"status": "ready"}


@app.post("/predict")
def predict(request: PredictionRequest, http_request: Request):
    rows = []
    expected_sensors = set(SENSORS)

    for expected_cycle, observation in enumerate(request.history, start=1):
        if observation.cycle != expected_cycle:
            reject(
                http_request, 422, "invalid_input",
                "Cycles must be ordered, unique and consecutive from 1",
            )
        if set(observation.sensors) != expected_sensors:
            reject(
                http_request, 422, "invalid_input",
                f"Each observation needs exactly these sensors: {SENSORS}",
            )

        values = (
            observation.setting_1,
            observation.setting_2,
            *observation.sensors.values(),
        )
        if not all(math.isfinite(value) for value in values):
            reject(
                http_request, 422, "invalid_input",
                "Settings and sensor readings must be finite",
            )

        rows.append(
            {
                "engine_id": request.engine_id,
                "cycle": observation.cycle,
                "setting_1": observation.setting_1,
                "setting_2": observation.setting_2,
                **observation.sensors,
            }
        )

    history = pd.DataFrame(rows)
    model = available_model(http_request)
    try:
        prediction = predict_endpoint_rul(history, model)
        if not math.isfinite(prediction):
            raise ValueError("Non-finite prediction")
    except Exception:
        reject(
            http_request, 500, "inference_failed", "Prediction failed",
        )

    result = {
        "engine_id": request.engine_id,
        "observed_cycle": int(history["cycle"].max()),
        "predicted_rul_cycles": round(prediction, 2),
    }

    endpoint = history.loc[history["cycle"].idxmax()]
    endpoint_inputs = {
        name: float(endpoint[name])
        for name in ("setting_1", "setting_2", *SENSORS)
    }
    try:
        record_prediction(
            config.get_v2_db_path(),
            engine_id=result["engine_id"],
            observed_cycle=result["observed_cycle"],
            predicted_rul_cycles=result["predicted_rul_cycles"],
            model_uri=config.get_model_uri("unset"),
            endpoint_inputs=endpoint_inputs,
            provenance=event_provenance(loaded_model_identity(model)),
        )
    except (sqlite3.Error, OSError, ValueError):
        reject(http_request, 503, "persistence_unavailable", "Prediction persistence unavailable")

    return result

# Internal FastAPI RPC endpoint
from __future__ import annotations

from contextlib import asynccontextmanager
import os
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
import pandas as pd
from pydantic import BaseModel, Field
from sqlalchemy.exc import OperationalError, SQLAlchemyError

from .analytics import AnalyticsConfig, ReadOnlyAnalyticsRunner, ReportingGrantsError
from .forecast import ForecastConfig, FreqType, ModelChoice, forecast_series
from .sql_validator import SQLValidationError, allowed_views_from_env


class QueryRequest(BaseModel):
    sql: str = Field(..., min_length=1, description="Read-only SQL SELECT statement")
    params: dict[str, Any] = Field(default_factory=dict, description="Bind parameters for SQL")


class SeriesPoint(BaseModel):
    unique_id: str
    ds: str
    y: float


class ForecastRequest(BaseModel):
    sql: str | None = Field(
        default=None,
        description="Optional read-only SQL query returning columns: unique_id, ds, y",
    )
    params: dict[str, Any] = Field(default_factory=dict)
    series: list[SeriesPoint] = Field(
        default_factory=list,
        description="Direct time-series rows if not sourcing via read-only SQL",
    )
    horizon: int = Field(default=14, ge=1, le=365)
    freq: FreqType = Field(default="D")
    n_windows: int = Field(default=4, ge=0, le=24)
    step_size: int = Field(default=7, ge=1, le=90)
    min_train_size: int = Field(default=30, ge=5, le=2000)
    model_choice: ModelChoice = Field(default="auto")
    random_state: int = Field(default=42)


def _build_runner_from_env() -> ReadOnlyAnalyticsRunner:
    dsn = os.environ.get("REPORTING_DB_DSN", "").strip()
    if not dsn:
        raise RuntimeError("REPORTING_DB_DSN environment variable is required.")

    timeout_sec = float(os.environ.get("QUERY_TIMEOUT_SECONDS", "15"))
    max_rows = int(os.environ.get("MAX_ROWS", "5000"))
    dialect = os.environ.get("REPORTING_DB_DIALECT", "postgres").strip().lower()
    allowed = allowed_views_from_env(os.environ.get("ALLOWED_ANALYTICS_VIEWS"))

    cfg = AnalyticsConfig(
        reporting_db_dsn=dsn,
        statement_timeout_ms=int(timeout_sec * 1000),
        max_rows=max_rows,
        dialect=dialect,
        allowed_relations=allowed,
    )
    return ReadOnlyAnalyticsRunner(cfg)


@asynccontextmanager
async def lifespan(app: FastAPI):
    runner = _build_runner_from_env()
    app.state.analytics_runner = runner
    try:
        yield
    finally:
        runner.close()


app = FastAPI(
    title="CEO Analytics & Forecast Worker",
    version="1.0.0",
    lifespan=lifespan,
)


@app.exception_handler(SQLValidationError)
async def handle_sql_validation_error(_request: Request, exc: SQLValidationError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(exc), "error": "sql_validation_error"})


@app.exception_handler(ReportingGrantsError)
async def handle_grants_error(_request: Request, exc: ReportingGrantsError) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": str(exc), "error": "reporting_grants_error"})


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "analytics_forecast_worker"}


# Routes are plain `def` so FastAPI runs them in its threadpool: DB calls and model fitting
# block, and must not freeze the event loop (including /health).
@app.post("/query")
def run_query(payload: QueryRequest) -> dict[str, Any]:
    runner: ReadOnlyAnalyticsRunner = app.state.analytics_runner
    try:
        result = runner.run_query(payload.sql, params=payload.params)
        return result.to_dict()
    except OperationalError as exc:
        msg = str(exc).lower()
        if "statement timeout" in msg or "canceling statement due to statement timeout" in msg:
            raise HTTPException(status_code=504, detail="Analytics query timed out.") from exc
        raise HTTPException(status_code=502, detail="Reporting database connection error.") from exc
    except SQLAlchemyError as exc:
        raise HTTPException(status_code=400, detail=f"Database query error: {exc}") from exc


@app.post("/forecast")
def run_forecast(payload: ForecastRequest) -> dict[str, Any]:
    runner: ReadOnlyAnalyticsRunner = app.state.analytics_runner
    source: dict[str, Any] | None = None
    referenced_relations: list[str] = []

    try:
        if payload.sql:
            df, validated, truncated = runner.run_query_to_dataframe(payload.sql, params=payload.params)
            referenced_relations = list(validated.referenced_relations)
            # Everything the orchestrator needs to write the SQL audit log entry
            source = {
                "sql_hash": validated.sql_hash,
                "executed_sql": validated.sql,
                "referenced_relations": referenced_relations,
                "enforced_limit": validated.enforced_limit,
                "row_count": int(len(df)),
                "truncated": truncated,
            }
        elif payload.series:
            df = pd.DataFrame([pt.model_dump() for pt in payload.series])
        else:
            raise HTTPException(
                status_code=400,
                detail="Provide either a read-only 'sql' query or non-empty 'series' points.",
            )

        fc_cfg = ForecastConfig(
            horizon=payload.horizon,
            freq=payload.freq,
            n_windows=payload.n_windows,
            step_size=payload.step_size,
            min_train_size=payload.min_train_size,
            model_choice=payload.model_choice,
            random_state=payload.random_state,
        )
        results = forecast_series(df, config=fc_cfg)
        return {
            "source_sql_hash": source["sql_hash"] if source else None,
            "source_query": source,
            "referenced_relations": referenced_relations,
            "series_forecasts": [r.to_dict() for r in results],
        }
    except (HTTPException, SQLValidationError, ReportingGrantsError):
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OperationalError as exc:
        msg = str(exc).lower()
        if "statement timeout" in msg or "canceling statement due to statement timeout" in msg:
            raise HTTPException(status_code=504, detail="Forecast source query timed out.") from exc
        raise HTTPException(status_code=502, detail="Reporting database error during forecast.") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Forecast execution failed: {exc}") from exc

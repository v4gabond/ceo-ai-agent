from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from typing import Any, Iterator
import uuid

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.pool import NullPool


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _to_json_str(value: Any) -> str:
    return json.dumps(value if value is not None else {}, default=str)


def _normalize_uuid(value: str | uuid.UUID | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, uuid.UUID):
        return str(value)
    cleaned = str(value).strip()
    if not cleaned:
        return None
    return str(uuid.UUID(cleaned))


def _normalize_sha256(value: str | None) -> str | None:
    if not value:
        return None
    cleaned = value.strip().lower()
    return cleaned if len(cleaned) == 64 else None


@dataclass(frozen=True)
class AuditRepoConfig:
    postgres_dsn: str
    statement_timeout_ms: int = 10_000


class CEORepository:
    """Persistence repository for agent runs, SQL audits, forecasts, and HITL approvals."""

    def __init__(self, config: AuditRepoConfig, engine: Engine | None = None) -> None:
        self.config = config
        self._owns_engine = engine is None
        self.engine: Engine = engine or create_engine(
            config.postgres_dsn,
            poolclass=NullPool,
            future=True,
        )

    def close(self) -> None:
        if self._owns_engine:
            self.engine.dispose()

    @contextmanager
    def _tx(self) -> Iterator[Connection]:
        with self.engine.connect() as conn:
            with conn.begin():
                timeout_ms = max(100, int(self.config.statement_timeout_ms))
                conn.execute(text(f"SET LOCAL statement_timeout = {timeout_ms}"))
                yield conn

    # ------------------------------------------------------------------
    # 1. agent_runs
    # ------------------------------------------------------------------
    def create_agent_run(
        self,
        requested_by: str,
        workflow_type: str,
        prompt_summary: str | None = None,
        orchestrator_model: str | None = None,
        policy_version: str = "v1",
        metadata_json: dict[str, Any] | None = None,
        run_id: str | uuid.UUID | None = None,
    ) -> str:
        resolved_id = _normalize_uuid(run_id) or str(uuid.uuid4())
        sql = text(
            """
            INSERT INTO public.agent_runs (
                run_id,
                requested_by,
                workflow_type,
                status,
                prompt_summary,
                orchestrator_model,
                policy_version,
                metadata_json,
                started_at
            )
            VALUES (
                CAST(:run_id AS UUID),
                :requested_by,
                :workflow_type,
                'running',
                :prompt_summary,
                :orchestrator_model,
                :policy_version,
                CAST(:metadata_json AS JSONB),
                :started_at
            )
            RETURNING run_id::text
            """
        )
        with self._tx() as conn:
            row = conn.execute(
                sql,
                {
                    "run_id": resolved_id,
                    "requested_by": requested_by.strip().lower(),
                    "workflow_type": workflow_type.strip(),
                    "prompt_summary": prompt_summary,
                    "orchestrator_model": orchestrator_model,
                    "policy_version": policy_version.strip() or "v1",
                    "metadata_json": _to_json_str(metadata_json),
                    "started_at": _utc_now(),
                },
            ).first()
        return str(row[0]) if row else resolved_id

    def update_agent_run_status(
        self,
        run_id: str | uuid.UUID,
        status: str,
        error_message: str | None = None,
        metadata_patch: dict[str, Any] | None = None,
        complete: bool | None = None,
    ) -> None:
        norm_run_id = _normalize_uuid(run_id)
        if not norm_run_id:
            raise ValueError("Valid run_id is required.")

        terminal_statuses = {"completed", "failed", "rejected"}
        should_complete = complete if complete is not None else (status in terminal_statuses)
        completed_at = _utc_now() if should_complete else None

        sql = text(
            """
            UPDATE public.agent_runs
            SET
                status = :status,
                error_message = COALESCE(:error_message, error_message),
                metadata_json = CASE
                    WHEN CAST(:metadata_patch AS JSONB) = '{}'::jsonb THEN metadata_json
                    ELSE metadata_json || CAST(:metadata_patch AS JSONB)
                END,
                completed_at = COALESCE(:completed_at, completed_at)
            WHERE run_id = CAST(:run_id AS UUID)
            """
        )
        with self._tx() as conn:
            conn.execute(
                sql,
                {
                    "run_id": norm_run_id,
                    "status": status.strip(),
                    "error_message": error_message,
                    "metadata_patch": _to_json_str(metadata_patch),
                    "completed_at": completed_at,
                },
            )

    # ------------------------------------------------------------------
    # 2. sql_audit_logs
    # ------------------------------------------------------------------
    def log_sql_execution(
        self,
        sql_hash: str,
        executed_sql: str,
        enforced_limit: int,
        validation_passed: bool,
        run_id: str | uuid.UUID | None = None,
        referenced_relations: list[str] | tuple[str, ...] | None = None,
        row_count: int | None = None,
        truncated: bool = False,
        duration_ms: int | None = None,
        rejection_reason: str | None = None,
    ) -> str:
        norm_hash = _normalize_sha256(sql_hash)
        if not norm_hash:
            raise ValueError("sql_hash must be a 64-character hex SHA-256 digest.")
        if enforced_limit <= 0:
            raise ValueError("enforced_limit must be greater than 0.")

        relations = [str(r).strip().lower() for r in (referenced_relations or []) if str(r).strip()]
        norm_run_id = _normalize_uuid(run_id)

        sql = text(
            """
            INSERT INTO public.sql_audit_logs (
                run_id,
                sql_hash,
                executed_sql,
                referenced_relations,
                enforced_limit,
                row_count,
                truncated,
                duration_ms,
                validation_passed,
                rejection_reason,
                executed_at
            )
            VALUES (
                CAST(:run_id AS UUID),
                :sql_hash,
                :executed_sql,
                :referenced_relations,
                :enforced_limit,
                :row_count,
                :truncated,
                :duration_ms,
                :validation_passed,
                :rejection_reason,
                :executed_at
            )
            RETURNING sql_log_id::text
            """
        )
        with self._tx() as conn:
            row = conn.execute(
                sql,
                {
                    "run_id": norm_run_id,
                    "sql_hash": norm_hash,
                    "executed_sql": executed_sql,
                    "referenced_relations": relations,
                    "enforced_limit": int(enforced_limit),
                    "row_count": row_count,
                    "truncated": bool(truncated),
                    "duration_ms": duration_ms,
                    "validation_passed": bool(validation_passed),
                    "rejection_reason": rejection_reason,
                    "executed_at": _utc_now(),
                },
            ).first()
        return str(row[0])

    # ------------------------------------------------------------------
    # 3. forecast_runs & forecast_points
    # ------------------------------------------------------------------
    def save_forecast_run(
        self,
        unique_id: str,
        selected_model: str,
        freq: str,
        horizon: int,
        forecast_points: list[dict[str, Any]],
        run_id: str | uuid.UUID | None = None,
        source_sql_hash: str | None = None,
        backtests_json: list[dict[str, Any]] | dict[str, Any] | None = None,
    ) -> str:
        if not unique_id or not unique_id.strip():
            raise ValueError("unique_id is required.")
        if freq not in {"D", "W", "MS"}:
            raise ValueError(f"Unsupported forecast frequency '{freq}'.")
        if horizon <= 0:
            raise ValueError("horizon must be greater than 0.")

        norm_run_id = _normalize_uuid(run_id)
        norm_sql_hash = _normalize_sha256(source_sql_hash)
        backtests_payload = backtests_json if backtests_json is not None else []

        insert_run_sql = text(
            """
            INSERT INTO public.forecast_runs (
                run_id,
                unique_id,
                selected_model,
                freq,
                horizon,
                source_sql_hash,
                backtests_json,
                created_at
            )
            VALUES (
                CAST(:run_id AS UUID),
                :unique_id,
                :selected_model,
                :freq,
                :horizon,
                :source_sql_hash,
                CAST(:backtests_json AS JSONB),
                :created_at
            )
            RETURNING forecast_run_id::text
            """
        )

        insert_point_sql = text(
            """
            INSERT INTO public.forecast_points (
                forecast_run_id,
                step_index,
                ds,
                p10,
                p50,
                p90
            )
            VALUES (
                CAST(:forecast_run_id AS UUID),
                :step_index,
                CAST(:ds AS TIMESTAMPTZ),
                :p10,
                :p50,
                :p90
            )
            """
        )

        with self._tx() as conn:
            run_row = conn.execute(
                insert_run_sql,
                {
                    "run_id": norm_run_id,
                    "unique_id": unique_id.strip(),
                    "selected_model": selected_model.strip(),
                    "freq": freq,
                    "horizon": int(horizon),
                    "source_sql_hash": norm_sql_hash,
                    "backtests_json": _to_json_str(backtests_payload),
                    "created_at": _utc_now(),
                },
            ).first()
            forecast_run_id = str(run_row[0])

            for idx, pt in enumerate(forecast_points, start=1):
                step_index = int(pt.get("step_index") or idx)
                ds_val = pt["ds"]
                if isinstance(ds_val, datetime):
                    ds_param = ds_val.isoformat()
                else:
                    ds_param = str(ds_val)

                conn.execute(
                    insert_point_sql,
                    {
                        "forecast_run_id": forecast_run_id,
                        "step_index": step_index,
                        "ds": ds_param,
                        "p10": pt.get("p10"),
                        "p50": pt["p50"],
                        "p90": pt.get("p90"),
                    },
                )

        return forecast_run_id

    # ------------------------------------------------------------------
    # 4. hitl_approvals
    # ------------------------------------------------------------------
    def create_approval_request(
        self,
        action_type: str,
        action_payload: dict[str, Any],
        run_id: str | uuid.UUID | None = None,
        proposed_by: str = "ceo_orchestrator",
        rationale: str | None = None,
        expires_at: datetime | None = None,
    ) -> dict[str, Any]:
        norm_run_id = _normalize_uuid(run_id)
        sql = text(
            """
            INSERT INTO public.hitl_approvals (
                run_id,
                action_type,
                status,
                proposed_by,
                action_payload,
                rationale,
                expires_at,
                created_at
            )
            VALUES (
                CAST(:run_id AS UUID),
                :action_type,
                'pending',
                :proposed_by,
                CAST(:action_payload AS JSONB),
                :rationale,
                :expires_at,
                :created_at
            )
            RETURNING
                approval_id::text,
                run_id::text,
                action_type,
                status,
                proposed_by,
                action_payload,
                rationale,
                created_at
            """
        )
        with self._tx() as conn:
            row = conn.execute(
                sql,
                {
                    "run_id": norm_run_id,
                    "action_type": action_type.strip(),
                    "proposed_by": proposed_by.strip(),
                    "action_payload": _to_json_str(action_payload),
                    "rationale": rationale,
                    "expires_at": expires_at,
                    "created_at": _utc_now(),
                },
            ).mappings().first()

        assert row is not None
        return {
            "approval_id": row["approval_id"],
            "run_id": row["run_id"],
            "action_type": row["action_type"],
            "status": row["status"],
            "proposed_by": row["proposed_by"],
            "action_payload": row["action_payload"],
            "rationale": row["rationale"],
            "created_at": row["created_at"].isoformat() if row["created_at"] else None,
        }

    def list_pending_approvals(self, limit: int = 50) -> list[dict[str, Any]]:
        clamped = max(1, min(int(limit), 200))
        sql = text(
            """
            SELECT
                approval_id::text,
                run_id::text,
                action_type,
                status,
                proposed_by,
                action_payload,
                rationale,
                expires_at,
                created_at
            FROM public.hitl_approvals
            WHERE status = 'pending'
              AND (expires_at IS NULL OR expires_at > NOW())
            ORDER BY created_at ASC
            LIMIT :limit_val
            """
        )
        with self._tx() as conn:
            rows = conn.execute(sql, {"limit_val": clamped}).mappings().all()

        return [
            {
                "approval_id": r["approval_id"],
                "run_id": r["run_id"],
                "action_type": r["action_type"],
                "status": r["status"],
                "proposed_by": r["proposed_by"],
                "action_payload": r["action_payload"],
                "rationale": r["rationale"],
                "expires_at": r["expires_at"].isoformat() if r["expires_at"] else None,
                "created_at": r["created_at"].isoformat() if r["created_at"] else None,
            }
            for r in rows
        ]

    def get_approval(self, approval_id: str | uuid.UUID) -> dict[str, Any] | None:
        try:
            norm_approval_id = _normalize_uuid(approval_id)
        except ValueError:
            return None
        if not norm_approval_id:
            return None
        sql = text(
            """
            SELECT approval_id::text, run_id::text, action_type, status
            FROM public.hitl_approvals
            WHERE approval_id = CAST(:approval_id AS UUID)
            """
        )
        with self._tx() as conn:
            row = conn.execute(sql, {"approval_id": norm_approval_id}).mappings().first()
        return dict(row) if row else None

    def record_approval_decision(
        self,
        approval_id: str | uuid.UUID,
        decision: str,
        decided_by: str,
        decision_notes: str | None = None,
    ) -> dict[str, Any]:
        norm_approval_id = _normalize_uuid(approval_id)
        if not norm_approval_id:
            raise ValueError("Valid approval_id is required.")

        norm_decision = (decision or "").strip().lower()
        if norm_decision not in {"approved", "rejected"}:
            raise ValueError("decision must be 'approved' or 'rejected'.")
        if not decided_by or not decided_by.strip():
            raise ValueError("decided_by is required.")

        sql = text(
            """
            UPDATE public.hitl_approvals
            SET
                status = :status,
                decided_by = :decided_by,
                decision_notes = :decision_notes,
                decided_at = :decided_at
            WHERE approval_id = CAST(:approval_id AS UUID)
              AND status = 'pending'
            RETURNING
                approval_id::text,
                run_id::text,
                action_type,
                status,
                action_payload,
                decided_by,
                decision_notes,
                decided_at
            """
        )
        with self._tx() as conn:
            row = conn.execute(
                sql,
                {
                    "approval_id": norm_approval_id,
                    "status": norm_decision,
                    "decided_by": decided_by.strip().lower(),
                    "decision_notes": decision_notes,
                    "decided_at": _utc_now(),
                },
            ).mappings().first()

        if row is None:
            raise LookupError(f"Pending approval '{norm_approval_id}' not found or already decided.")

        return {
            "approval_id": row["approval_id"],
            "run_id": row["run_id"],
            "action_type": row["action_type"],
            "status": row["status"],
            "action_payload": row["action_payload"],
            "decided_by": row["decided_by"],
            "decision_notes": row["decision_notes"],
            "decided_at": row["decided_at"].isoformat() if row["decided_at"] else None,
        }

    def record_approval_execution(
        self,
        approval_id: str | uuid.UUID,
        succeeded: bool,
        execution_result: dict[str, Any],
    ) -> None:
        norm_approval_id = _normalize_uuid(approval_id)
        if not norm_approval_id:
            raise ValueError("Valid approval_id is required.")

        next_status = "executed" if succeeded else "execution_failed"
        sql = text(
            """
            UPDATE public.hitl_approvals
            SET
                status = :status,
                executed_at = :executed_at,
                execution_result = CAST(:execution_result AS JSONB)
            WHERE approval_id = CAST(:approval_id AS UUID)
              AND status = 'approved'
            """
        )
        with self._tx() as conn:
            conn.execute(
                sql,
                {
                    "approval_id": norm_approval_id,
                    "status": next_status,
                    "executed_at": _utc_now(),
                    "execution_result": _to_json_str(execution_result),
                },
            )

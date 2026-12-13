# FastAPI entrypoint

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import os
from typing import Any, Callable, Iterator, TypeVar
import uuid

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from .db_repo import AuditRepoConfig, CEORepository
from .graph import build_ceo_agent_graph, resume_approval_command
from .morning_brief import DailyMorningBriefBuilder
from .policies import (
    PolicyConfig,
    PolicyViolationError,
    WorkflowType,
    authorize_actor,
    policy_from_env,
)
from .schemas import ApprovalDecisionRequest, MorningBriefRequest, WorkflowRunRequest

# The only header the orchestrator trusts for identity. Caddy deletes any client-supplied copy
# and sets it from oauth2-proxy's verified session (see caddy/Caddyfile).
DEFAULT_IDENTITY_HEADER = "x-auth-request-email"

# Cap on draft follow-ups started from one morning brief (each may call the LLM)
MAX_BRIEF_DRAFTS = 5

T = TypeVar("T")


class NotAuthenticatedError(Exception):
    """The request carries no verified identity."""


class WorkflowExecutionError(RuntimeError):
    def __init__(self, run_id: str, message: str) -> None:
        super().__init__(message)
        self.run_id = run_id


def _to_libpq_dsn(dsn: str) -> str:
    """Convert SQLAlchemy psycopg DSNs (postgresql+psycopg://) to standard postgresql://."""
    cleaned = dsn.strip()
    for prefix in ("postgresql+psycopg://", "postgresql+psycopg2://", "postgres+psycopg://"):
        if cleaned.startswith(prefix):
            return "postgresql://" + cleaned[len(prefix) :]
    return cleaned


def _identity_header_name() -> str:
    return (os.environ.get("PROXY_IDENTITY_HEADER", "") or DEFAULT_IDENTITY_HEADER).strip().lower()


def _resolve_verified_actor(request: Request, policy: PolicyConfig) -> str:
    """Return the signed-in CEO's email from the trusted proxy header, or refuse the request."""
    email = (request.headers.get(_identity_header_name()) or "").strip().lower()
    if not email:
        raise NotAuthenticatedError("Not signed in: no verified identity from the authentication proxy.")
    return authorize_actor(email, policy)


async def _db(fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    """Run a blocking repository call in a worker thread so the event loop stays free."""
    return await asyncio.to_thread(fn, *args, **kwargs)


def _audited_queries(state: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Yield every read-only SQL execution recorded in a workflow state."""
    analytics = state.get("analytics_result")
    if isinstance(analytics, dict):
        yield analytics

    fc = state.get("forecast_result")
    if isinstance(fc, dict) and isinstance(fc.get("source_query"), dict):
        yield fc["source_query"]

    for block in (state.get("kpi_snapshot") or {}).values():
        if isinstance(block, dict):
            yield block

    brief = state.get("morning_brief")
    if isinstance(brief, dict):
        for block in (brief.get("kpis") or {}).values():
            if isinstance(block, dict):
                yield block


def _log_queries(repo: CEORepository, run_id: str, state: dict[str, Any]) -> None:
    for q in _audited_queries(state):
        if not q.get("sql_hash") or not q.get("executed_sql"):
            continue
        repo.log_sql_execution(
            sql_hash=q["sql_hash"],
            executed_sql=q["executed_sql"],
            enforced_limit=max(1, int(q.get("enforced_limit") or 1)),
            validation_passed=True,
            run_id=run_id,
            referenced_relations=q.get("referenced_relations") or [],
            row_count=q.get("row_count"),
            truncated=bool(q.get("truncated", False)),
            duration_ms=q.get("duration_ms"),
        )


def _persist_graph_artifacts(
    repo: CEORepository,
    run_id: str,
    state: dict[str, Any],
    policy_version: str,
) -> dict[str, Any] | None:
    """Persist SQL audit logs, forecast runs/points, and pending HITL approvals."""
    _log_queries(repo, run_id, state)

    fc = state.get("forecast_result")
    if isinstance(fc, dict):
        src_hash = fc.get("source_sql_hash")
        for s_fc in fc.get("series_forecasts") or []:
            repo.save_forecast_run(
                unique_id=s_fc["unique_id"],
                selected_model=s_fc["selected_model"],
                freq=s_fc["freq"],
                horizon=int(s_fc["horizon"]),
                forecast_points=s_fc.get("forecast") or [],
                run_id=run_id,
                source_sql_hash=src_hash,
                backtests_json=s_fc.get("backtests") or [],
            )

    approval_record: dict[str, Any] | None = None
    if state.get("status") == "awaiting_approval":
        req_info = state.get("approval_requirement") or {}
        draft_payload = state.get("draft_request") or req_info.get("payload_preview") or {}
        approval_record = repo.create_approval_request(
            action_type=req_info.get("action_type", "create_gmail_draft"),
            action_payload=draft_payload,
            run_id=run_id,
            proposed_by=f"ceo_orchestrator:{policy_version}",
            rationale=req_info.get("rationale"),
        )

    return approval_record


async def _start_workflow(
    actor: str,
    workflow_type: str,
    graph_input: dict[str, Any],
    prompt_summary: str,
    model_env: str = "ORCHESTRATOR_LLM_MODEL",
) -> dict[str, Any]:
    """Create an agent run, execute the graph until it finishes or pauses, and persist results."""
    policy: PolicyConfig = app.state.policy
    repo: CEORepository = app.state.repo
    graph = app.state.graph

    run_id = str(uuid.uuid4())
    await _db(
        repo.create_agent_run,
        run_id=run_id,
        requested_by=actor,
        workflow_type=workflow_type,
        prompt_summary=prompt_summary[:500],
        orchestrator_model=os.environ.get(model_env, "gpt-4o-mini"),
        policy_version=policy.policy_version,
    )

    try:
        final_state: dict[str, Any] = await graph.ainvoke(
            {**graph_input, "run_id": run_id, "requested_by": actor},
            config={"configurable": {"thread_id": run_id}},
        )
        if "__interrupt__" in final_state and final_state.get("status") != "awaiting_approval":
            final_state["status"] = "awaiting_approval"

        approval_record = await _db(_persist_graph_artifacts, repo, run_id, final_state, policy.policy_version)

        status = final_state.get("status", "completed")
        errs = final_state.get("errors") or []
        await _db(
            repo.update_agent_run_status,
            run_id=run_id,
            status=status,
            error_message="; ".join(errs) if errs else None,
            metadata_patch={
                "resolved_workflow": final_state.get("workflow_type"),
                "approval_id": approval_record["approval_id"] if approval_record else None,
            },
        )
    except PolicyViolationError:
        await _db(repo.update_agent_run_status, run_id=run_id, status="failed", error_message="Policy violation")
        raise
    except Exception as exc:
        await _db(repo.update_agent_run_status, run_id=run_id, status="failed", error_message=str(exc))
        raise WorkflowExecutionError(run_id, str(exc)) from exc

    return {
        "run_id": run_id,
        "status": status,
        "approval": approval_record,
        "result": {k: v for k, v in final_state.items() if k != "__interrupt__"},
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    postgres_dsn = os.environ.get("POSTGRES_DSN", "").strip()
    if not postgres_dsn:
        raise RuntimeError("POSTGRES_DSN environment variable is required.")

    libpq_dsn = _to_libpq_dsn(postgres_dsn)
    analytics_url = os.environ.get("ANALYTICS_WORKER_URL", "http://analytics-worker:8001").rstrip("/")
    comms_url = os.environ.get("COMMS_WORKER_URL", "http://comms-worker:8002").rstrip("/")
    default_tz = os.environ.get("DEFAULT_TIMEZONE", "Asia/Dubai").strip() or "Asia/Dubai"

    policy = policy_from_env()  # refuses to start with an empty CEO allowlist
    repo = CEORepository(AuditRepoConfig(postgres_dsn=postgres_dsn))
    brief_builder = DailyMorningBriefBuilder(
        analytics_worker_url=analytics_url,
        comms_worker_url=comms_url,
        default_timezone=default_tz,
    )

    try:
        async with AsyncPostgresSaver.from_conn_string(libpq_dsn) as checkpointer:
            await checkpointer.setup()
            graph = build_ceo_agent_graph(
                analytics_worker_url=analytics_url,
                comms_worker_url=comms_url,
                policy_config=policy,
                checkpointer=checkpointer,
            )

            app.state.policy = policy
            app.state.repo = repo
            app.state.brief_builder = brief_builder
            app.state.graph = graph
            yield
    finally:
        repo.close()


app = FastAPI(
    title="CEO AI Agent Orchestrator",
    version="1.2.0",
    lifespan=lifespan,
)


@app.exception_handler(NotAuthenticatedError)
async def handle_not_authenticated(_request: Request, exc: NotAuthenticatedError) -> JSONResponse:
    return JSONResponse(status_code=401, content={"detail": str(exc), "error": "not_authenticated"})


@app.exception_handler(PolicyViolationError)
async def handle_policy_violation(_request: Request, exc: PolicyViolationError) -> JSONResponse:
    return JSONResponse(status_code=403, content={"detail": str(exc), "error": "policy_violation"})


@app.exception_handler(WorkflowExecutionError)
async def handle_workflow_error(_request: Request, exc: WorkflowExecutionError) -> JSONResponse:
    return JSONResponse(
        status_code=500,
        content={"detail": f"Workflow execution failed: {exc}", "run_id": exc.run_id},
    )


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "ceo_orchestrator",
        "checkpointer": "AsyncPostgresSaver",
        "policy_version": app.state.policy.policy_version,
    }


@app.get("/api/me")
async def get_current_ceo(request: Request) -> dict[str, Any]:
    actor = _resolve_verified_actor(request, app.state.policy)
    return {"authenticated_actor": actor}


@app.post("/api/workflows/run")
async def run_workflow(request: Request, payload: WorkflowRunRequest) -> dict[str, Any]:
    actor = _resolve_verified_actor(request, app.state.policy)
    initial_wf = (payload.workflow_type or WorkflowType.ANALYTICS_QUERY.value).strip().lower()
    if initial_wf not in {w.value for w in WorkflowType}:
        initial_wf = WorkflowType.ANALYTICS_QUERY.value

    return await _start_workflow(
        actor=actor,
        workflow_type=initial_wf,
        prompt_summary=payload.prompt or initial_wf,
        graph_input={
            "workflow_type": payload.workflow_type or "",
            "prompt": payload.prompt,
            "tz_name": payload.tz_name or "",
            "target_date": payload.target_date,
            "sql": payload.sql,
            "sql_params": payload.sql_params,
            "forecast_request": payload.forecast_request,
            "draft_request": payload.draft_request,
        },
    )


@app.post("/api/briefs/morning")
async def generate_morning_brief(request: Request, payload: MorningBriefRequest) -> dict[str, Any]:
    policy: PolicyConfig = app.state.policy
    repo: CEORepository = app.state.repo
    brief_builder: DailyMorningBriefBuilder = app.state.brief_builder

    actor = _resolve_verified_actor(request, policy)
    run_id = await _db(
        repo.create_agent_run,
        requested_by=actor,
        workflow_type=WorkflowType.MORNING_BRIEF.value,
        prompt_summary=f"Morning brief for {payload.target_date or 'today'}",
        orchestrator_model=os.environ.get("BRIEF_LLM_MODEL", "gpt-4o-mini"),
        policy_version=policy.policy_version,
    )

    try:
        brief_res = await brief_builder.build(
            target_date=payload.target_date,
            tz_name=payload.tz_name,
            gmail_query=payload.gmail_query,
            max_threads=payload.max_threads,
            include_thread_bodies=payload.include_thread_bodies,
        )
        brief_dict = brief_res.to_dict()
        await _db(_log_queries, repo, run_id, {"morning_brief": brief_dict})
    except Exception as exc:
        await _db(repo.update_agent_run_status, run_id=run_id, status="failed", error_message=str(exc))
        raise HTTPException(status_code=500, detail=f"Morning brief failed: {exc}") from exc

    # Each suggested reply becomes its own email_draft workflow. The graph writes the reply body
    # and pauses at the approval checkpoint, so approving it later resumes a real paused run.
    errors = list(brief_res.errors)
    queued_approvals: list[dict[str, Any]] = []
    suggestions = [
        s for s in (brief_res.brief or {}).get("proposed_draft_actions") or []
        if s.get("to") and s.get("subject")
    ]
    if len(suggestions) > MAX_BRIEF_DRAFTS:
        errors.append(f"Only the first {MAX_BRIEF_DRAFTS} of {len(suggestions)} suggested drafts were prepared.")

    for suggestion in suggestions[:MAX_BRIEF_DRAFTS]:
        draft_request: dict[str, Any] = {"to": suggestion["to"], "subject": suggestion["subject"]}
        if suggestion.get("thread_id"):
            draft_request["thread_id"] = suggestion["thread_id"]
        try:
            started = await _start_workflow(
                actor=actor,
                workflow_type=WorkflowType.EMAIL_DRAFT.value,
                prompt_summary=f"Brief follow-up: {suggestion['subject']}",
                graph_input={
                    "workflow_type": WorkflowType.EMAIL_DRAFT.value,
                    "prompt": (
                        "Write the reply the CEO should send. Context from the morning brief: "
                        + str(suggestion.get("context_summary") or "")
                    ),
                    "draft_request": draft_request,
                },
            )
        except (PolicyViolationError, WorkflowExecutionError) as exc:
            errors.append(f"Draft '{suggestion['subject']}' could not be prepared: {exc}")
            continue
        if started["approval"]:
            queued_approvals.append(started["approval"])
        else:
            errs = started["result"].get("errors") or []
            errors.append(f"Draft '{suggestion['subject']}' could not be prepared: {'; '.join(errs)}")

    await _db(
        repo.update_agent_run_status,
        run_id=run_id,
        status="completed",
        error_message="; ".join(errors) if errors else None,
        metadata_patch={
            "target_date": brief_res.target_date,
            "queued_approvals_count": len(queued_approvals),
        },
    )
    brief_dict["errors"] = errors
    return {
        "run_id": run_id,
        "brief": brief_dict,
        "queued_approvals": queued_approvals,
    }


@app.get("/api/approvals/pending")
async def get_pending_approvals(
    request: Request,
    limit: int = Query(default=50, ge=1, le=200),
) -> dict[str, Any]:
    _resolve_verified_actor(request, app.state.policy)
    repo: CEORepository = app.state.repo
    items = await _db(repo.list_pending_approvals, limit=limit)
    return {"count": len(items), "approvals": items}


async def _is_paused(graph: Any, run_id: str | None) -> bool:
    if not run_id:
        return False
    snapshot = await graph.aget_state({"configurable": {"thread_id": run_id}})
    return bool(snapshot and snapshot.next)


@app.post("/api/approvals/{approval_id}/decide")
async def decide_approval(
    request: Request,
    approval_id: str,
    payload: ApprovalDecisionRequest,
) -> dict[str, Any]:
    policy: PolicyConfig = app.state.policy
    repo: CEORepository = app.state.repo
    graph = app.state.graph

    actor = _resolve_verified_actor(request, policy)
    decision = (payload.decision or "").strip().lower()
    if decision not in {"approved", "rejected"}:
        raise HTTPException(status_code=400, detail="decision must be 'approved' or 'rejected'.")

    current = await _db(repo.get_approval, approval_id)
    if current is None:
        raise HTTPException(status_code=404, detail=f"Approval '{approval_id}' not found.")
    paused = await _is_paused(graph, current.get("run_id"))
    if decision == "approved" and current["status"] == "pending" and not paused:
        # e.g. approvals created by an older version for runs that were never paused
        raise HTTPException(
            status_code=409,
            detail="This approval has no paused workflow to resume, so it cannot be executed. Reject it instead.",
        )

    try:
        decided = await _db(
            repo.record_approval_decision,
            approval_id=approval_id,
            decision=decision,
            decided_by=actor,
            decision_notes=payload.decision_notes,
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    run_id = decided.get("run_id")
    resumed_state: dict[str, Any] | None = None
    execution_succeeded: bool | None = None

    if run_id and paused:
        try:
            resumed_state = await graph.ainvoke(
                resume_approval_command(decided["status"], notes=payload.decision_notes),
                config={"configurable": {"thread_id": run_id}},
            )
            final_status = resumed_state.get("status", decided["status"])
            errs = resumed_state.get("errors") or []

            await _db(
                repo.update_agent_run_status,
                run_id=run_id,
                status=final_status,
                error_message="; ".join(errs) if errs else None,
            )

            if decided["status"] == "approved":
                execution_succeeded = final_status == "completed" and not errs
                exec_payload = resumed_state.get("draft_result") or {"errors": errs}
                await _db(
                    repo.record_approval_execution,
                    approval_id=approval_id,
                    succeeded=execution_succeeded,
                    execution_result=exec_payload,
                )
        except Exception as exc:
            if decided["status"] == "approved":
                await _db(
                    repo.record_approval_execution,
                    approval_id=approval_id,
                    succeeded=False,
                    execution_result={"error": str(exc)},
                )
            await _db(repo.update_agent_run_status, run_id=run_id, status="failed", error_message=str(exc))
            raise HTTPException(status_code=500, detail=f"Failed resuming approved workflow: {exc}") from exc
    elif run_id and decided["status"] == "rejected":
        await _db(repo.update_agent_run_status, run_id=run_id, status="rejected")

    return {
        "approval": decided,
        # None for rejections; True only when the Gmail draft was actually created
        "execution_succeeded": execution_succeeded,
        "resumed_result": {k: v for k, v in (resumed_state or {}).items() if k != "__interrupt__"},
    }

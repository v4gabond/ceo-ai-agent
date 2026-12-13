# LangGraph router + HITL checkpoints

from __future__ import annotations

from datetime import datetime, timezone
import os
from typing import Any, Literal, TypedDict
from urllib.parse import quote

import httpx
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from .llm import call_llm_json
from .morning_brief import DailyMorningBriefBuilder
from .policies import (
    ApprovalRequirement,
    GuardedActionType,
    PolicyConfig,
    WorkflowType,
    authorize_actor,
    evaluate_action_approval,
    policy_from_env,
    validate_approval_decision,
)


class CEOAgentState(TypedDict, total=False):
    run_id: str
    requested_by: str
    workflow_type: str
    prompt: str
    tz_name: str
    target_date: str | None

    # Analytics & Forecasting inputs/outputs
    sql: str | None
    sql_params: dict[str, Any]
    analytics_result: dict[str, Any] | None
    forecast_request: dict[str, Any] | None
    forecast_result: dict[str, Any] | None
    # Default read-only KPIs gathered for strategy synthesis when no SQL/forecast is given
    kpi_snapshot: dict[str, Any] | None

    # Morning brief & Strategy outputs
    morning_brief: dict[str, Any] | None
    strategy_brief: dict[str, Any] | None

    # Email draft & HITL approval state
    draft_request: dict[str, Any] | None
    approval_requirement: dict[str, Any] | None
    approval_decision: str | None
    approval_notes: str | None
    draft_result: dict[str, Any] | None

    # Execution & Error tracking
    status: str
    errors: list[str]
    completed_at_utc: str | None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _infer_workflow(state: CEOAgentState) -> str:
    explicit = (state.get("workflow_type") or "").strip().lower()
    valid = {w.value for w in WorkflowType}
    if explicit in valid:
        return explicit

    if state.get("draft_request"):
        return WorkflowType.EMAIL_DRAFT.value
    if state.get("forecast_request"):
        return WorkflowType.FORECAST.value
    if state.get("sql"):
        return WorkflowType.ANALYTICS_QUERY.value

    text_prompt = (state.get("prompt") or "").lower()
    if any(k in text_prompt for k in ("morning brief", "daily brief", "today's brief", "schedule today")):
        return WorkflowType.MORNING_BRIEF.value
    if any(k in text_prompt for k in ("forecast", "predict", "projection", "p10", "p90")):
        return WorkflowType.FORECAST.value
    if any(k in text_prompt for k in ("draft email", "compose email", "reply to", "email draft")):
        return WorkflowType.EMAIL_DRAFT.value
    if any(k in text_prompt for k in ("strategy", "scenario", "trade-off", "tradeoff", "option")):
        return WorkflowType.STRATEGY_SYNTHESIS.value
    return WorkflowType.ANALYTICS_QUERY.value


def _as_address_list(value: Any) -> list[str]:
    if isinstance(value, str):
        value = [value]
    return [str(v).strip() for v in (value or []) if str(v).strip()]


def build_ceo_agent_graph(
    analytics_worker_url: str | None = None,
    comms_worker_url: str | None = None,
    policy_config: PolicyConfig | None = None,
    checkpointer: Any | None = None,
):
    """Build and compile the LangGraph state machine for the CEO AI agent."""
    analytics_url = (
        analytics_worker_url or os.environ.get("ANALYTICS_WORKER_URL", "http://analytics-worker:8001")
    ).rstrip("/")
    comms_url = (
        comms_worker_url or os.environ.get("COMMS_WORKER_URL", "http://comms-worker:8002")
    ).rstrip("/")
    policy = policy_config or policy_from_env()
    tz_default = os.environ.get("DEFAULT_TIMEZONE", "Asia/Dubai").strip() or "Asia/Dubai"

    brief_builder = DailyMorningBriefBuilder(
        analytics_worker_url=analytics_url,
        comms_worker_url=comms_url,
        default_timezone=tz_default,
    )

    async def _query_analytics(sql: str, params: dict[str, Any]) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(f"{analytics_url}/query", json={"sql": sql, "params": params})
            resp.raise_for_status()
            return resp.json()

    async def _run_forecast(fc_req: dict[str, Any]) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(f"{analytics_url}/forecast", json=fc_req)
            resp.raise_for_status()
            return resp.json()

    def _forecast_payload(state: CEOAgentState) -> dict[str, Any] | None:
        fc_req = dict(state.get("forecast_request") or {})
        if not fc_req.get("sql") and not fc_req.get("series"):
            if not state.get("sql"):
                return None
            fc_req["sql"] = state["sql"]
            fc_req["params"] = state.get("sql_params") or {}
        return fc_req

    def _failed(state: CEOAgentState, message: str) -> dict[str, Any]:
        return {
            "errors": list(state.get("errors") or []) + [message],
            "status": "failed",
            "completed_at_utc": _now(),
        }

    async def route_entry(state: CEOAgentState) -> dict[str, Any]:
        actor = authorize_actor(state.get("requested_by", ""), policy)
        wf = _infer_workflow(state)
        return {
            "requested_by": actor,
            "workflow_type": wf,
            "tz_name": (state.get("tz_name") or tz_default).strip() or tz_default,
            "errors": list(state.get("errors") or []),
            "status": "running",
        }

    def route_by_workflow(
        state: CEOAgentState,
    ) -> Literal[
        "morning_brief_node",
        "analytics_node",
        "forecast_node",
        "strategy_context_node",
        "prepare_draft_approval_node",
    ]:
        wf = state.get("workflow_type")
        if wf == WorkflowType.MORNING_BRIEF.value:
            return "morning_brief_node"
        if wf == WorkflowType.FORECAST.value:
            return "forecast_node"
        if wf == WorkflowType.STRATEGY_SYNTHESIS.value:
            return "strategy_context_node"
        if wf == WorkflowType.EMAIL_DRAFT.value:
            return "prepare_draft_approval_node"
        return "analytics_node"

    async def morning_brief_node(state: CEOAgentState) -> dict[str, Any]:
        res = await brief_builder.build(
            target_date=state.get("target_date"),
            tz_name=state.get("tz_name", tz_default),
        )
        errs = list(state.get("errors") or []) + res.errors
        return {
            "morning_brief": res.to_dict(),
            "errors": errs,
            "status": "completed",
            "completed_at_utc": _now(),
        }

    async def analytics_node(state: CEOAgentState) -> dict[str, Any]:
        sql = (state.get("sql") or "").strip()
        if not sql:
            return _failed(state, "Analytics workflow requires a SQL SELECT query.")
        try:
            data = await _query_analytics(sql, state.get("sql_params") or {})
        except Exception as exc:
            return _failed(state, f"Analytics query failed: {exc}")
        return {"analytics_result": data, "status": "completed", "completed_at_utc": _now()}

    async def forecast_node(state: CEOAgentState) -> dict[str, Any]:
        fc_req = _forecast_payload(state)
        if fc_req is None:
            return _failed(state, "Forecast workflow requires forecast_request with 'sql' or 'series'.")
        try:
            data = await _run_forecast(fc_req)
        except Exception as exc:
            return _failed(state, f"Forecast failed: {exc}")
        return {"forecast_result": data, "status": "completed", "completed_at_utc": _now()}

    async def strategy_context_node(state: CEOAgentState) -> dict[str, Any]:
        """Gather verified data for the strategy step: the caller's SQL and/or forecast, or the
        default read-only KPIs when neither was given."""
        errors = list(state.get("errors") or [])
        updates: dict[str, Any] = {}

        sql = (state.get("sql") or "").strip()
        if sql:
            try:
                updates["analytics_result"] = await _query_analytics(sql, state.get("sql_params") or {})
            except Exception as exc:
                errors.append(f"Analytics query failed: {exc}")

        if state.get("forecast_request"):
            fc_req = _forecast_payload(state)
            if fc_req is None:
                errors.append("forecast_request needs 'sql' or 'series'.")
            else:
                try:
                    updates["forecast_result"] = await _run_forecast(fc_req)
                except Exception as exc:
                    errors.append(f"Forecast failed: {exc}")

        if not sql and not state.get("forecast_request"):
            kpis, kpi_err = await brief_builder.fetch_kpis()
            updates["kpi_snapshot"] = kpis
            if kpi_err:
                errors.append(kpi_err)

        updates["errors"] = errors
        return updates

    async def strategy_node(state: CEOAgentState) -> dict[str, Any]:
        kpis_with_rows = {
            name: block
            for name, block in (state.get("kpi_snapshot") or {}).items()
            if block.get("rows")
        }
        has_data = bool(state.get("analytics_result") or state.get("forecast_result") or kpis_with_rows)
        if not has_data:
            # Never ask the LLM for strategy without data it could ground its claims in
            return _failed(state, "No analytics, forecast or KPI data was available for strategy synthesis.")

        context_payload = {
            "prompt": state.get("prompt", ""),
            "analytics_result": state.get("analytics_result"),
            "forecast_result": state.get("forecast_result"),
            "kpi_snapshot": kpis_with_rows or None,
        }
        try:
            llm_out = await call_llm_json(
                system_prompt=(
                    "You are a strategic advisor to a CEO. Base every claim strictly on the provided "
                    "analytics_result, forecast_result, or kpi_snapshot data. Never fabricate numbers. "
                    "Provide base/upside/downside scenarios, trade-offs, key risks, and concrete options "
                    "in JSON: {thesis, scenarios, trade_offs, recommended_next_steps}."
                ),
                user_payload=context_payload,
            )
        except Exception as exc:
            return _failed(state, f"Strategy synthesis failed: {exc}")

        strategy_obj = llm_out or {
            "thesis": "No LLM is configured; the verified inputs are attached for manual review.",
            "prompt": state.get("prompt", ""),
            "has_analytics": bool(state.get("analytics_result")),
            "has_forecast": bool(state.get("forecast_result")),
            "kpi_datasets": sorted(kpis_with_rows),
            "recommended_next_steps": [
                "Verify latest read-only KPIs and forecast p10/p50/p90 bounds before committing capital.",
            ],
        }
        return {
            "strategy_brief": strategy_obj,
            "status": "completed",
            "completed_at_utc": _now(),
        }

    async def prepare_draft_approval_node(state: CEOAgentState) -> dict[str, Any]:
        draft_req = dict(state.get("draft_request") or {})
        draft_req["to"] = _as_address_list(draft_req.get("to"))
        draft_req["cc"] = _as_address_list(draft_req.get("cc"))
        thread_context: dict[str, Any] | None = None

        # Read the thread for context when the body still has to be written
        thread_id = draft_req.get("thread_id")
        if thread_id and not draft_req.get("body_text"):
            try:
                async with httpx.AsyncClient(timeout=15.0) as client:
                    t_resp = await client.get(f"{comms_url}/threads/{quote(str(thread_id), safe='')}")
                    t_resp.raise_for_status()
                    thread_context = t_resp.json()
            except Exception as exc:
                return _failed(state, f"Failed reading thread {thread_id}: {exc}")

        if not draft_req.get("body_text"):
            try:
                drafted = await call_llm_json(
                    system_prompt=(
                        "Draft a concise reply email on behalf of the CEO, in JSON: {to, subject, body_text}. "
                        "Use only facts from the prompt and thread_context. Do not invent facts or send anything."
                    ),
                    user_payload={
                        "prompt": state.get("prompt", ""),
                        "draft_request": draft_req,
                        "thread_context": thread_context,
                    },
                )
            except Exception as exc:
                return _failed(state, f"Drafting the email body failed: {exc}")
            if drafted:
                draft_req["to"] = draft_req["to"] or _as_address_list(drafted.get("to"))
                draft_req["subject"] = draft_req.get("subject") or drafted.get("subject") or "Executive Follow-Up"
                draft_req["body_text"] = str(drafted.get("body_text") or "").strip()

        if not str(draft_req.get("body_text") or "").strip():
            return _failed(state, "The draft has no body text, and no LLM is configured to write one.")

        try:
            req_obj: ApprovalRequirement = evaluate_action_approval(
                action_type=GuardedActionType.CREATE_GMAIL_DRAFT,
                payload=draft_req,
                rationale="CEO approval required before creating Gmail draft (draft-only; never sends).",
                config=policy,
            )
        except ValueError as exc:
            return _failed(state, str(exc))

        return {
            "draft_request": draft_req,
            "approval_requirement": {
                "required": req_obj.required,
                "action_type": req_obj.action_type.value,
                "rationale": req_obj.rationale,
                "payload_preview": req_obj.payload_preview,
            },
            "status": "awaiting_approval" if req_obj.required else "running",
        }

    def route_after_prepare(state: CEOAgentState) -> Literal["hitl_approval_checkpoint_node", "__end__"]:
        # A draft that could not be prepared must not be offered for approval
        if state.get("status") == "failed":
            return END
        return "hitl_approval_checkpoint_node"

    async def hitl_approval_checkpoint_node(state: CEOAgentState) -> dict[str, Any]:
        req_info = state.get("approval_requirement") or {}
        if not req_info.get("required", True):
            return {"approval_decision": "approved"}

        # Pause graph execution until resumed with {"decision": "approved" | "rejected", "notes": "..."}
        human_input = interrupt({
            "run_id": state.get("run_id"),
            "action_type": req_info.get("action_type", GuardedActionType.CREATE_GMAIL_DRAFT.value),
            "rationale": req_info.get("rationale"),
            "payload_preview": req_info.get("payload_preview"),
        })

        if isinstance(human_input, dict):
            raw_decision = human_input.get("decision")
            notes = human_input.get("notes")
        else:
            raw_decision = str(human_input or "")
            notes = None

        decision = validate_approval_decision(raw_decision)
        return {
            "approval_decision": decision,
            "approval_notes": notes,
            "status": "running" if decision == "approved" else "rejected",
        }

    def route_after_approval(state: CEOAgentState) -> Literal["execute_draft_node", "reject_draft_node"]:
        if state.get("approval_decision") == "approved":
            return "execute_draft_node"
        return "reject_draft_node"

    async def execute_draft_node(state: CEOAgentState) -> dict[str, Any]:
        draft_req = dict(state.get("draft_request") or {})
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.post(f"{comms_url}/drafts", json=draft_req)
                resp.raise_for_status()
                created = resp.json()
        except Exception as exc:
            return _failed(state, f"Draft creation failed: {exc}")
        return {"draft_result": created, "status": "completed", "completed_at_utc": _now()}

    async def reject_draft_node(state: CEOAgentState) -> dict[str, Any]:
        return {
            "draft_result": {
                "created": False,
                "reason": "Rejected by CEO at human-in-the-loop checkpoint",
                "notes": state.get("approval_notes"),
            },
            "status": "rejected",
            "completed_at_utc": _now(),
        }

    builder = StateGraph(CEOAgentState)
    builder.add_node("route_entry", route_entry)
    builder.add_node("morning_brief_node", morning_brief_node)
    builder.add_node("analytics_node", analytics_node)
    builder.add_node("forecast_node", forecast_node)
    builder.add_node("strategy_context_node", strategy_context_node)
    builder.add_node("strategy_node", strategy_node)
    builder.add_node("prepare_draft_approval_node", prepare_draft_approval_node)
    builder.add_node("hitl_approval_checkpoint_node", hitl_approval_checkpoint_node)
    builder.add_node("execute_draft_node", execute_draft_node)
    builder.add_node("reject_draft_node", reject_draft_node)

    builder.add_edge(START, "route_entry")
    builder.add_conditional_edges("route_entry", route_by_workflow)

    builder.add_edge("morning_brief_node", END)
    builder.add_edge("analytics_node", END)
    builder.add_edge("forecast_node", END)
    builder.add_edge("strategy_context_node", "strategy_node")
    builder.add_edge("strategy_node", END)

    builder.add_conditional_edges("prepare_draft_approval_node", route_after_prepare)
    builder.add_conditional_edges("hitl_approval_checkpoint_node", route_after_approval)
    builder.add_edge("execute_draft_node", END)
    builder.add_edge("reject_draft_node", END)

    return builder.compile(checkpointer=checkpointer or MemorySaver())


def resume_approval_command(decision: str, notes: str | None = None) -> Command:
    """Helper to resume a paused LangGraph run after CEO approval or rejection."""
    normalized = validate_approval_decision(decision)
    return Command(resume={"decision": normalized, "notes": notes})

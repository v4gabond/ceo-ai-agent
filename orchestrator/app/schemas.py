"""Request bodies for the orchestrator API.

There is deliberately no requested_by / decided_by field: the actor always comes from the
identity header set by the authenticating proxy, never from the request body or query string.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class WorkflowRunRequest(BaseModel):
    workflow_type: str | None = Field(
        default=None,
        description="Optional explicit workflow: morning_brief | analytics_query | forecast | strategy_synthesis | email_draft",
    )
    prompt: str = Field(default="", max_length=8000, description="Natural-language executive request")
    tz_name: str | None = Field(default=None, description="Optional IANA timezone override, e.g. Europe/London")
    target_date: str | None = Field(default=None, description="Optional YYYY-MM-DD date override")
    sql: str | None = Field(default=None, max_length=20_000, description="Optional read-only SQL SELECT statement")
    sql_params: dict[str, Any] = Field(default_factory=dict)
    forecast_request: dict[str, Any] | None = Field(default=None)
    draft_request: dict[str, Any] | None = Field(default=None)


class MorningBriefRequest(BaseModel):
    target_date: str | None = Field(default=None, description="Optional YYYY-MM-DD date")
    tz_name: str | None = Field(default=None, description="Optional IANA timezone, e.g. Europe/London")
    gmail_query: str = Field(default="is:unread OR newer_than:1d", max_length=500)
    max_threads: int = Field(default=8, ge=1, le=30)
    include_thread_bodies: int = Field(default=4, ge=0, le=15)


class ApprovalDecisionRequest(BaseModel):
    decision: str = Field(..., description="'approved' or 'rejected'")
    decision_notes: str | None = Field(default=None, max_length=2000)

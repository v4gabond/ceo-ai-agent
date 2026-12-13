# Internal FastAPI RPC endpoint
from __future__ import annotations

from contextlib import asynccontextmanager
import os
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from .calendar_client import CalendarClientError, GoogleCalendarReadOnlyClient
from .email_client import EmailClientError, EmailDraftOnlyClient
from .google_auth import ALL_SCOPES, load_credentials


class CreateDraftRequest(BaseModel):
    to: list[str] = Field(..., min_length=1, description="Recipient email addresses")
    cc: list[str] = Field(default_factory=list, description="Optional CC email addresses")
    subject: str = Field(..., min_length=1, max_length=300)
    body_text: str = Field(..., min_length=1, max_length=50_000)
    thread_id: str | None = Field(default=None, description="Optional Gmail thread ID to attach draft to")
    in_reply_to: str | None = Field(default=None)
    references: str | None = Field(default=None)


def _build_clients_from_env() -> tuple[EmailDraftOnlyClient, GoogleCalendarReadOnlyClient]:
    draft_only_raw = os.environ.get("DRAFT_ONLY_MODE", "true").strip().lower()
    if draft_only_raw not in {"1", "true", "yes"}:
        raise RuntimeError("DRAFT_ONLY_MODE must be enabled for comms-worker.")

    creds_path = os.environ.get("OAUTH_CREDENTIALS_PATH", "/run/secrets/workspace_oauth.json").strip()
    token_path = os.environ.get("OAUTH_TOKEN_PATH", "").strip() or None
    default_tz = os.environ.get("DEFAULT_TIMEZONE", "Asia/Dubai").strip() or "Asia/Dubai"

    # One token covers Gmail (read + compose drafts) and Calendar (read-only)
    creds = load_credentials(creds_path, token_path, ALL_SCOPES)
    email = EmailDraftOnlyClient(credentials=creds, draft_only_mode=True)
    calendar = GoogleCalendarReadOnlyClient(credentials=creds, default_timezone=default_tz)
    return email, calendar


@asynccontextmanager
async def lifespan(app: FastAPI):
    email, calendar = _build_clients_from_env()
    app.state.email_client = email
    app.state.calendar_client = calendar
    yield


app = FastAPI(
    title="CEO Comms & Ops Worker (Draft-Only)",
    version="1.1.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "comms_ops_worker",
        "draft_only_mode": True,
    }


# The Google API client is blocking, so these routes are plain `def`: FastAPI runs them in its
# threadpool instead of on the event loop.
@app.get("/threads")
def search_threads(
    q: str = Query(default="", description="Optional Gmail search query"),
    max_results: int = Query(default=10, ge=1, le=50),
) -> dict[str, Any]:
    client: EmailDraftOnlyClient = app.state.email_client
    try:
        threads = client.list_threads(query=q, max_results=max_results)
        return {"query": q, "count": len(threads), "threads": threads}
    except EmailClientError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed listing threads: {exc}") from exc


@app.get("/threads/{thread_id}")
def get_thread(
    thread_id: str,
    max_body_chars: int = Query(default=4000, ge=200, le=20_000),
) -> dict[str, Any]:
    client: EmailDraftOnlyClient = app.state.email_client
    try:
        thread = client.read_thread(thread_id=thread_id, max_body_chars=max_body_chars)
        return thread.to_dict()
    except EmailClientError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed reading thread: {exc}") from exc


@app.post("/drafts")
def create_gmail_draft(payload: CreateDraftRequest) -> dict[str, Any]:
    client: EmailDraftOnlyClient = app.state.email_client
    try:
        created = client.create_draft(
            to=payload.to,
            cc=payload.cc,
            subject=payload.subject,
            body_text=payload.body_text,
            thread_id=payload.thread_id,
            in_reply_to=payload.in_reply_to,
            references=payload.references,
        )
        return created.to_dict()
    except EmailClientError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed creating draft: {exc}") from exc


@app.get("/calendar/today")
def calendar_today(
    tz: str | None = Query(default=None, description="IANA timezone, e.g. Asia/Dubai"),
    target_date: str | None = Query(default=None, description="YYYY-MM-DD; defaults to today in tz"),
    calendar_id: str = Query(default="primary"),
) -> dict[str, Any]:
    client: GoogleCalendarReadOnlyClient = app.state.calendar_client
    try:
        schedule = client.get_today_schedule(
            calendar_id=calendar_id,
            tz_name=tz,
            target_date_str=target_date,
        )
        return schedule.to_dict()
    except CalendarClientError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed reading calendar: {exc}") from exc

# Daily brief: calendar + read-only KPIs + priority email threads

from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
import os
from typing import Any
from urllib.parse import quote
from zoneinfo import ZoneInfo

import httpx
from pydantic import BaseModel, Field

from .llm import call_llm_json


DEFAULT_KPI_QUERIES: dict[str, str] = {
    "daily_revenue_recent": (
        "SELECT metric_date, revenue_amount, order_count "
        "FROM public.vw_daily_revenue "
        "ORDER BY metric_date DESC LIMIT 7"
    ),
    "ar_aging_summary": (
        "SELECT aging_bucket, invoice_count, outstanding_amount "
        "FROM public.vw_ar_aging "
        "ORDER BY aging_bucket"
    ),
    "branch_kpis_top": (
        "SELECT branch_name, gross_margin_pct, fulfillment_sla_pct "
        "FROM public.vw_branch_kpis "
        "ORDER BY gross_margin_pct DESC LIMIT 10"
    ),
}


class BriefSection(BaseModel):
    heading: str
    bullets: list[str] = Field(default_factory=list)


class ProposedDraftAction(BaseModel):
    to: list[str] = Field(default_factory=list)
    subject: str
    context_summary: str
    # Gmail thread the reply belongs to, so the draft lands in that conversation
    thread_id: str | None = None
    requires_approval: bool = True


class MorningBriefSynthesis(BaseModel):
    headline: str
    executive_summary: list[str] = Field(default_factory=list)
    schedule_highlights: list[str] = Field(default_factory=list)
    kpi_highlights: list[str] = Field(default_factory=list)
    priority_threads_summary: list[str] = Field(default_factory=list)
    risks_and_watchouts: list[str] = Field(default_factory=list)
    proposed_draft_actions: list[ProposedDraftAction] = Field(default_factory=list)


@dataclass
class MorningBriefResult:
    generated_at_utc: str
    target_date: str
    timezone: str
    schedule: dict[str, Any]
    kpis: dict[str, Any]
    priority_threads: list[dict[str, Any]]
    brief: dict[str, Any]
    errors: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DailyMorningBriefBuilder:
    """Combines calendar schedule, read-only KPIs, and email threads into a CEO brief."""

    def __init__(
        self,
        analytics_worker_url: str,
        comms_worker_url: str,
        default_timezone: str = "Asia/Dubai",
        request_timeout_sec: float = 20.0,
        llm_model: str | None = None,
    ) -> None:
        self.analytics_worker_url = analytics_worker_url.rstrip("/")
        self.comms_worker_url = comms_worker_url.rstrip("/")
        self.default_timezone = default_timezone
        self.request_timeout_sec = request_timeout_sec
        self.llm_model = (llm_model or os.environ.get("BRIEF_LLM_MODEL", "gpt-4o-mini")).strip()

    async def _fetch_calendar_today(
        self,
        client: httpx.AsyncClient,
        tz_name: str,
        target_date: str | None,
    ) -> tuple[dict[str, Any], str | None]:
        params: dict[str, str] = {"tz": tz_name}
        if target_date:
            params["target_date"] = target_date
        try:
            resp = await client.get(f"{self.comms_worker_url}/calendar/today", params=params)
            resp.raise_for_status()
            return resp.json(), None
        except Exception as exc:
            return {"event_count": 0, "events": []}, f"Calendar fetch failed: {exc}"

    async def _fetch_priority_threads(
        self,
        client: httpx.AsyncClient,
        gmail_query: str,
        max_threads: int,
        include_bodies: int,
    ) -> tuple[list[dict[str, Any]], str | None]:
        try:
            resp = await client.get(
                f"{self.comms_worker_url}/threads",
                params={"q": gmail_query, "max_results": max_threads},
            )
            resp.raise_for_status()
            data = resp.json()
            thread_stubs = data.get("threads") or []
        except Exception as exc:
            return [], f"Thread list fetch failed: {exc}"

        enriched: list[dict[str, Any]] = []
        errors: list[str] = []
        for stub in thread_stubs[:include_bodies]:
            tid = stub.get("thread_id")
            if not tid:
                continue
            try:
                t_resp = await client.get(
                    f"{self.comms_worker_url}/threads/{quote(str(tid), safe='')}",
                    params={"max_body_chars": 1500},
                )
                t_resp.raise_for_status()
                enriched.append(t_resp.json())
            except Exception as exc:
                errors.append(f"Thread {tid} read failed: {exc}")
                enriched.append(stub)

        # Keep remaining stubs if max_threads > include_bodies
        for stub in thread_stubs[include_bodies:]:
            enriched.append(stub)

        err_msg = "; ".join(errors) if errors else None
        return enriched, err_msg

    async def fetch_kpis(
        self,
        client: httpx.AsyncClient | None = None,
        kpi_queries: dict[str, str] | None = None,
    ) -> tuple[dict[str, Any], str | None]:
        """Run the read-only KPI queries. Each block keeps what the SQL audit log needs."""
        if client is None:
            async with httpx.AsyncClient(timeout=self.request_timeout_sec) as own_client:
                return await self.fetch_kpis(own_client, kpi_queries)

        results: dict[str, Any] = {}
        errors: list[str] = []

        for name, sql in (kpi_queries or DEFAULT_KPI_QUERIES).items():
            try:
                resp = await client.post(
                    f"{self.analytics_worker_url}/query",
                    json={"sql": sql, "params": {}},
                )
                resp.raise_for_status()
                payload = resp.json()
                results[name] = {
                    "row_count": payload.get("row_count", 0),
                    "sql_hash": payload.get("sql_hash"),
                    "executed_sql": payload.get("executed_sql"),
                    "enforced_limit": payload.get("enforced_limit"),
                    "referenced_relations": payload.get("referenced_relations") or [],
                    "truncated": bool(payload.get("truncated", False)),
                    "duration_ms": payload.get("duration_ms"),
                    "rows": payload.get("rows", []),
                }
            except Exception as exc:
                errors.append(f"KPI '{name}' failed: {exc}")
                results[name] = {"row_count": 0, "sql_hash": None, "rows": [], "error": str(exc)}

        err_msg = "; ".join(errors) if errors else None
        return results, err_msg

    def _fallback_brief(
        self,
        target_date: str,
        tz_name: str,
        schedule: dict[str, Any],
        kpis: dict[str, Any],
        threads: list[dict[str, Any]],
    ) -> MorningBriefSynthesis:
        events = schedule.get("events") or []
        sched_lines = [
            f"{ev.get('start')} to {ev.get('end')}: {ev.get('summary')} ({ev.get('attendees_count', 0)} attendees)"
            for ev in events
        ] or ["No scheduled events for this date."]

        kpi_lines: list[str] = []
        for kpi_name, block in kpis.items():
            rows = block.get("rows") or []
            if rows:
                kpi_lines.append(f"{kpi_name}: {len(rows)} row(s) returned; latest={rows[0]}")
            else:
                kpi_lines.append(f"{kpi_name}: no rows returned.")

        thread_lines: list[str] = []
        for th in threads:
            msgs = th.get("messages") or []
            if msgs:
                last = msgs[-1]
                thread_lines.append(
                    f"[{th.get('thread_id')}] {last.get('subject', '(no subject)')} — from {last.get('from_addr', '')}: {last.get('snippet', '')}"
                )
            else:
                thread_lines.append(
                    f"[{th.get('thread_id', '')}] {th.get('subject', '(no subject)')} — {th.get('snippet', '')}"
                )
        if not thread_lines:
            thread_lines = ["No priority email threads matched."]

        return MorningBriefSynthesis(
            headline=f"CEO Morning Brief — {target_date} ({tz_name})",
            executive_summary=[
                f"{len(events)} calendar event(s) on schedule.",
                f"{len(kpi_queries_populated := [k for k, v in kpis.items() if (v.get('rows') or [])])} KPI dataset(s) populated from read-only analytics.",
                f"{len(threads)} email thread(s) retrieved for review.",
            ],
            schedule_highlights=sched_lines,
            kpi_highlights=kpi_lines,
            priority_threads_summary=thread_lines,
            risks_and_watchouts=["Deterministic fallback summary used (no LLM synthesis configured)."],
            proposed_draft_actions=[],
        )

    async def _synthesize_with_llm(
        self,
        target_date: str,
        tz_name: str,
        schedule: dict[str, Any],
        kpis: dict[str, Any],
        threads: list[dict[str, Any]],
    ) -> MorningBriefSynthesis:
        system_prompt = (
            "You are an executive chief-of-staff assistant for a CEO. "
            "Synthesize ONLY facts present in the provided JSON payloads for calendar events, "
            "read-only SQL KPI rows, and email threads. Never invent numbers, dates, or commitments. "
            "Any email draft suggestion must be marked requires_approval=true and must NOT send anything; "
            "when it replies to one of the priority threads, set thread_id to that thread's thread_id. "
            "Return valid JSON matching the requested schema."
        )
        user_payload = {
            "target_date": target_date,
            "timezone": tz_name,
            "schedule": schedule,
            "kpis": kpis,
            "priority_threads": threads,
            "schema_hint": {
                "headline": "string",
                "executive_summary": ["string"],
                "schedule_highlights": ["string"],
                "kpi_highlights": ["string"],
                "priority_threads_summary": ["string"],
                "risks_and_watchouts": ["string"],
                "proposed_draft_actions": [
                    {
                        "to": ["email@example.com"],
                        "subject": "string",
                        "context_summary": "string",
                        "thread_id": "string or null",
                        "requires_approval": True,
                    }
                ],
            },
        }

        parsed = await call_llm_json(system_prompt, user_payload, model=self.llm_model)
        if parsed is None:
            return self._fallback_brief(target_date, tz_name, schedule, kpis, threads)
        return MorningBriefSynthesis.model_validate(parsed)

    async def build(
        self,
        target_date: str | None = None,
        tz_name: str | None = None,
        gmail_query: str = "is:unread OR newer_than:1d",
        max_threads: int = 8,
        include_thread_bodies: int = 4,
        kpi_queries: dict[str, str] | None = None,
    ) -> MorningBriefResult:
        effective_tz = (tz_name or self.default_timezone).strip() or "Asia/Dubai"
        try:
            tz = ZoneInfo(effective_tz)
            effective_date = target_date.strip() if target_date else datetime.now(tz).date().isoformat()
        except Exception:
            effective_tz = "Asia/Dubai"
            effective_date = target_date.strip() if target_date else datetime.now(ZoneInfo("Asia/Dubai")).date().isoformat()

        queries = kpi_queries or DEFAULT_KPI_QUERIES
        errors: list[str] = []

        async with httpx.AsyncClient(timeout=self.request_timeout_sec) as client:
            schedule, sched_err = await self._fetch_calendar_today(client, effective_tz, effective_date)
            if sched_err:
                errors.append(sched_err)

            kpis, kpi_err = await self.fetch_kpis(client, queries)
            if kpi_err:
                errors.append(kpi_err)

            threads, thread_err = await self._fetch_priority_threads(
                client,
                gmail_query=gmail_query,
                max_threads=max_threads,
                include_bodies=include_thread_bodies,
            )
            if thread_err:
                errors.append(thread_err)

            try:
                synthesis = await self._synthesize_with_llm(
                    target_date=effective_date,
                    tz_name=effective_tz,
                    schedule=schedule,
                    kpis=kpis,
                    threads=threads,
                )
            except Exception as exc:
                errors.append(f"LLM brief synthesis fell back to deterministic summary: {exc}")
                synthesis = self._fallback_brief(effective_date, effective_tz, schedule, kpis, threads)

        return MorningBriefResult(
            generated_at_utc=datetime.now(timezone.utc).isoformat(),
            target_date=effective_date,
            timezone=effective_tz,
            schedule=schedule,
            kpis=kpis,
            priority_threads=threads,
            brief=synthesis.model_dump(),
            errors=errors,
        )

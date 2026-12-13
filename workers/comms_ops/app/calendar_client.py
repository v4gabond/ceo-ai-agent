# Read-only schedule reader
from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime, time, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

from .google_auth import CALENDAR_SCOPES

# Strictly read-only calendar scope; never request calendar write/delete scopes
CALENDAR_READONLY_SCOPES: list[str] = CALENDAR_SCOPES


class CalendarClientError(RuntimeError):
    """Raised when Google Calendar read operations fail."""


@dataclass(frozen=True)
class CalendarEventItem:
    event_id: str
    summary: str
    start: str
    end: str
    is_all_day: bool
    status: str
    location: str | None
    organizer_email: str | None
    attendees_count: int
    meeting_link: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TodayScheduleSummary:
    calendar_id: str
    timezone: str
    target_date: str
    event_count: int
    events: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _extract_meeting_link(event: dict[str, Any]) -> str | None:
    hangout = event.get("hangoutLink")
    if isinstance(hangout, str) and hangout.strip():
        return hangout.strip()

    conf = event.get("conferenceData") or {}
    for entry in conf.get("entryPoints") or []:
        uri = entry.get("uri")
        if isinstance(uri, str) and uri.strip():
            return uri.strip()
    return None


def _normalize_event(event: dict[str, Any], tz: ZoneInfo) -> CalendarEventItem | None:
    if (event.get("status") or "").lower() == "cancelled":
        return None

    start_raw = event.get("start") or {}
    end_raw = event.get("end") or {}

    if "dateTime" in start_raw and start_raw["dateTime"]:
        dt_start = datetime.fromisoformat(start_raw["dateTime"]).astimezone(tz)
        dt_end_raw = end_raw.get("dateTime") or start_raw["dateTime"]
        dt_end = datetime.fromisoformat(dt_end_raw).astimezone(tz)
        start_str = dt_start.isoformat()
        end_str = dt_end.isoformat()
        is_all_day = False
    elif "date" in start_raw and start_raw["date"]:
        start_str = start_raw["date"]
        end_str = end_raw.get("date") or start_raw["date"]
        is_all_day = True
    else:
        return None

    organizer = event.get("organizer") or {}
    attendees = event.get("attendees") or []

    return CalendarEventItem(
        event_id=event.get("id", ""),
        summary=(event.get("summary") or "(No title)").strip(),
        start=start_str,
        end=end_str,
        is_all_day=is_all_day,
        status=event.get("status", "confirmed"),
        location=(event.get("location") or "").strip() or None,
        organizer_email=(organizer.get("email") or "").strip() or None,
        attendees_count=len(attendees),
        meeting_link=_extract_meeting_link(event),
    )


class GoogleCalendarReadOnlyClient:
    """Read-only Google Calendar client for daily schedules and pre-meeting prep."""

    def __init__(
        self,
        credentials: Credentials,
        default_timezone: str = "Asia/Dubai",
    ) -> None:
        self.default_timezone = default_timezone
        self._service = build("calendar", "v3", credentials=credentials, cache_discovery=False)

    def get_today_schedule(
        self,
        calendar_id: str = "primary",
        tz_name: str | None = None,
        target_date_str: str | None = None,
    ) -> TodayScheduleSummary:
        """Return ordered schedule events for today (or a specified YYYY-MM-DD date)."""
        effective_tz_name = (tz_name or self.default_timezone).strip() or "Asia/Dubai"
        try:
            tz = ZoneInfo(effective_tz_name)
        except Exception as exc:
            raise CalendarClientError(f"Invalid timezone '{effective_tz_name}': {exc}") from exc

        if target_date_str:
            try:
                target_date = datetime.strptime(target_date_str.strip(), "%Y-%m-%d").date()
            except ValueError as exc:
                raise CalendarClientError("target_date must be in YYYY-MM-DD format.") from exc
        else:
            target_date = datetime.now(tz).date()

        day_start = datetime.combine(target_date, time.min, tzinfo=tz)
        day_end = day_start + timedelta(days=1)

        try:
            resp = (
                self._service.events()
                .list(
                    calendarId=calendar_id.strip() or "primary",
                    timeMin=day_start.isoformat(),
                    timeMax=day_end.isoformat(),
                    singleEvents=True,
                    orderBy="startTime",
                    maxResults=100,
                )
                .execute()
            )
        except HttpError as exc:
            raise CalendarClientError(f"Calendar events.list failed: {exc}") from exc

        items: list[dict[str, Any]] = []
        for raw_ev in resp.get("items") or []:
            norm = _normalize_event(raw_ev, tz)
            if norm is not None:
                items.append(norm.to_dict())

        return TodayScheduleSummary(
            calendar_id=calendar_id.strip() or "primary",
            timezone=effective_tz_name,
            target_date=target_date.isoformat(),
            event_count=len(items),
            events=items,
        )

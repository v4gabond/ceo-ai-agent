from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app import server
from app.calendar_client import GoogleCalendarReadOnlyClient
from app.email_client import EmailClientError, EmailDraftOnlyClient
from app.google_auth import GoogleAuthError, load_credentials


# ---------------------------------------------------------------------
# Credentials: fail fast, never wait for a browser
# ---------------------------------------------------------------------


def test_missing_credentials_file_fails_fast(tmp_path: Path):
    with pytest.raises(GoogleAuthError):
        load_credentials(tmp_path / "missing.json")


def test_client_secrets_file_is_rejected_with_instructions(tmp_path: Path):
    path = tmp_path / "client_secret.json"
    path.write_text(json.dumps({"installed": {"client_id": "x", "client_secret": "y"}}))
    with pytest.raises(GoogleAuthError, match="authorized-user"):
        load_credentials(path)


def test_token_without_refresh_token_is_rejected(tmp_path: Path):
    path = tmp_path / "token.json"
    path.write_text(json.dumps({"client_id": "x", "client_secret": "y"}))
    with pytest.raises(GoogleAuthError):
        load_credentials(path)


# ---------------------------------------------------------------------
# Fake Google services
# ---------------------------------------------------------------------


class _Exec:
    def __init__(self, value: Any) -> None:
        self.value = value

    def execute(self) -> Any:
        return self.value


class FakeGmail:
    def __init__(self) -> None:
        self.created: list[dict[str, Any]] = []
        self.sent = 0

    def users(self) -> "FakeGmail":
        return self

    def drafts(self) -> "FakeGmail":
        return self

    def messages(self) -> "FakeGmail":
        return self

    def create(self, userId: str, body: dict[str, Any]) -> _Exec:
        self.created.append(body)
        return _Exec({"id": "d1", "message": {"id": "m1", "threadId": body["message"].get("threadId")}})

    def send(self, **_: Any) -> _Exec:  # pragma: no cover - must never be called
        self.sent += 1
        raise AssertionError("send must never be called")


class FakeCalendar:
    def events(self) -> "FakeCalendar":
        return self

    def list(self, **kwargs: Any) -> _Exec:
        self.kwargs = kwargs
        return _Exec({
            "items": [
                {
                    "id": "e1",
                    "summary": "Board prep",
                    "status": "confirmed",
                    "start": {"dateTime": "2026-01-05T09:00:00+04:00"},
                    "end": {"dateTime": "2026-01-05T10:00:00+04:00"},
                    "attendees": [{"email": "a@x.com"}, {"email": "b@x.com"}],
                },
                {"id": "e2", "status": "cancelled", "start": {"date": "2026-01-05"}},
            ]
        })


def _email_client(fake: FakeGmail) -> EmailDraftOnlyClient:
    client = EmailDraftOnlyClient.__new__(EmailDraftOnlyClient)
    client.draft_only_mode = True
    client._service = fake
    return client


def _calendar_client(fake: FakeCalendar) -> GoogleCalendarReadOnlyClient:
    client = GoogleCalendarReadOnlyClient.__new__(GoogleCalendarReadOnlyClient)
    client.default_timezone = "Asia/Dubai"
    client._service = fake
    return client


def test_create_draft_rejects_header_injection():
    client = _email_client(FakeGmail())
    with pytest.raises(EmailClientError):
        client.create_draft(to=["a@x.com"], subject="Hi\r\nBcc: evil@x.com", body_text="body")


@pytest.fixture()
def api(monkeypatch: pytest.MonkeyPatch):
    gmail = FakeGmail()
    calendar = FakeCalendar()
    monkeypatch.setattr(
        server, "_build_clients_from_env", lambda: (_email_client(gmail), _calendar_client(calendar))
    )
    with TestClient(server.app) as client:
        yield client, gmail, calendar


def test_calendar_today_route(api):
    client, _gmail, calendar = api
    resp = client.get("/calendar/today", params={"tz": "Asia/Dubai", "target_date": "2026-01-05"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["target_date"] == "2026-01-05"
    assert body["event_count"] == 1  # cancelled event dropped
    assert body["events"][0]["attendees_count"] == 2
    assert calendar.kwargs["timeMin"].startswith("2026-01-05T00:00:00+04:00")


def test_calendar_today_rejects_bad_date(api):
    client, _gmail, _calendar = api
    assert client.get("/calendar/today", params={"target_date": "05/01/2026"}).status_code == 400


def test_drafts_route_creates_draft_only(api):
    client, gmail, _calendar = api
    resp = client.post(
        "/drafts",
        json={"to": ["cfo@x.com"], "subject": "Runway", "body_text": "Please send.", "thread_id": "t9"},
    )
    assert resp.status_code == 200
    assert resp.json()["draft_only"] is True
    assert len(gmail.created) == 1
    assert gmail.created[0]["message"]["threadId"] == "t9"
    assert gmail.sent == 0

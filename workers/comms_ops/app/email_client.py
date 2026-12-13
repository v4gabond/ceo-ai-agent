from __future__ import annotations

from base64 import urlsafe_b64decode, urlsafe_b64encode
from dataclasses import dataclass, asdict
from email.message import EmailMessage
from typing import Any

from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

from .google_auth import GMAIL_SCOPES

# See google_auth.py: gmail.compose also permits sending, so draft-only is enforced in this code
EMAIL_DRAFT_SCOPES: list[str] = GMAIL_SCOPES


class EmailClientError(RuntimeError):
    """Raised when email read or draft creation fails or violates draft-only policy."""


# Backward-compatible alias if any caller still imports GmailClientError
GmailClientError = EmailClientError


@dataclass(frozen=True)
class MessageSummary:
    message_id: str
    thread_id: str
    from_addr: str
    to_addr: str
    subject: str
    date: str
    snippet: str
    body_text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ThreadSummary:
    thread_id: str
    history_id: str | None
    messages: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DraftCreatedResult:
    draft_id: str
    message_id: str
    thread_id: str | None
    to: list[str]
    cc: list[str]
    subject: str
    draft_only: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _decode_part_data(data_b64: str | None) -> str:
    if not data_b64:
        return ""
    try:
        raw = urlsafe_b64decode(data_b64.encode("ascii"))
        return raw.decode("utf-8", errors="replace").strip()
    except Exception:
        return ""


def _extract_plain_text(payload: dict[str, Any], max_chars: int = 4000) -> str:
    """Recursively extract plain text (or fallback text) from a message payload."""
    mime_type = (payload.get("mimeType") or "").lower()
    body = payload.get("body") or {}

    if mime_type == "text/plain" and body.get("data"):
        return _decode_part_data(body.get("data"))[:max_chars]

    parts = payload.get("parts") or []
    collected: list[str] = []
    for part in parts:
        txt = _extract_plain_text(part, max_chars=max_chars)
        if txt:
            collected.append(txt)

    if collected:
        return "\n\n".join(collected)[:max_chars]

    if body.get("data"):
        return _decode_part_data(body.get("data"))[:max_chars]

    return ""


def _headers_map(payload: dict[str, Any]) -> dict[str, str]:
    headers = payload.get("headers") or []
    out: dict[str, str] = {}
    for h in headers:
        name = (h.get("name") or "").strip().lower()
        val = (h.get("value") or "").strip()
        if name and name not in out:
            out[name] = val
    return out


class EmailDraftOnlyClient:
    """Reads email threads/messages and creates drafts without sending."""

    def __init__(
        self,
        credentials: Credentials,
        draft_only_mode: bool = True,
    ) -> None:
        if not draft_only_mode:
            raise EmailClientError("draft_only_mode must remain True for comms_ops worker.")
        self.draft_only_mode = True
        self._service = build("gmail", "v1", credentials=credentials, cache_discovery=False)

    def list_threads(
        self,
        query: str = "",
        max_results: int = 10,
        label_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Search/list threads matching a mailbox query string."""
        clamped_limit = max(1, min(int(max_results), 50))
        kwargs: dict[str, Any] = {
            "userId": "me",
            "maxResults": clamped_limit,
        }
        if query.strip():
            kwargs["q"] = query.strip()
        if label_ids:
            kwargs["labelIds"] = label_ids

        try:
            resp = self._service.users().threads().list(**kwargs).execute()
            raw_threads = resp.get("threads") or []
            summaries: list[dict[str, Any]] = []

            for item in raw_threads:
                tid = item["id"]
                t_detail = (
                    self._service.users()
                    .threads()
                    .get(userId="me", id=tid, format="metadata", metadataHeaders=["From", "Subject", "Date"])
                    .execute()
                )
                msgs = t_detail.get("messages") or []
                latest_headers = _headers_map((msgs[-1] if msgs else {}).get("payload") or {})
                summaries.append({
                    "thread_id": tid,
                    "message_count": len(msgs),
                    "subject": latest_headers.get("subject", "(no subject)"),
                    "from": latest_headers.get("from", ""),
                    "date": latest_headers.get("date", ""),
                    "snippet": (msgs[-1] if msgs else {}).get("snippet", ""),
                })
            return summaries
        except HttpError as exc:
            raise EmailClientError(f"Email list_threads failed: {exc}") from exc

    def read_thread(self, thread_id: str, max_body_chars: int = 4000) -> ThreadSummary:
        """Fetch full thread metadata and message bodies for context summarization or drafting."""
        if not thread_id or not thread_id.strip():
            raise EmailClientError("thread_id is required.")

        try:
            thread = (
                self._service.users()
                .threads()
                .get(userId="me", id=thread_id.strip(), format="full")
                .execute()
            )
        except HttpError as exc:
            raise EmailClientError(f"Email read_thread failed for {thread_id}: {exc}") from exc

        parsed_messages: list[dict[str, Any]] = []
        for msg in thread.get("messages") or []:
            payload = msg.get("payload") or {}
            headers = _headers_map(payload)
            body_text = _extract_plain_text(payload, max_chars=max_body_chars)
            summary = MessageSummary(
                message_id=msg.get("id", ""),
                thread_id=msg.get("threadId", thread_id),
                from_addr=headers.get("from", ""),
                to_addr=headers.get("to", ""),
                subject=headers.get("subject", "(no subject)"),
                date=headers.get("date", ""),
                snippet=msg.get("snippet", ""),
                body_text=body_text,
            )
            parsed_messages.append(summary.to_dict())

        return ThreadSummary(
            thread_id=thread.get("id", thread_id),
            history_id=thread.get("historyId"),
            messages=parsed_messages,
        )

    def create_draft(
        self,
        to: list[str],
        subject: str,
        body_text: str,
        cc: list[str] | None = None,
        thread_id: str | None = None,
        in_reply_to: str | None = None,
        references: str | None = None,
    ) -> DraftCreatedResult:
        """Create an email draft ONLY. Never sends outbound messages."""
        if not self.draft_only_mode:
            raise EmailClientError("Refusing action: draft_only_mode is disabled.")
        clean_to = [addr.strip() for addr in (to or []) if addr and addr.strip()]
        if not clean_to:
            raise EmailClientError("At least one valid 'to' recipient is required.")
        if not subject or not subject.strip():
            raise EmailClientError("Draft 'subject' is required.")
        if not body_text or not body_text.strip():
            raise EmailClientError("Draft 'body_text' is required.")

        clean_cc = [addr.strip() for addr in (cc or []) if addr and addr.strip()]

        # Reject CR/LF in header values (header injection) with a clear 400 instead of a ValueError 500
        header_values = [*clean_to, *clean_cc, subject.strip(), (in_reply_to or "").strip(), (references or "").strip()]
        if any("\r" in v or "\n" in v for v in header_values):
            raise EmailClientError("Header values must not contain line breaks.")

        msg = EmailMessage()
        msg["To"] = ", ".join(clean_to)
        if clean_cc:
            msg["Cc"] = ", ".join(clean_cc)
        msg["Subject"] = subject.strip()
        if in_reply_to:
            msg["In-Reply-To"] = in_reply_to.strip()
        if references:
            msg["References"] = references.strip()
        msg.set_content(body_text)

        raw_encoded = urlsafe_b64encode(msg.as_bytes()).decode("ascii")
        draft_body: dict[str, Any] = {
            "message": {
                "raw": raw_encoded,
            }
        }
        if thread_id and thread_id.strip():
            draft_body["message"]["threadId"] = thread_id.strip()

        try:
            created = self._service.users().drafts().create(userId="me", body=draft_body).execute()
        except HttpError as exc:
            raise EmailClientError(f"Email create_draft failed: {exc}") from exc

        created_msg = created.get("message") or {}
        return DraftCreatedResult(
            draft_id=created.get("id", ""),
            message_id=created_msg.get("id", ""),
            thread_id=created_msg.get("threadId", thread_id),
            to=clean_to,
            cc=clean_cc,
            subject=subject.strip(),
            draft_only=True,
        )


# Backward-compatible alias if any caller still imports GmailDraftOnlyClient
GmailDraftOnlyClient = EmailDraftOnlyClient

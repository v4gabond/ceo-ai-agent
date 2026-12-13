"""Shared Google OAuth credential loading for the Gmail and Calendar clients.

The worker runs headless in a read-only container, so it never starts an interactive OAuth flow.
It needs an "authorized user" JSON file (client_id, client_secret, refresh_token). Create one once
on a workstation with a browser:

    python -m app.google_auth --client-secrets client_secret.json --out secrets/workspace_oauth.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials

# gmail.compose is the narrowest Gmail scope that can create drafts, but Google also lets it SEND
# mail. "Draft-only" is enforced by this worker's code (it never calls messages.send or
# drafts.send), not by Google.
GMAIL_SCOPES: list[str] = [
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/gmail.compose",
]
CALENDAR_SCOPES: list[str] = [
    "https://www.googleapis.com/auth/calendar.readonly",
]
ALL_SCOPES: list[str] = GMAIL_SCOPES + CALENDAR_SCOPES


class GoogleAuthError(RuntimeError):
    """Raised when usable Google credentials cannot be loaded."""


def _read_authorized_user(path: Path, scopes: list[str]) -> Credentials | None:
    try:
        info = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise GoogleAuthError(f"Cannot read Google credentials file {path}: {exc}") from exc
    if not isinstance(info, dict):
        raise GoogleAuthError(f"Google credentials file {path} is not a JSON object.")
    if "installed" in info or "web" in info:
        raise GoogleAuthError(
            f"{path} is an OAuth client-secrets file, not an authorized-user token. Run "
            "`python -m app.google_auth --client-secrets <file> --out <token file>` on a machine "
            "with a browser and mount the result instead."
        )
    if not info.get("refresh_token"):
        return None
    return Credentials.from_authorized_user_info(info, scopes)


def load_credentials(
    credentials_path: str | Path,
    token_path: str | Path | None = None,
    scopes: list[str] | None = None,
) -> Credentials:
    """Load and refresh authorized-user credentials. Never opens a browser."""
    wanted = scopes or ALL_SCOPES
    candidates = [Path(token_path)] if token_path else []
    candidates.append(Path(credentials_path))

    for path in candidates:
        if not path.exists():
            continue
        creds = _read_authorized_user(path, wanted)
        if creds is None:
            continue
        if not creds.valid:
            try:
                creds.refresh(Request())
            except Exception as exc:
                raise GoogleAuthError(f"Refreshing Google credentials from {path} failed: {exc}") from exc
            if token_path and path == Path(token_path):
                try:
                    path.write_text(creds.to_json(), encoding="utf-8")
                except OSError:
                    pass  # read-only mount; the refreshed token stays in memory
        return creds

    raise GoogleAuthError(
        f"No usable Google credentials found at {credentials_path}"
        + (f" or {token_path}" if token_path else "")
        + ". It must be an authorized-user JSON with a refresh_token; see app/google_auth.py."
    )


def _main() -> None:
    parser = argparse.ArgumentParser(description="Create the authorized-user token for comms-worker.")
    parser.add_argument("--client-secrets", required=True, help="OAuth desktop client JSON from Google Cloud")
    parser.add_argument("--out", required=True, help="Where to write the authorized-user token JSON")
    args = parser.parse_args()

    from google_auth_oauthlib.flow import InstalledAppFlow  # only needed for this one-off step

    flow = InstalledAppFlow.from_client_secrets_file(args.client_secrets, ALL_SCOPES)
    creds = flow.run_local_server(port=0)
    out = Path(args.out)
    # Create with owner-only permissions from the start; the file holds a refresh token
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(creds.to_json())
    print(f"Wrote {out}")


if __name__ == "__main__":
    _main()

# CEO AI Agent

A private assistant for a CEO. It builds a daily morning brief from the calendar, company KPIs and the inbox, runs read-only analytics and backtested forecasts, and drafts email replies. Nothing is ever sent: every draft waits for the CEO's approval and is only saved to Gmail Drafts.

## What it does

| Workflow | What happens |
|---|---|
| Morning brief | Reads today's calendar, a fixed set of KPI queries and recent email threads, and summarises them. Suggested replies are drafted and queued for approval. |
| Analytics query | Runs a single read-only `SELECT` against approved reporting views. |
| Forecast | Backtests AutoETS, AutoARIMA and LightGBM, picks the best by error, and returns p10 / p50 / p90 forecasts. |
| Strategy synthesis | Gathers analytics, forecast or default KPI data, then asks the LLM for scenarios and trade-offs grounded in that data. |
| Email draft | Writes a reply, pauses for approval, and creates a Gmail draft only if approved. |

## Architecture

```
Browser
  │  HTTPS
  ▼
Caddy ──── oauth2-proxy (Google sign-in)
  │  /api/*  + verified X-Auth-Request-Email
  ├──────────► orchestrator (FastAPI + LangGraph) ──► Postgres (runs, audit log, approvals, checkpoints)
  │                 │                    │
  │                 ▼                    ▼
  │        analytics-worker         comms-worker
  │        (read-only SQL,          (Gmail read + drafts,
  │         forecasting)             Calendar read-only)
  │                 │                    │
  │                 ▼                    ▼
  │         reporting database     Google APIs
  │
  └──────────► frontend (static React console)
```

| Service | Role | Networks |
|---|---|---|
| `caddy` | TLS, routing, checks every request with oauth2-proxy | `edge_net` |
| `oauth2-proxy` | Google sign-in and session cookies | `edge_net` |
| `frontend` | Static console served by nginx | `edge_net` |
| `orchestrator` | API, workflow graph, approvals, audit log | `edge_net`, `internal_net` |
| `analytics-worker` | SQL validation, read-only queries, forecasts | `internal_net`, `data_net` |
| `comms-worker` | Gmail read and draft creation, Calendar read | `internal_net`, `comms_egress_net` |
| `postgres` | App state and audit database (pgvector image) | `internal_net` |

`internal_net` has no internet access. Only the comms worker gets outbound access (to Google), and only the analytics worker can reach the reporting database.

## Security model

- **Sign-in.** Every page and API call goes through oauth2-proxy. Caddy deletes any identity header the browser sends, asks oauth2-proxy to verify the session, and only then sets `X-Auth-Request-Email`. The orchestrator trusts that one header and nothing else.
- **Authorisation.** `ALLOWED_CEO_EMAIL` lists who may use the API. The orchestrator refuses to start if it is empty.
- **Read-only analytics, in two layers.**
  1. The SQL validator accepts one `SELECT` over approved views, blocks unknown functions, resolves CTE scopes properly, strips comments and caps the row count.
  2. The database login is read-only. Before its first query the worker checks the login and refuses to run if it is a superuser, can write anything, or can read anything outside the approved views.
- **Draft-only email.** Google has no draft-only Gmail permission, and the `gmail.compose` scope can also send. The worker's code never calls a send endpoint, and every draft needs explicit approval first.
- **Least-privilege config.** Each container receives only the environment variables it needs.
- **Audit trail.** Every run, every SQL statement actually executed, every forecast and every approval decision is stored in Postgres.

## Setup

Requirements: Docker with Compose, a domain name pointing at the host (ports 80 and 443 open), a Google Workspace account, an OpenAI API key, and a PostgreSQL reporting database.

### 1. Configuration

```bash
cp .env.example .env
chmod 600 .env
```

Fill in every value in `.env`:

| Variable | Purpose |
|---|---|
| `CEO_AGENT_DOMAIN` | Public hostname of the console; Caddy obtains its TLS certificate |
| `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD` | App database |
| `REPORTING_DB_DSN` | Read-only login to the reporting database (step 4) |
| `OPENAI_API_KEY` | LLM used by the orchestrator |
| `ALLOWED_CEO_EMAIL` | Comma-separated emails allowed to use the console |
| `OAUTH2_PROXY_CLIENT_ID`, `OAUTH2_PROXY_CLIENT_SECRET` | Google sign-in client (step 2) |
| `OAUTH2_PROXY_COOKIE_SECRET` | 32 random bytes, see below |
| `OAUTH2_PROXY_EMAIL_DOMAINS` | Google Workspace domain allowed to sign in |
| `DEFAULT_TIMEZONE` | Optional, defaults to `Asia/Dubai` |

Generate the cookie secret:

```bash
python3 -c "import secrets,base64;print(base64.urlsafe_b64encode(secrets.token_bytes(32)).decode())"
```

### 2. Google sign-in client

In Google Cloud Console, create an OAuth client of type **Web application** with this redirect URI:

```
https://<CEO_AGENT_DOMAIN>/oauth2/callback
```

Put its client ID and secret in `.env`.

### 3. Gmail and Calendar token

The comms worker needs a token with a refresh token. It never opens a browser itself, so create the token once on a machine that has one:

1. In Google Cloud Console, enable the Gmail API and the Google Calendar API, and create an OAuth client of type **Desktop app**. Download its JSON.
2. Run:

   ```bash
   cd workers/comms_ops
   pip install .
   python -m app.google_auth --client-secrets /path/to/client_secret.json \
       --out ../../secrets/workspace_oauth.json
   ```

3. Sign in as the CEO's mailbox account. The token is written with owner-only permissions and mounted read-only into the container. `secrets/` is git-ignored.

### 4. Reporting database

Run the grants script on the **reporting** database, not the app database, as a user that owns the source tables:

```bash
psql "<reporting-db-admin-dsn>" -v ON_ERROR_STOP=1 -v ro_password='<strong password>' \
     -f db/reporting/reporting_views_and_grants.sql
```

It creates the KPI views and the `ro_ceo_agent` login, which can only `SELECT` from those views. Use the same password in `REPORTING_DB_DSN`. Running it again rotates the password.

> The script revokes `PUBLIC` rights on the database and the `public` schema. On a shared warehouse, grant other logins what they need explicitly before running it.

The views it creates expect `sales_orders`, `invoices`, `branches` and `branch_daily_ops` tables. Adjust them to your schema. If you add views, grant them to `ro_ceo_agent` and add them to the validator's allowlist: either edit `DEFAULT_ALLOWED_VIEWS` in `workers/analytics_forecast/app/sql_validator.py`, or set `ALLOWED_ANALYTICS_VIEWS` (comma-separated, schema-qualified) in the `analytics-worker` environment in `docker-compose.yml`.

### 5. Start

```bash
docker compose up -d --build
docker compose ps
```

Open `https://<CEO_AGENT_DOMAIN>` and sign in with an account listed in `ALLOWED_CEO_EMAIL`.

The app database schema in `db/init/` is applied automatically the first time Postgres starts with an empty volume.

## Using the console

- **Morning Brief:** generates today's brief. Suggested replies appear under Draft Approvals.
- **Forecasts:** enter a read-only query that returns `unique_id`, `ds` and `y`, choose a horizon, and run.
- **Draft Approvals:** review each proposed draft. Approve to create it in Gmail Drafts, or reject to discard it. The console reports whether the draft was actually created.

## API

All endpoints need a signed-in session; requests without one get `401`, and accounts not on the allowlist get `403`.

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/health` | Liveness and policy version |
| `GET` | `/api/me` | The signed-in account |
| `POST` | `/api/workflows/run` | Run a workflow (`workflow_type`, `prompt`, `sql`, `sql_params`, `forecast_request`, `draft_request`) |
| `POST` | `/api/briefs/morning` | Build the morning brief and queue suggested drafts |
| `GET` | `/api/approvals/pending` | List pending approvals |
| `POST` | `/api/approvals/{approval_id}/decide` | Body `{"decision": "approved" or "rejected", "decision_notes": "..."}` |

SQL parameters use named binds, for example `WHERE metric_date >= :start` with `"sql_params": {"start": "2026-01-01"}`.

## Without an LLM key

The system still runs if `OPENAI_API_KEY` is empty:

- the morning brief uses a plain summary and suggests no drafts
- email drafts need `body_text` supplied in the request
- strategy synthesis returns the gathered data for manual review

## Tests

Each service has its own test suite. Use Python 3.11 and run them from inside the service's folder:

```bash
cd orchestrator                 # or workers/analytics_forecast, workers/comms_ops
pip install -e ".[test]"
pytest
```

The tests use fakes for the database, workers, Google and the LLM, so they need no external services.

## Project layout

See [Ai Agents Structure.md](Ai%20Agents%20Structure.md) for the full file tree.

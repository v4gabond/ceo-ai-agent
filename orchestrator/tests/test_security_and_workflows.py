from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any
import uuid

import httpx
import pytest
from fastapi.testclient import TestClient

import app.graph as graph_module
import app.morning_brief as brief_module
from app import main
from app.graph import build_ceo_agent_graph
from app.morning_brief import DailyMorningBriefBuilder
from app.policies import PolicyConfig, PolicyViolationError, authorize_actor, policy_from_env

CEO = "ceo@example.com"
POLICY = PolicyConfig(allowed_ceo_emails=frozenset({CEO}))


# =====================================================================
# Allowlist fails closed
# =====================================================================


def test_empty_allowlist_refuses_to_start(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ALLOWED_CEO_EMAIL", "  , ")
    with pytest.raises(RuntimeError):
        policy_from_env()


def test_empty_allowlist_denies_everyone():
    with pytest.raises(PolicyViolationError):
        authorize_actor("anyone@example.com", PolicyConfig(allowed_ceo_emails=frozenset()))


def test_allowlist_is_parsed_and_normalized(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ALLOWED_CEO_EMAIL", " CEO@Example.com , coo@example.com")
    policy = policy_from_env()
    assert authorize_actor("ceo@example.com", policy) == "ceo@example.com"


# =====================================================================
# Fakes: workers, LLM, repository
# =====================================================================


class FakeWorkers:
    """Stands in for httpx.AsyncClient talking to the analytics and comms workers."""

    def __init__(self) -> None:
        self.drafts: list[dict[str, Any]] = []
        self.calls: list[str] = []

    def client_factory(self):
        workers = self

        class _Client:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc: Any) -> None:
                return None

            async def post(self, url: str, json: dict[str, Any] | None = None, **kw: Any) -> httpx.Response:
                workers.calls.append(f"POST {url}")
                req = httpx.Request("POST", url)
                if url.endswith("/query"):
                    return httpx.Response(200, request=req, json={
                        "sql_hash": "a" * 64,
                        "executed_sql": (json or {}).get("sql", "") + " LIMIT 5001",
                        "referenced_relations": ["public.vw_daily_revenue"],
                        "enforced_limit": 5000,
                        "row_count": 1,
                        "truncated": False,
                        "duration_ms": 3,
                        "columns": ["metric_date", "revenue_amount"],
                        "rows": [{"metric_date": "2026-01-04", "revenue_amount": 1000}],
                    })
                if url.endswith("/drafts"):
                    workers.drafts.append(dict(json or {}))
                    return httpx.Response(200, request=req, json={
                        "draft_id": f"d{len(workers.drafts)}", "message_id": "m", "thread_id": (json or {}).get("thread_id"),
                        "to": (json or {}).get("to"), "cc": [], "subject": (json or {}).get("subject"), "draft_only": True,
                    })
                return httpx.Response(404, request=req, json={"detail": "not found"})

            async def get(self, url: str, **kw: Any) -> httpx.Response:
                workers.calls.append(f"GET {url}")
                req = httpx.Request("GET", url)
                if url.endswith("/calendar/today"):
                    return httpx.Response(200, request=req, json={"event_count": 0, "events": []})
                if url.endswith("/threads"):
                    return httpx.Response(200, request=req, json={"threads": [{"thread_id": "t-42", "subject": "Q4 runway"}]})
                if "/threads/" in url:
                    return httpx.Response(200, request=req, json={"thread_id": "t-42", "messages": [
                        {"from_addr": "cfo@example.com", "subject": "Q4 runway", "snippet": "Need sign-off", "body_text": "Need sign-off"}
                    ]})
                return httpx.Response(404, request=req, json={"detail": "not found"})

        return _Client


class MemoryRepo:
    """In-memory stand-in for CEORepository with the same method signatures."""

    def __init__(self) -> None:
        self.runs: dict[str, dict[str, Any]] = {}
        self.sql_logs: list[dict[str, Any]] = []
        self.approvals: dict[str, dict[str, Any]] = {}

    def create_agent_run(self, requested_by: str, workflow_type: str, run_id: str | None = None, **kw: Any) -> str:
        rid = run_id or str(uuid.uuid4())
        self.runs[rid] = {"requested_by": requested_by, "workflow_type": workflow_type, "status": "running"}
        return rid

    def update_agent_run_status(self, run_id: str, status: str, error_message: str | None = None, **kw: Any) -> None:
        # Like the SQL UPDATE: an unknown run_id matches no rows
        if run_id in self.runs:
            self.runs[run_id].update(status=status, error_message=error_message)

    def log_sql_execution(self, **kw: Any) -> str:
        self.sql_logs.append(kw)
        return str(uuid.uuid4())

    def save_forecast_run(self, **kw: Any) -> str:
        return str(uuid.uuid4())

    def create_approval_request(self, action_type: str, action_payload: dict[str, Any], run_id: str | None = None, **kw: Any) -> dict[str, Any]:
        aid = str(uuid.uuid4())
        rec = {"approval_id": aid, "run_id": run_id, "action_type": action_type, "status": "pending",
               "action_payload": action_payload, "rationale": kw.get("rationale"), "proposed_by": kw.get("proposed_by"),
               "created_at": datetime.now(timezone.utc).isoformat()}
        self.approvals[aid] = rec
        return dict(rec)

    def list_pending_approvals(self, limit: int = 50) -> list[dict[str, Any]]:
        return [dict(a) for a in self.approvals.values() if a["status"] == "pending"][:limit]

    def get_approval(self, approval_id: str) -> dict[str, Any] | None:
        a = self.approvals.get(approval_id)
        return dict(a) if a else None

    def record_approval_decision(self, approval_id: str, decision: str, decided_by: str, decision_notes: str | None = None) -> dict[str, Any]:
        a = self.approvals.get(approval_id)
        if not a or a["status"] != "pending":
            raise LookupError("not pending")
        a.update(status=decision, decided_by=decided_by)
        return dict(a)

    def record_approval_execution(self, approval_id: str, succeeded: bool, execution_result: dict[str, Any]) -> None:
        self.approvals[approval_id]["status"] = "executed" if succeeded else "execution_failed"


@pytest.fixture()
def workers(monkeypatch: pytest.MonkeyPatch) -> FakeWorkers:
    fw = FakeWorkers()
    monkeypatch.setattr(httpx, "AsyncClient", fw.client_factory())
    return fw


# =====================================================================
# Graph behaviour
# =====================================================================


def _graph():
    return build_ceo_agent_graph("http://analytics", "http://comms", policy_config=POLICY)


def test_draft_without_body_and_without_llm_fails_instead_of_pausing(workers: FakeWorkers, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    async def scenario() -> dict[str, Any]:
        return await _graph().ainvoke(
            {"run_id": "r1", "requested_by": CEO, "workflow_type": "email_draft",
             "draft_request": {"to": "cfo@example.com", "subject": "Hi"}},
            config={"configurable": {"thread_id": "r1"}},
        )

    state = asyncio.run(scenario())
    assert "__interrupt__" not in state
    assert state["status"] == "failed"


def test_strategy_gets_default_kpis_when_no_sql_given(workers: FakeWorkers, monkeypatch: pytest.MonkeyPatch):
    seen: dict[str, Any] = {}

    async def fake_llm(system_prompt: str, user_payload: dict[str, Any], **kw: Any) -> dict[str, Any]:
        seen.update(user_payload)
        return {"thesis": "Revenue is steady", "scenarios": [], "trade_offs": [], "recommended_next_steps": []}

    monkeypatch.setattr(graph_module, "call_llm_json", fake_llm)

    async def scenario() -> dict[str, Any]:
        return await _graph().ainvoke(
            {"run_id": "r2", "requested_by": CEO, "workflow_type": "strategy_synthesis", "prompt": "Options for Q1?"},
            config={"configurable": {"thread_id": "r2"}},
        )

    state = asyncio.run(scenario())
    assert state["status"] == "completed"
    assert seen["kpi_snapshot"], "strategy LLM call must receive the KPI data"
    assert state["strategy_brief"]["thesis"] == "Revenue is steady"


def test_strategy_without_any_data_fails(monkeypatch: pytest.MonkeyPatch):
    async def no_kpis(self, client=None, kpi_queries=None):
        return {}, "analytics down"

    monkeypatch.setattr(DailyMorningBriefBuilder, "fetch_kpis", no_kpis)

    async def scenario() -> dict[str, Any]:
        return await _graph().ainvoke(
            {"run_id": "r3", "requested_by": CEO, "workflow_type": "strategy_synthesis"},
            config={"configurable": {"thread_id": "r3"}},
        )

    state = asyncio.run(scenario())
    assert state["status"] == "failed"


# =====================================================================
# API: identity comes only from the trusted proxy header
# =====================================================================


@pytest.fixture()
def api(workers: FakeWorkers, monkeypatch: pytest.MonkeyPatch):
    repo = MemoryRepo()
    main.app.state.policy = POLICY
    main.app.state.repo = repo
    main.app.state.graph = _graph()
    main.app.state.brief_builder = DailyMorningBriefBuilder("http://analytics", "http://comms")
    monkeypatch.delenv("PROXY_IDENTITY_HEADER", raising=False)
    # No `with`: skips the lifespan, which needs Postgres
    return TestClient(main.app), repo, workers


def test_requests_without_proxy_identity_are_rejected(api):
    client, _repo, _workers = api
    assert client.get("/api/me").status_code == 401
    # Body and query values are ignored; they can no longer claim an identity
    assert client.get("/api/me", params={"requested_by": CEO}).status_code == 401
    resp = client.post("/api/workflows/run", json={"requested_by": CEO, "sql": "SELECT 1"})
    assert resp.status_code == 401
    # Headers other than the configured one are ignored
    assert client.get("/api/me", headers={"Cf-Access-Authenticated-User-Email": CEO}).status_code == 401


def test_proxy_identity_must_be_on_allowlist(api):
    client, _repo, _workers = api
    assert client.get("/api/me", headers={"X-Auth-Request-Email": "intruder@example.com"}).status_code == 403
    resp = client.get("/api/me", headers={"X-Auth-Request-Email": "CEO@example.com"})
    assert resp.status_code == 200
    assert resp.json()["authenticated_actor"] == CEO


def test_analytics_audit_uses_executed_sql_and_enforced_limit(api):
    client, repo, _workers = api
    resp = client.post(
        "/api/workflows/run",
        headers={"X-Auth-Request-Email": CEO},
        json={"workflow_type": "analytics_query", "sql": "SELECT * FROM public.vw_daily_revenue"},
    )
    assert resp.status_code == 200, resp.text
    assert repo.sql_logs[-1]["enforced_limit"] == 5000
    assert repo.sql_logs[-1]["executed_sql"].endswith("LIMIT 5001")


def test_morning_brief_draft_can_be_approved_end_to_end(api, monkeypatch: pytest.MonkeyPatch):
    client, repo, workers = api

    async def brief_llm(system_prompt: str, user_payload: dict[str, Any], **kw: Any) -> dict[str, Any]:
        return {
            "headline": "Brief",
            "proposed_draft_actions": [{
                "to": ["cfo@example.com"], "subject": "Re: Q4 runway",
                "context_summary": "CFO needs sign-off on the runway plan", "thread_id": "t-42",
            }],
        }

    async def draft_llm(system_prompt: str, user_payload: dict[str, Any], **kw: Any) -> dict[str, Any]:
        # The reply must be drafted with the thread's content, not the brief's summary
        assert user_payload["thread_context"]["thread_id"] == "t-42"
        return {"body_text": "Approved, please proceed with the plan."}

    monkeypatch.setattr(brief_module, "call_llm_json", brief_llm)
    monkeypatch.setattr(graph_module, "call_llm_json", draft_llm)

    headers = {"X-Auth-Request-Email": CEO}
    resp = client.post("/api/briefs/morning", headers=headers, json={})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert len(body["queued_approvals"]) == 1
    approval = body["queued_approvals"][0]
    assert approval["action_payload"]["body_text"] == "Approved, please proceed with the plan."
    # KPI queries from the brief are audited with their real SQL
    assert repo.sql_logs and all(not log["executed_sql"].startswith("--") for log in repo.sql_logs)

    resp = client.post(f"/api/approvals/{approval['approval_id']}/decide", headers=headers, json={"decision": "approved"})
    assert resp.status_code == 200, resp.text
    assert resp.json()["execution_succeeded"] is True
    assert len(workers.drafts) == 1
    assert workers.drafts[0]["thread_id"] == "t-42"
    assert repo.approvals[approval["approval_id"]]["status"] == "executed"


def test_approving_an_approval_without_paused_run_is_refused(api):
    client, repo, workers = api
    orphan = repo.create_approval_request("create_gmail_draft", {"to": ["x@example.com"], "subject": "s"}, run_id=str(uuid.uuid4()))
    headers = {"X-Auth-Request-Email": CEO}
    resp = client.post(f"/api/approvals/{orphan['approval_id']}/decide", headers=headers, json={"decision": "approved"})
    assert resp.status_code == 409
    assert repo.approvals[orphan["approval_id"]]["status"] == "pending"
    # It can still be rejected to clear it from the queue
    resp = client.post(f"/api/approvals/{orphan['approval_id']}/decide", headers=headers, json={"decision": "rejected"})
    assert resp.status_code == 200
    assert workers.drafts == []


def test_failed_draft_creation_is_reported(api, monkeypatch: pytest.MonkeyPatch):
    client, repo, workers = api
    headers = {"X-Auth-Request-Email": CEO}
    resp = client.post("/api/workflows/run", headers=headers, json={
        "workflow_type": "email_draft",
        "draft_request": {"to": ["cfo@example.com"], "subject": "Hi", "body_text": "Body"},
    })
    approval = resp.json()["approval"]

    async def broken_post(self, url: str, **kw: Any) -> httpx.Response:
        return httpx.Response(500, request=httpx.Request("POST", url), json={"detail": "Gmail down"})

    monkeypatch.setattr(httpx.AsyncClient, "post", broken_post)
    resp = client.post(f"/api/approvals/{approval['approval_id']}/decide", headers=headers, json={"decision": "approved"})
    assert resp.status_code == 200
    assert resp.json()["execution_succeeded"] is False
    assert repo.approvals[approval["approval_id"]]["status"] == "execution_failed"

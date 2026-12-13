from __future__ import annotations

import asyncio
from typing import Any

import httpx
import pytest

from app.graph import build_ceo_agent_graph, resume_approval_command
from app.policies import PolicyConfig

# =====================================================================
# 3. HITL Draft Approval Checkpoint Tests
# =====================================================================


def test_hitl_draft_checkpoint_approve_and_reject(monkeypatch: pytest.MonkeyPatch):
    created_drafts: list[dict[str, Any]] = []

    class FakeAsyncClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> "FakeAsyncClient":
            return self

        async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            return None

        async def post(self, url: str, json: dict[str, Any] | None = None, **kwargs: Any) -> httpx.Response:
            req = httpx.Request("POST", url)
            if url.endswith("/drafts"):
                payload = json or {}
                record = {
                    "draft_id": f"draft-{len(created_drafts) + 1}",
                    "message_id": f"msg-{len(created_drafts) + 1}",
                    "thread_id": payload.get("thread_id"),
                    "to": payload.get("to", []),
                    "cc": payload.get("cc", []),
                    "subject": payload.get("subject", ""),
                    "draft_only": True,
                }
                created_drafts.append(record)
                return httpx.Response(200, json=record, request=req)
            return httpx.Response(404, json={"detail": "Not found"}, request=req)

        async def get(self, url: str, **kwargs: Any) -> httpx.Response:
            req = httpx.Request("GET", url)
            return httpx.Response(200, json={"thread_id": "t-1", "messages": []}, request=req)

    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)

    async def _run_scenario() -> None:
        policy = PolicyConfig(
            allowed_ceo_emails=frozenset({"ceo@example.com"}),
            require_approval_for_drafts=True,
            draft_only_comms=True,
        )
        graph = build_ceo_agent_graph(
            analytics_worker_url="http://analytics-worker:8001",
            comms_worker_url="http://comms-worker:8002",
            policy_config=policy,
        )

        # Case A: Pause at HITL checkpoint, then approve -> creates draft once
        run_approved_id = "11111111-1111-1111-1111-111111111111"
        cfg_approved = {"configurable": {"thread_id": run_approved_id}}

        paused_state = await graph.ainvoke(
            {
                "run_id": run_approved_id,
                "requested_by": "ceo@example.com",
                "workflow_type": "email_draft",
                "prompt": "Draft a follow-up to finance",
                "draft_request": {
                    "to": ["cfo@example.com"],
                    "subject": "Q4 Cash Runway Review",
                    "body_text": "Please share the updated cash forecast ahead of tomorrow's review.",
                },
            },
            config=cfg_approved,
        )
        assert "__interrupt__" in paused_state
        assert len(created_drafts) == 0

        resumed_approved = await graph.ainvoke(
            resume_approval_command("approved", notes="Looks good, create draft"),
            config=cfg_approved,
        )
        assert resumed_approved.get("status") == "completed"
        assert len(created_drafts) == 1
        assert created_drafts[0]["draft_only"] is True
        assert created_drafts[0]["subject"] == "Q4 Cash Runway Review"

        # Case B: Pause at HITL checkpoint, then reject -> does NOT create draft
        run_rejected_id = "22222222-2222-2222-2222-222222222222"
        cfg_rejected = {"configurable": {"thread_id": run_rejected_id}}

        paused_rej = await graph.ainvoke(
            {
                "run_id": run_rejected_id,
                "requested_by": "ceo@example.com",
                "workflow_type": "email_draft",
                "prompt": "Draft an external note",
                "draft_request": {
                    "to": ["vendor@example.com"],
                    "subject": "Hold Shipment",
                    "body_text": "Hold pending SLA check.",
                },
            },
            config=cfg_rejected,
        )
        assert "__interrupt__" in paused_rej

        resumed_rejected = await graph.ainvoke(
            resume_approval_command("rejected", notes="Do not create this draft"),
            config=cfg_rejected,
        )
        assert resumed_rejected.get("status") == "rejected"
        assert len(created_drafts) == 1  # Still only the approved draft

    asyncio.run(_run_scenario())
